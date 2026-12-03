"""Focused checks for coordinate scaling and safe mask resumption."""
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from generate_masks import FIELDS, process, valid_rows, make_job, embedded_frames, enable_instance_only
from generate_box_masks import Box, VideoJob


class ResumeTests(unittest.TestCase):
    def test_frame_batches_keep_source_alignment_and_handle_tail(self):
        frames = [(i, np.full((2, 3, 3), i, np.uint8), [i]) for i in (5, 9, 12)]
        class Processor:
            def set_image_batch(self, images):
                features = np.asarray([np.asarray(im)[0, 0, 0] for im in images]).reshape(-1, 1)
                return dict(original_heights=[2] * len(images), original_widths=[3] * len(images),
                    backbone_out={'sam2_backbone_out': dict(vision_features=features,
                        backbone_fpn=[features], vision_pos_enc=[features])})
            def set_image(self, image):
                return dict(original_height=2, original_width=3, tail=int(np.asarray(image)[0, 0, 0]))
        with patch('generate_masks.annotated_frames', return_value=iter(frames)):
            result = list(embedded_frames(None, Processor(), 2))
        self.assertEqual([x[0] for x in result], [5, 9, 12])
        self.assertEqual(result[0][3]['backbone_out']['sam2_backbone_out']['vision_features'].item(), 5)
        self.assertEqual(result[1][3]['backbone_out']['sam2_backbone_out']['vision_features'].item(), 9)
        self.assertEqual(result[2][3]['tail'], 12)
        self.assertEqual([x[2] for x in result], [[5], [9], [12]])
        more = frames + [(i, np.full((2, 3, 3), i, np.uint8), [i]) for i in (15, 18, 21, 24)]
        with patch('generate_masks.annotated_frames', return_value=iter(more)):
            result = list(embedded_frames(None, Processor(), 4))
        self.assertEqual([x[0] for x in result], [5, 9, 12, 15, 18, 21, 24])
        for frame, _, boxes, state in result:
            self.assertEqual(state['backbone_out']['sam2_backbone_out']['vision_features'].item(), frame)
            self.assertEqual(boxes, [frame])

    def test_instance_branch_keeps_mask_features_and_omits_discarded_level(self):
        import torch
        calls = []
        def layer(index):
            def apply(values):
                calls.append(index)
                return values * index
            return apply
        neck = SimpleNamespace(trunk=lambda image: [image],
            sam2_convs=[layer(i) for i in (1, 2, 3, 4)], position_encoding=torch.ones_like)
        model = SimpleNamespace(backbone=SimpleNamespace(vision_backbone=neck, scalp=1))
        enable_instance_only(model)
        features = model.backbone.forward_image(torch.tensor([7.]))['sam2_backbone_out']
        self.assertEqual(calls, [1, 2, 3])
        self.assertEqual([x.item() for x in features['backbone_fpn']], [7, 14, 21])
        self.assertEqual(features['vision_features'].item(), 21)

    def test_existing_valid_mask_is_preserved_and_corrupt_mask_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / 'track_0').mkdir()
            mask = np.zeros((6, 8), np.uint8)
            mask[1:4, 2:5] = 255
            cv2.imwrite(str(directory / 'track_0/frame_000000.png'), mask)
            box = Box(0, 0, 'vehicle', (2., 1., 5., 4.), False)
            job = VideoJob(Path('1. 1.mp4'), Path('1. 1.xml'), 8, 6, {0: [box]})
            row = ['track_0/frame_000000.png', '1. 1.mp4', '1. 1.xml', 0, 0,
                   'vehicle', 0, 2, 1, 5, 4, 0.9, 9]
            with (directory / 'manifest.csv').open('w') as stream:
                writer = csv.writer(stream)
                writer.writerow(FIELDS)
                writer.writerow(row)
            self.assertEqual(len(valid_rows(job, directory)), 1)
            mask[0, 0] = 127
            cv2.imwrite(str(directory / 'track_0/frame_000000.png'), mask)
            self.assertEqual(valid_rows(job, directory), {})

    def test_box_scaling_uses_xy_axes(self):
        box = Box(3, 2, 'vehicle', (2., 4., 8., 10.), False)
        record = dict(boxes='x.xml', video='x.mp4', width=30, height=20, box_scale=[1.5, 1.5])
        with patch('generate_masks.load_boxes', return_value=(20, 12, {3: [box]})):
            job = make_job(record)
        self.assertEqual(job.frames[3][0].xyxy, (3., 6., 12., 15.))
        self.assertEqual(box.xyxy, (2., 4., 8., 10.))

    def test_resume_only_runs_missing_frames_and_keeps_full_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frames = {i: [Box(i, 0, 'vehicle', (0., 0., 4., 3.), False)] for i in range(2)}
            def new_job(*args):
                return VideoJob(Path('1. 1.mp4'), Path('1. 1.xml'), 4, 3, dict(frames))
            def decoded(job):
                for frame, boxes in job.frames.items():
                    yield frame, np.zeros((3, 4, 3), np.uint8), boxes
            class Model:
                calls = 0
                def predict_inst(self, state, **kwargs):
                    self.calls += 1
                    return np.ones((1, 3, 4)), np.array([0.9]), None
            model = Model()
            processor = SimpleNamespace(set_image=lambda image: {})
            args = SimpleNamespace(max_frames=None, box_batch_size=4, precision='fp32')
            record = dict(video_id='1. 1', video_sha256='abc', annotation_sha256='def', box_scale=[1, 1])
            with patch('generate_masks.make_job', new_job), patch('generate_masks.annotated_frames', decoded):
                result = process(record, root, lambda: (model, processor), args, root / 'status.json')
                self.assertEqual(result['generated'], 2)
                mask_path = root / '1. 1/track_0/frame_000000.png'
                saved = mask_path.stat().st_mtime_ns
                (root / '1. 1/track_0/frame_000001.png').unlink()
                result = process(record, root, lambda: (model, processor), args, root / 'status.json')
                self.assertEqual((result['reused'], result['generated']), (1, 1))
                self.assertEqual(mask_path.stat().st_mtime_ns, saved)
                self.assertEqual(len(valid_rows(new_job(), root / '1. 1')), 2)
                result = process(record, root, lambda: self.fail('Model should not load'), args, root / 'status.json')
                self.assertEqual(result['generated'], 0)
                frames.update({i: [Box(i, 0, 'vehicle', (0., 0., 4., 3.), False)] for i in (2, 3)})
                args.remaining_frames = 1
                result = process(record, root, lambda: (model, processor), args, root / 'status.json')
                self.assertEqual((result['reused'], result['generated'], result['state']), (2, 1, 'in_progress'))
                self.assertEqual(result['expected'], 4)
                self.assertEqual(len(valid_rows(new_job(), root / '1. 1')), 3)
                self.assertEqual(mask_path.stat().st_mtime_ns, saved)


if __name__ == '__main__':
    unittest.main()
