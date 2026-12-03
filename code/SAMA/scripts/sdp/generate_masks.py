#!/usr/bin/env python3
"""Resume SAM3 masks from the audited inventory; one worker per GPU is supported."""
import argparse
import csv
import fcntl
import json
import math
import os
import sys
import time
import traceback
from contextlib import nullcontext
from dataclasses import replace
from itertools import islice
from pathlib import Path
from types import MethodType

import cv2
import numpy as np
from PIL import Image

SDP = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SDP))
from generate_box_masks import VideoJob, annotated_frames, load_boxes

FIELDS = ['mask', 'video', 'annotation', 'frame', 'track_id', 'label', 'occluded',
          'xtl', 'ytl', 'xbr', 'ybr', 'sam_score', 'foreground_pixels']


def atomic_json(path, data):
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def make_job(record, max_frames=None):
    _, _, frames = load_boxes(Path(record['boxes']))
    sx, sy = record['box_scale']
    frames = {f: [replace(b, xyxy=tuple(v * (sx, sy)[i % 2] for i, v in enumerate(b.xyxy)))
                  for b in boxes] for f, boxes in frames.items()}
    if max_frames:
        frames = dict(list(frames.items())[:max_frames])
    return VideoJob(Path(record['video']), Path(record['boxes']), record['width'], record['height'], frames)


def valid_rows(job, directory):
    expected = {(b.frame, b.track_id): b for bs in job.frames.values() for b in bs}
    valid = {}
    path = directory / 'manifest.csv'
    if not path.exists():
        return valid
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            try:
                key = int(row['frame']), int(row['track_id'])
                box = expected.get(key)
                relative = f'track_{key[1]}/frame_{key[0]:06d}.png'
                if box is None or row['mask'] != relative or row['label'] != box.label:
                    continue
                if int(row['occluded']) != int(box.occluded) or not math.isfinite(float(row['sam_score'])):
                    continue
                coords = tuple(float(row[k]) for k in ('xtl', 'ytl', 'xbr', 'ybr'))
                if not np.allclose(coords, box.xyxy, atol=0.02):
                    continue
                mask = cv2.imread(str(directory / relative), cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != (job.height, job.width):
                    continue
                if not np.all((mask == 0) | (mask == 255)):
                    continue
                if np.count_nonzero(mask) != int(row['foreground_pixels']):
                    continue
                valid[key] = row
            except (KeyError, ValueError, TypeError):
                continue
    return valid


def embedded_frames(job, processor, batch_size=1, timings=None):
    """Embed adjacent frames together, keeping original frame and object IDs."""
    source = iter(annotated_frames(job))
    while batch := list(islice(source, batch_size)):
        batch_started = time.monotonic()
        images = [Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) for _, bgr, _ in batch]
        if len(batch) == 1:
            state = processor.set_image(images[0])
            yield (*batch[0], state)
            del state
            if timings is not None:
                timings.append(dict(frames=1, seconds=time.monotonic() - batch_started))
            continue
        state = processor.set_image_batch(images)
        backbone = state['backbone_out']['sam2_backbone_out']
        for index, item in enumerate(batch):
            single = {key: [t[index:index + 1] for t in value] if isinstance(value, list)
                      else value[index:index + 1] for key, value in backbone.items()}
            frame_state = dict(original_height=state['original_heights'][index],
                               original_width=state['original_widths'][index],
                               backbone_out={'sam2_backbone_out': single})
            yield (*item, frame_state)
            del frame_state, single
        del backbone, state
        if timings is not None:
            timings.append(dict(frames=len(batch), seconds=time.monotonic() - batch_started))


def enable_instance_only(model):
    """Skip the unused detection feature branch, retaining the trained mask branch."""
    neck = model.backbone.vision_backbone
    if getattr(neck, 'sam2_convs', None) is None:
        raise RuntimeError('This model does not expose the required interactive mask branch')

    def forward_image(backbone, images):
        visual = backbone.vision_backbone
        x = visual.trunk(images)[-1]
        count = len(visual.sam2_convs) - backbone.scalp
        features = [visual.sam2_convs[index](x) for index in range(count)]
        positions = [visual.position_encoding(feature).to(feature.dtype) for feature in features]
        return {'sam2_backbone_out': dict(vision_features=features[-1],
                                         vision_pos_enc=positions, backbone_fpn=features)}
    model.backbone.forward_image = MethodType(forward_image, model.backbone)


def process(record, output, model_loader, args, status_path):
    job = make_job(record, args.max_frames)
    directory = output / record['video_id']
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = valid_rows(job, directory)
        expected = sum(map(len, job.frames.values()))
        reused = len(rows)
        pending = {frame: [b for b in boxes if (frame, b.track_id) not in rows]
                   for frame, boxes in job.frames.items()}
        job.frames = {f: bs for f, bs in pending.items() if bs}
        remaining = getattr(args, 'remaining_frames', None)
        if remaining is not None:
            job.frames = dict(list(job.frames.items())[:remaining])
        print(f'{record["video_id"]}: reuse {reused}, generate {expected - reused}', flush=True)
        started = time.monotonic()
        generated = 0
        processing_started = None
        batch_timings = [] if getattr(args, 'profile', False) else None
        manifest = directory / 'manifest.csv'
        temporary = manifest.with_suffix('.tmp.csv')
        with temporary.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows({key: row[key] for key in FIELDS} for _, row in sorted(rows.items()))
        temporary.replace(manifest)
        if job.frames:
            model, processor = model_loader()
            if getattr(args, 'device', None) == 'cuda':
                import torch
                torch.cuda.synchronize()
            processing_started = time.monotonic()
            with manifest.open('a', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                frames = embedded_frames(job, processor, getattr(args, 'frame_batch_size', 1), batch_timings)
                for index, (frame, bgr, boxes, state) in enumerate(frames, 1):
                    for start in range(0, len(boxes), args.box_batch_size):
                        group = boxes[start:start + args.box_batch_size]
                        masks, scores, _ = model.predict_inst(
                            state, box=np.asarray([b.xyxy for b in group], dtype=np.float32),
                            multimask_output=False, return_logits=False, normalize_coords=True)
                        masks = np.asarray(masks).reshape(len(group), 1, job.height, job.width)[:, 0]
                        scores = np.asarray(scores).reshape(len(group))
                        for box, mask, score in zip(group, masks, scores):
                            relative = f'track_{box.track_id}/frame_{frame:06d}.png'
                            target = directory / relative
                            target.parent.mkdir(exist_ok=True)
                            binary = (mask > 0).astype(np.uint8) * 255
                            temp = target.with_suffix('.tmp.png')
                            if not cv2.imwrite(str(temp), binary):
                                raise RuntimeError(f'Cannot write {target}')
                            temp.replace(target)
                            row = dict(zip(FIELDS, [relative, job.video.name, job.xml.name,
                                frame, box.track_id, box.label, int(box.occluded), *box.xyxy,
                                float(score), int(np.count_nonzero(binary))]))
                            writer.writerow(row)
                            generated += 1
                    del state
                    stream.flush()
                    os.fsync(stream.fileno())
                    if index == 1 or index % 25 == 0 or index == len(job.frames):
                        status = dict(pid=os.getpid(), video_id=record['video_id'], state='running',
                                      done=reused + generated, expected=expected,
                                      frames_done=index, frames_pending=len(job.frames),
                                      seconds=round(time.monotonic() - started, 1), updated_at=time.time())
                        atomic_json(status_path, status)
                        print(json.dumps(status), flush=True)
                    if getattr(args, 'pause_seconds', 0):
                        time.sleep(args.pause_seconds)
        result = dict(video_id=record['video_id'], expected=expected, reused=reused, generated=generated,
                      state='complete' if reused + generated == expected else 'in_progress',
                      frames_processed=len(job.frames), video_sha256=record['video_sha256'],
                      annotation_sha256=record['annotation_sha256'], box_scale=record['box_scale'],
                      model='sam3.pt', precision=args.precision, seconds=round(time.monotonic() - started, 1),
                      frame_batch_size=getattr(args, 'frame_batch_size', 1),
                      instance_only=getattr(args, 'instance_only', False),
                      processing_seconds=round(time.monotonic() - processing_started, 3) if processing_started else 0,
                      batch_timings=batch_timings,
                      updated_at=time.time(), explicit_boxes_only=True, smoke=bool(args.max_frames))
        atomic_json(directory / 'generation.json', result)
        print(json.dumps(result), flush=True)
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory', type=Path, default=SDP / 'reports/dataset_inventory.json')
    p.add_argument('--output', type=Path, default=SDP / 'SDP-masks')
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--shard-count', type=int, default=1)
    p.add_argument('--video', help='One canonical video ID')
    p.add_argument('--max-frames', type=int, help='Smoke run only; requires a separate output directory')
    p.add_argument('--precision', choices=['fp32', 'fp16', 'bf16'], default='fp32')
    p.add_argument('--box-batch-size', type=int, default=4)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--pause-seconds', type=float, default=0)
    p.add_argument('--frame-budget', type=int, help='Save and stop after this many new annotated frames')
    p.add_argument('--frame-batch-size', type=int, choices=[1, 2, 4], default=1)
    p.add_argument('--instance-only', action='store_true', help='Skip detection features unused by box-to-mask inference')
    p.add_argument('--profile', action='store_true', help='Record batch timings for benchmarking')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        p.error('Invalid shard parameters')
    if args.box_batch_size < 1 or (args.max_frames is not None and args.max_frames < 1):
        p.error('Batch size and max frames must be positive')
    if args.threads < 1 or args.pause_seconds < 0 or (args.frame_budget is not None and args.frame_budget < 1):
        p.error('Threads and frame budget must be positive; pause must be nonnegative')
    if args.device == 'cpu' and args.precision != 'fp32':
        p.error('CPU mode requires --precision fp32')
    if args.max_frames and args.output.resolve() == (SDP / 'SDP-masks').resolve():
        p.error('--max-frames requires a separate --output to protect the full manifests')
    records = [r for r in json.loads(args.inventory.read_text())['videos'] if r['status'] in {'ready', 'complete'}]
    if args.video:
        records = [r for r in records if r['video_id'] == args.video]
        if not records:
            p.error('No audited matching video')
    # Stable shards include complete jobs, allowing the same command to be resumed.
    records = records[args.shard_index::args.shard_count]
    print(f'Shard {args.shard_index}/{args.shard_count}: {len(records)} videos', flush=True)
    if args.dry_run:
        for r in records:
            print(r['video_id'], r['pending_masks'])
        return
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(args.threads)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    sys.path.insert(0, str(SDP / 'sam3'))
    cache = []

    def model_loader():
        if not cache:
            import sam3.model_builder as builder
            from sam3.model.sam3_image_processor import Sam3Processor
            if args.device == 'cpu':
                # Upstream's optional position-cache warmup allocates on CUDA.
                # Fill these caches lazily on the input device during inference.
                position_init = builder.PositionEmbeddingSine.__init__
                def cpu_position_init(self, *positional, **keywords):
                    keywords['precompute_resolution'] = None
                    position_init(self, *positional, **keywords)
                builder.PositionEmbeddingSine.__init__ = cpu_position_init
                coordinates = builder.TransformerDecoder._get_coords
                builder.TransformerDecoder._get_coords = staticmethod(
                    lambda height, width, device: coordinates(height, width, 'cpu'))
                from sam3.model import vitdet
                # The fused GPU MLP forces BF16 even when the model is FP32.
                vitdet.addmm_act = lambda activation, linear, values: activation()(linear(values))
            print('Loading local SAM3 checkpoint...', flush=True)
            model = builder.build_sam3_image_model(device=args.device, checkpoint_path=str(SDP / 'sam3.pt'),
                bpe_path=str(SDP / 'sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz'),
                load_from_HF=False, enable_inst_interactivity=True)
            if args.device == 'cuda' and args.precision == 'fp16':
                # The tracker constructor enters a persistent BF16 context, which
                # overrides our requested precision. Restore the outer FP16 AMP
                # context so Turing GPUs can use their native tensor cores.
                tracker = model.inst_interactive_predictor.model
                tracker.bf16_context.__exit__(None, None, None)
                from sam3.model import vitdet
                # The fused helper also unconditionally casts its operands to
                # BF16. Use the equivalent operations under the FP16 context.
                vitdet.addmm_act = lambda activation, linear, values: activation()(linear(values))
                print(f'Effective CUDA autocast: {torch.get_autocast_dtype("cuda")}', flush=True)
            if args.instance_only:
                enable_instance_only(model)
            cache.extend([model, Sam3Processor(model, device=args.device)])
        return cache

    logs = SDP / 'logs'
    logs.mkdir(exist_ok=True)
    status_path = logs / f'masks_worker_{args.shard_index}.json'
    results, errors = [], []
    amp = nullcontext() if args.precision == 'fp32' else torch.autocast('cuda',
        dtype=torch.float16 if args.precision == 'fp16' else torch.bfloat16)
    with torch.inference_mode(), amp:
        args.remaining_frames = args.frame_budget
        for record in records:
            try:
                result = process(record, args.output, model_loader, args, status_path)
                results.append(result)
                if args.remaining_frames is not None:
                    args.remaining_frames -= result['frames_processed']
                    if args.remaining_frames <= 0:
                        break
            except Exception as exc:
                traceback.print_exc()
                errors.append(dict(video_id=record['video_id'], error=str(exc)))
                atomic_json(logs / f'masks_errors_{args.shard_index}.json', errors)
                if args.device == 'cuda':
                    torch.cuda.empty_cache()
                if args.frame_budget is not None:
                    break
    limited = args.frame_budget is not None and args.remaining_frames <= 0
    final = dict(state='finished_with_errors' if errors else ('batch_complete' if limited else 'complete'), pid=os.getpid(),
                 device=args.device, frame_budget=args.frame_budget,
                 videos=len(results), generated=sum(r['generated'] for r in results),
                 reused=sum(r['reused'] for r in results), errors=errors, updated_at=time.time())
    atomic_json(status_path, final)
    print(json.dumps(final), flush=True)
    if errors:
        sys.exit(1)


if __name__ == '__main__':
    main()
