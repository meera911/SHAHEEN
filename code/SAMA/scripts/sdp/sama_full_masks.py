#!/usr/bin/env python3
"""Full-frame SAMA grounding and tracking with bounded video decoding memory."""
import csv
import json
import math
import os
import random
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from test_sama_videos import save_json


def annotation_tracks(record):
    root = ET.parse(record['boxes']).getroot()
    size = root.find('./meta/original_size')
    if size is None:
        size = root.find('./meta/task/original_size')
    sx = record['width'] / int(size.findtext('width'))
    sy = record['height'] / int(size.findtext('height'))
    tracks = []
    for element in root.findall('track'):
        track = int(element.get('id'))
        if track not in record['tracks']:
            continue
        boxes = []
        for box in element.findall('box'):
            frame = int(box.get('frame'))
            if box.get('outside', '0') == '1' or not 0 <= frame < record['frame_count']:
                continue
            coords = [float(box.get(k)) * (sx if i % 2 == 0 else sy)
                      for i, k in enumerate(('xtl', 'ytl', 'xbr', 'ybr'))]
            coords = [max(0, min(value, record['width'] if i % 2 == 0 else record['height']))
                      for i, value in enumerate(coords)]
            if not all(math.isfinite(x) for x in coords) or coords[2] <= coords[0] or coords[3] <= coords[1]:
                raise ValueError('Invalid annotation box')
            boxes.append(dict(frame=frame, xyxy=coords, occluded=box.get('occluded', '0') == '1'))
        candidates = [b for b in boxes if not b['occluded']] or boxes
        if not candidates:
            raise ValueError(f'No visible box for track {track}')
        anchor = max(candidates, key=lambda b: (b['xyxy'][2] - b['xyxy'][0]) * (b['xyxy'][3] - b['xyxy'][1]))
        tracks.append(dict(track_id=track, label=element.get('label'), anchor=anchor,
                           annotated_frames=len(boxes)))
    if {t['track_id'] for t in tracks} != set(record['tracks']):
        raise ValueError('Annotation track IDs differ from the audited dataset')
    return tracks


class VideoFrames:
    """Decode a small block at a time, including during backward propagation."""
    def __init__(self, record, model=None, block_size=64):
        import cv2
        self.record, self.model, self.block_size = record, model, block_size
        self.cap = cv2.VideoCapture(record['video'])
        self.next_frame = 0
        self.rgb_cache, self.tensor_cache = {}, {}

    def __len__(self):
        return self.record['frame_count']

    def rgb(self, index):
        import cv2
        from PIL import Image
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index not in self.rgb_cache:
            first = index // self.block_size * self.block_size
            # MOV timestamp gaps make CAP_PROP_POS_FRAMES unreliable. Count decoded
            # frames from the beginning when moving backward; never seek by time.
            if first < self.next_frame:
                self.cap.release()
                self.cap = cv2.VideoCapture(self.record['video'])
                self.next_frame = 0
            while self.next_frame < first:
                if not self.cap.grab():
                    raise RuntimeError(f'Cannot decode source frame {self.next_frame}')
                self.next_frame += 1
            self.rgb_cache, self.tensor_cache = {}, {}
            for frame in range(first, min(first + self.block_size, len(self))):
                ok, bgr = self.cap.read()
                if not ok:
                    raise RuntimeError(f'Cannot decode source frame {frame}')
                self.next_frame += 1
                self.rgb_cache[frame] = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return self.rgb_cache[index]

    def __getitem__(self, index):
        import numpy as np
        import torch
        self.rgb(index)
        if index not in self.tensor_cache:
            pixels = self.model.extra_image_processor.apply_image(np.asarray(self.rgb_cache[index]))
            pixels = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
            self.tensor_cache[index] = self.model.grounding_encoder.preprocess_image(pixels).half()
        return self.tensor_cache[index]

    def close(self):
        self.cap.release()
        self.rgb_cache.clear()
        self.tensor_cache.clear()


def segmentation_embedding(model, tokenizer, image, box):
    """Use a boxed anchor solely to identify the requested object to SAMA's VLM."""
    import torch
    from PIL import ImageDraw
    random.seed(0)
    torch.manual_seed(0)
    marked = image.copy()
    ImageDraw.Draw(marked).rectangle(box, outline=(255, 0, 0), width=max(3, image.width // 300))
    question = 'Please segment the object inside the red rectangle.'
    pixels = model.transformer(marked).unsqueeze(0).repeat(5, 1, 1, 1).to('cuda', dtype=torch.float16)
    frame_tokens = '<img>' + '<IMG_CONTEXT>' * model.patch_token + '</img>\n'
    text = frame_tokens * 5 + '<IMG_CONTEXT>' * 5 + '\n' + question
    prompt = model.template['INSTRUCTION'].format(input=text.strip(), round=1, bot_name=model.bot_name)
    ids = torch.tensor(tokenizer.encode(prompt), device='cuda').unsqueeze(0)
    with torch.inference_mode():
        features = torch.cat([model.extract_feature(batch) for batch in pixels.split(4)], dim=0)
        generated = model.generate(pixel_values=pixels, visual_features=features, input_ids=ids,
            attention_mask=torch.ones_like(ids, dtype=torch.bool), prompts=question,
            sparse_indices=list(range(5)), dense_indices=list(range(5)),
            generation_config=model.gen_config, bos_token_id=tokenizer.bos_token_id,
            stopping_criteria=model.stop_criteria, output_hidden_states=True, return_dict_in_generate=True)
        prediction = tokenizer.decode(generated.sequences[0], skip_special_tokens=False).strip()
        hidden = torch.cat([step[-1][0] for step in generated.hidden_states], dim=0)
        get_seg = sys.modules[model.__class__.__module__].get_seg_hidden_states
        selected = get_seg(hidden, generated.sequences[0][:-1], seg_id=model.seg_token_idx)
        if not len(selected):
            raise RuntimeError(f'SAMA emitted no segmentation token: {prediction}')
        embedding = model.text_hidden_fcs(selected[:1]).detach()
    return embedding, marked, prediction, len(selected), question


def enable_state_offload(model):
    """Keep bulky tracking memories on CPU, while small object pointers stay on GPU."""
    predictor = model.grounding_encoder.sam2_model
    original = predictor._consolidate_temp_output_across_obj
    def consolidate(inference_state, *args, **kwargs):
        output = original(inference_state, *args, **kwargs)
        output['obj_ptr'] = output['obj_ptr'].to(inference_state['device'])
        return output
    predictor._consolidate_temp_output_across_obj = consolidate


def track_complete(directory, signature, count):
    path = directory / 'result.json'
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    if result.get('state') != 'complete' or result.get('run_signature') != signature or result.get('frames') != count:
        return None
    if not all((directory / f'frame_{i:06d}.png').is_file() for i in range(count)):
        return None
    return result


def generate_track(model, tokenizer, record, track, directory, signature, update):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    directory.mkdir(parents=True, exist_ok=True)
    source = VideoFrames(record, model)
    anchor = track['anchor']['frame']
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    metrics = dict(reference_frames=0, reference_empty_frames=0, empty_on_reference_frames=0,
        nonempty_masks=0, iou_sum=0.0, dice_sum=0.0)
    manifest = {}
    try:
        with torch.inference_mode():
            embedding, marked, prediction, seg_count, question = segmentation_embedding(
                model, tokenizer, source.rgb(anchor), track['anchor']['xyxy'])
            marked.save(directory / 'prompt.jpg')
            predictor = model.grounding_encoder.sam2_model
            state = model.grounding_encoder.get_sam2_embeddings(source)
            state.update(offload_video_to_cpu=True, offload_state_to_cpu=True, storage_device=torch.device('cpu'))
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                # Match SAMA's five language-conditioning frames, beginning at the anchor.
                for frame in range(anchor, min(anchor + 5, len(source))):
                    predictor.add_language_embd(state, frame, 100, embedding.unsqueeze(0), inference=True)
                for reverse in (False, True):
                    if reverse and anchor == 0:
                        continue
                    for frame, object_ids, logits in predictor.propagate_in_video(
                            state, start_frame_idx=anchor, reverse=reverse):
                        if frame in manifest:
                            continue
                        mask = (F.interpolate(logits[:, :1], size=(record['height'], record['width']),
                            mode='bilinear', align_corners=False)[0, 0] > 0).cpu().numpy()
                        target = directory / f'frame_{frame:06d}.png'
                        temporary = target.with_suffix('.tmp.png')
                        Image.fromarray(mask.astype(np.uint8) * 255).save(temporary)
                        temporary.replace(target)
                        foreground = int(mask.sum())
                        metrics['nonempty_masks'] += foreground > 0
                        row = dict(frame=frame, timestamp_seconds=round(frame / record['fps'], 5),
                            mask=target.name, foreground_pixels=foreground, reference_iou='', reference_dice='')
                        # Reference masks are opened only after generating and saving SAMA's prediction.
                        reference_path = Path(record['masks']) / f'track_{track["track_id"]}' / target.name
                        if reference_path.exists():
                            reference = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE) > 0
                            intersection = int(np.count_nonzero(reference & mask))
                            union = int(np.count_nonzero(reference | mask))
                            denominator = int(reference.sum()) + foreground
                            iou = intersection / union if union else 1.0
                            dice = 2 * intersection / denominator if denominator else 1.0
                            metrics['reference_frames'] += 1
                            metrics['reference_empty_frames'] += not np.any(reference)
                            metrics['empty_on_reference_frames'] += foreground == 0
                            metrics['iou_sum'] += iou
                            metrics['dice_sum'] += dice
                            row.update(reference_iou=round(iou, 6), reference_dice=round(dice, 6))
                        manifest[frame] = row
                        if len(manifest) % 10 == 0 or len(manifest) == len(source):
                            update(track_id=track['track_id'], track_frames_done=len(manifest), track_frames_total=len(source))
        if set(manifest) != set(range(record['frame_count'])):
            raise RuntimeError('Full-video frame coverage is incomplete')
        with (directory / 'manifest.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(next(iter(manifest.values()))))
            writer.writeheader()
            writer.writerows(manifest[i] for i in sorted(manifest))
        count = metrics['reference_frames']
        result = dict(state='complete', run_signature=signature, video_id=record['video_id'],
            track_id=track['track_id'], frames=len(manifest), anchor=track['anchor'],
            question=question, generated_text=prediction, generated_segmentation_tokens=seg_count,
            input_boxes_used=True, input_masks_used=False, reference_caption_used=False,
            mask_source='SAMA language embedding and its integrated SAM2 decoder',
            mean_iou_vs_sam3=metrics['iou_sum'] / count if count else None,
            mean_dice_vs_sam3=metrics['dice_sum'] / count if count else None,
            comparison='SAM3 pseudo-reference overlap, not ground-truth accuracy. SAMA uses one anchor box; SAM3 used per-frame boxes.',
            seconds=round(time.monotonic() - started, 2),
            peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 1024**2), **metrics)
        save_json(directory / 'result.json', result)
        return result
    finally:
        source.close()


def render_overlay(record, directory, results, update):
    import cv2
    import imageio_ffmpeg
    import numpy as np
    import subprocess
    cap = cv2.VideoCapture(record['video'])
    target = directory / 'overlay.mp4'
    temporary = directory / 'overlay.partial.mp4'
    width = min(960, record['width']) // 2 * 2
    height = round(width * record['height'] / record['width']) // 2 * 2
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(record['fps']),
        '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '25',
        '-threads', '1', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary)]
    colors = [(60, 255, 70), (255, 110, 30), (40, 160, 255), (255, 60, 200), (250, 230, 50)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for frame in range(record['frame_count']):
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f'Cannot render source frame {frame}')
            rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (width, height))
            for track_index, result in enumerate(results):
                mask = cv2.imread(str(directory / f'track_{result["track_id"]}' / f'frame_{frame:06d}.png'), 0)
                if mask is None:
                    raise RuntimeError('Overlay encountered a missing mask')
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) > 0
                color = colors[track_index % len(colors)]
                rgb[mask] = (rgb[mask].astype(np.float32) * 0.55 + np.asarray(color) * 0.45).astype(np.uint8)
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(rgb, contours, -1, color, 1)
                if np.any(mask):
                    ys, xs = np.where(mask)
                    cv2.putText(rgb, str(result['track_id']), (int(xs.mean()), int(ys.mean())),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            cv2.putText(rgb, f'SAMA | {record["video_id"]} | frame {frame} | {frame/record["fps"]:.2f}s',
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            process.stdin.write(rgb.tobytes())
            if frame % 30 == 0:
                update(phase='rendering_overlay', overlay_frames_done=frame + 1)
        process.stdin.close()
        if process.wait(timeout=60):
            raise RuntimeError('Overlay video encoder failed')
        temporary.replace(target)
    finally:
        cap.release()
        if process.poll() is None:
            process.kill()
            process.wait()
    return str(target)
