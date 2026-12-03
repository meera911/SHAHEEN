#!/usr/bin/env python3
"""Generate masks with SAMA's language-conditioned SAM2 decoder, without input masks."""
import argparse
import csv
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from resume_work import GPU_UUID, LOGS, SDP, gpu_readings, status


def infer(args, record, destination):
    import cv2
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from run_sama import load_runtime, parse_args, read_frames
    if torch.cuda.device_count() != 1 or os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID:
        raise RuntimeError('Only physical GPU 1 may be visible')
    runtime_args = parse_args(['--model', str(args.model), '--load-in-4bit', '--max-new-tokens', '64'])
    model, tokenizer = load_runtime(runtime_args)
    extract_feature = model.extract_feature
    def bounded_vision(pixels):
        return torch.cat([extract_feature(batch) for batch in pixels.split(4)], dim=0)
    model.extract_feature = bounded_vision
    if args.sampling == 'contiguous':
        indices = list(range(args.start_frame, min(record['frame_count'], args.start_frame + args.frames)))
    else:
        indices = sorted(set(np.linspace(args.start_frame, record['frame_count'] - 1, args.frames).round().astype(int).tolist()))
    if len(indices) < 5:
        raise ValueError('At least five source frames are required')
    images = read_frames(record['video'], indices)
    question = '<image>\nPlease segment ' + args.target.rstrip('.') + '.'
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        result = model.predict_forward(video=images, text=question, tokenizer=tokenizer,
            prediction_only=False, max_frames=min(32, len(indices)))
    masks = result.get('prediction_masks') or []
    metadata = dict(video_id=record['video_id'], video=record['video'], question=question,
        target=args.target, prediction=result['prediction'], frame_indices=indices,
        timestamps_seconds=[round(i / record['fps'], 3) for i in indices],
        mask_source='SAMA language-conditioned integrated SAM2 decoder',
        input_masks_used=False, input_boxes_used=False, reference_caption_used=False,
        physical_gpu=1, quantization='nf4_language_model', grounding_precision='float16',
        segmentation_tokens_generated=result['prediction'].count('[SEG]'),
        objects=len(masks), seconds=round(time.monotonic() - started, 2),
        peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 1024**2),
        runtime=json.loads((args.model / 'sdp_runtime.json').read_text()),
        sampling=args.sampling, full_video=len(indices) == record['frame_count'], vision_batch_size=4)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'result.json').write_text(json.dumps(metadata, indent=2) + '\n')
    if not masks:
        raise RuntimeError('SAMA did not produce a segmentation mask; inspect the generated text in result.json')
    rows, overlays = [], []
    for object_index, object_masks in enumerate(masks):
        if object_masks.shape != (len(indices), record['height'], record['width']):
            raise RuntimeError(f'Mask/frame alignment mismatch: {object_masks.shape}')
        object_dir = destination / f'object_{object_index:02d}'
        object_dir.mkdir(exist_ok=True)
        for frame, mask in zip(indices, object_masks):
            path = object_dir / f'frame_{frame:06d}.png'
            binary = mask.astype(np.uint8) * 255
            Image.fromarray(binary).save(path)
            rows.append(dict(object_id=object_index, frame=frame, timestamp_seconds=round(frame / record['fps'], 3),
                mask=str(path.relative_to(destination)), foreground_pixels=int(mask.sum())))
    for position, (frame, image) in enumerate(zip(indices, images)):
        preview = image.copy()
        for object_index, object_masks in enumerate(masks):
            color = [(0, 255, 80), (255, 80, 40), (40, 150, 255)][object_index % 3]
            alpha = Image.fromarray(object_masks[position].astype(np.uint8) * 110)
            preview = Image.composite(Image.new('RGB', image.size, color), preview, alpha)
            contours, _ = cv2.findContours(object_masks[position].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            array = np.array(preview)
            cv2.drawContours(array, contours, -1, color, 3)
            preview = Image.fromarray(array)
        preview.thumbnail((960, 540))
        draw = ImageDraw.Draw(preview)
        draw.rectangle((0, 0, preview.width, 24), fill='black')
        draw.text((6, 5), f'{record["video_id"]} | source frame {frame} | {frame/record["fps"]:.2f}s', fill='white')
        overlays.append(preview)
    durations = [max(40, round((b - a) / record['fps'] * 1000)) for a, b in zip(indices, indices[1:])]
    durations.append(durations[-1] if durations else 200)
    overlays[0].save(destination / 'overlay.gif', save_all=True, append_images=overlays[1:], duration=durations, loop=0)
    overlays[0].save(destination / 'overlay_first_frame.jpg')
    with (destination / 'manifest.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata.update(masks=len(rows), nonempty_masks=sum(r['foreground_pixels'] > 0 for r in rows),
        preview=str(destination / 'overlay.gif'), state='complete')
    (destination / 'result.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', default='6. 6')
    parser.add_argument('--target', default='the white SUV closest to the camera in the rightmost lane')
    parser.add_argument('--frames', type=int, default=8)
    parser.add_argument('--sampling', choices=['uniform', 'contiguous'], default='uniform')
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--model', type=Path, default=SDP / '.checkpoints/SAMA_4B')
    parser.add_argument('--output', type=Path, default=SDP / 'SDP-sama/segmentation_4b')
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if not 5 <= args.frames <= 256:
        parser.error('Use 5–256 frames for this bounded test')
    record = next((r for r in json.loads((SDP / 'SDP-sama/dataset.json').read_text())['videos'] if r['video_id'] == args.video), None)
    if record is None:
        parser.error('Unknown video')
    if not 0 <= args.start_frame < record['frame_count']:
        parser.error('Start frame is outside the video')
    destination = args.output / args.video
    if args.worker:
        return infer(args, record, destination)
    base = dict(masks_complete=True, masks=78245, videos=171, physical_gpu=1, gpu_uuid=GPU_UUID,
        power_limit_w=200, model='Sunye2311/SAMA_4B', input_masks_used=False,
        current_video=args.video, target=args.target, requested_frames=args.frames, sampling=args.sampling,
        output=str(destination), inference_log=str(LOGS / 'sama_segmentation.log'))
    process = None
    with (LOGS / '.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            gpu_readings(200)
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU_UUID, BNB_CUDA_VERSION='118',
                LD_LIBRARY_PATH='/usr/local/cuda-11.8/targets/x86_64-linux/lib', HF_HUB_OFFLINE='1',
                OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
            command = ['/usr/bin/nice', '-n', '19', str(SDP / '.envs/sama/bin/python'), '-u',
                str(Path(__file__).resolve()), '--worker', '--video', args.video, '--target', args.target,
                '--frames', str(args.frames), '--model', str(args.model), '--output', str(args.output),
                '--sampling', args.sampling, '--start-frame', str(args.start_frame)]
            with (LOGS / 'sama_segmentation.log').open('a') as stream:
                process = subprocess.Popen(command, env=environment, stdout=stream, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 600
            while process.poll() is None:
                if time.monotonic() > deadline:
                    raise RuntimeError('SAMA segmentation exceeded its ten-minute test limit')
                status(state='sama_segmentation_running', sama_pid=process.pid,
                    sama_inference_enabled=True, gpu=gpu_readings(200), **base)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            if process.returncode:
                raise RuntimeError(f'SAMA segmentation exited with code {process.returncode}; see the inference log')
            result = json.loads((destination / 'result.json').read_text())
            status(state='sama_segmentation_complete', sama_inference_enabled=False,
                generated_masks=result['masks'], nonempty_masks=result['nonempty_masks'], preview=result['preview'], **base)
        except BaseException as exc:
            status(state='needs_attention', sama_inference_enabled=False, error=str(exc), **base)
            raise
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == '__main__':
    def stop(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')
    signal.signal(signal.SIGTERM, stop)
    main()
