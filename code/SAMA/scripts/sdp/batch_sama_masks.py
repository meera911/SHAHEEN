#!/usr/bin/env python3
"""Generate SAMA masks for every annotated target over each complete source video."""
import argparse
import fcntl
import gc
import hashlib
import html
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from urllib.parse import quote

from resume_work import GPU_UUID, LOGS, SDP, gpu_readings, status
from sama_full_masks import annotation_tracks, enable_state_offload, generate_track, render_overlay, track_complete
from test_sama_videos import atomic, records_for_test, save_json


def collect(output, records, signature):
    results, failures, videos = [], [], []
    for record in records:
        done, failed = [], []
        for track in record['tracks']:
            directory = output / record['video_id'] / f'track_{track}'
            for filename, state, collection in [('result.json', 'complete', done), ('error.json', 'failed', failed)]:
                path = directory / filename
                if path.exists():
                    result = json.loads(path.read_text())
                    if result.get('run_signature') == signature and result.get('state') == state:
                        collection.append(result)
                        if state == 'complete':
                            break
        results.extend(done)
        failures.extend(failed)
        overlay = output / record['video_id'] / 'overlay.mp4'
        videos.append((record, done, failed, overlay))
    return results, failures, videos


def report(output, records, signature):
    results, failures, videos = collect(output, records, signature)
    count = sum(r['reference_frames'] for r in results)
    frames = sum(r['frames'] for r in results)
    elapsed = sum(r['seconds'] for r in results)
    summary = dict(videos_total=len(records), tracks_total=sum(len(r['tracks']) for r in records),
        videos_complete=sum(len(done) == len(record['tracks']) and overlay.exists() for record, done, failed, overlay in videos),
        tracks_complete=len(results), tracks_failed=len(failures), generated_masks=frames,
        total_expected_masks=sum(r['frame_count'] * len(r['tracks']) for r in records),
        nonempty_masks=sum(r['nonempty_masks'] for r in results), reference_frames=count,
        empty_on_reference_frames=sum(r['empty_on_reference_frames'] for r in results),
        mean_iou_vs_sam3=sum(r['iou_sum'] for r in results) / count if count else None,
        mean_dice_vs_sam3=sum(r['dice_sum'] for r in results) / count if count else None,
        end_to_end_mask_fps=frames / elapsed if elapsed else None,
        peak_gpu_mb=max((r['peak_gpu_mb'] for r in results), default=0),
        quality_validated=False, metric_reference='SAM3 pseudo-masks, not manually verified ground truth',
        report=str(output / 'index.html'), updated_at=time.time())
    parts = ['<!doctype html><meta charset="utf-8"><title>Full-video SAMA masks</title>',
        '<style>body{font:16px system-ui;max-width:1250px;margin:24px auto;padding:0 16px;line-height:1.5}'
        'details{padding:12px;border:1px solid #bbb;margin:12px 0}video,img{max-width:100%}'
        '.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}table{border-collapse:collapse}'
        'td,th{border:1px solid #bbb;padding:8px;text-align:left}@media(max-width:750px){.pair{grid-template-columns:1fr}}</style>',
        '<h1>' + html.escape(json.loads((output / 'run.json').read_text())['runtime']['repo'].split('/')[-1]) + ' full-video masks</h1>',
        f'<p><strong>{summary["videos_complete"]}/{summary["videos_total"]} videos complete; '
        f'{len(results)}/{summary["tracks_total"]} targets complete; {len(failures)} targets failed; '
        f'{frames:,}/{summary["total_expected_masks"]:,} PNG masks.</strong> Reload to update.</p>',
        '<p>SAMA receives one annotated anchor box, drawn in red, to identify each target. '
        'Its generated [SEG] representation drives its own SAM2 decoder on the original frames. '
        'No SAM3 masks or reference captions are provided to SAMA. '
        'Every source frame is processed, forward and backward from the anchor. '
        'Object IDs in the overlays match annotation track IDs.</p>',
        '<p><strong>Scores are overlap with SAM3 pseudo-masks, not ground-truth accuracy.</strong> '
        'SAM3 used per-frame boxes; SAMA uses one anchor box per target. '
        'Only annotated frames with an existing reference mask are scored. '
        'No fine-tuning has been performed. GPU 1 only, 200 W cap, 75°C cutoff.</p>']
    if count:
        parts.append(f'<p>Frame-weighted proxy IoU: {summary["mean_iou_vs_sam3"]:.3f}; '
            f'Dice: {summary["mean_dice_vs_sam3"]:.3f}; reference frames: {count:,}; '
            f'empty predictions on reference frames: {summary["empty_on_reference_frames"]:,}.</p>')
    for record, done, failed, overlay in videos:
        name = record['video_id']
        parts.append(f'<details><summary>{html.escape(name)} — {len(done)}/{len(record["tracks"])} targets; {len(failed)} failures</summary>')
        source = quote(os.path.relpath(record['video'], output), safe='/')
        if overlay.exists():
            url = quote(os.path.relpath(overlay, output), safe='/')
            parts.append(f'<div class="pair"><div>Original<video controls preload="none" src="{source}"></video></div>'
                f'<div>SAMA overlay<video controls preload="none" src="{url}"></video></div></div>')
        else:
            parts.append(f'<p><a href="{source}">Original video</a>; overlay pending.</p>')
        if done:
            parts.append('<table><tr><th>Target</th><th>Proxy IoU</th><th>Nonempty frames</th><th>Files</th></tr>')
            for result in done:
                track = result['track_id']
                path = quote(f'{name}/track_{track}', safe='/')
                score = result['mean_iou_vs_sam3']
                parts.append(f'<tr><td>{track}</td><td>{score:.3f}</td><td>{result["nonempty_masks"]}/{result["frames"]}</td>'
                    f'<td><a href="{path}/prompt.jpg">Anchor box</a> · '
                    f'<a href="{path}/manifest.csv">Mask manifest</a> · '
                    f'<a href="{path}/result.json">Metrics</a></td></tr>' if score is not None else
                    f'<tr><td>{track}</td><td>unscored</td><td>{result["nonempty_masks"]}/{result["frames"]}</td><td></td></tr>')
            parts.append('</table>')
        for failure in failed:
            parts.append('<p>Failed target ' + str(failure['track_id']) + ': ' + html.escape(failure['error']) + '</p>')
        parts.append('</details>')
    atomic(output / 'index.html', '\n'.join(parts))
    save_json(output / 'summary.json', summary)
    save_json(output / 'metrics.json', dict(summary=summary, tracks=results, failures=failures))
    return summary


def worker(args, records, signature):
    import cv2
    import torch
    from run_sama import load_runtime, parse_args
    if torch.cuda.device_count() != 1 or os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID:
        raise RuntimeError('Only physical GPU 1 may be visible')
    progress = {}
    def update(**values):
        progress.update(values, updated_at=time.time())
        save_json(args.output / 'progress.json', progress)
    update(phase='loading_model')
    model, tokenizer = load_runtime(parse_args(['--model', str(args.model), '--load-in-4bit', '--max-new-tokens', '64']))
    if args.model.name == 'SAMA_8B':
        extract_feature = model.extract_feature
        def bounded_vision(pixels):
            return torch.cat([extract_feature(batch) for batch in pixels.split(2)], dim=0)
        model.extract_feature = bounded_vision
    enable_state_offload(model)
    cv2.setNumThreads(2)
    consecutive_failures = 0
    for record in records:
        directory = args.output / record['video_id']
        directory.mkdir(parents=True, exist_ok=True)
        results = []
        overlay_changed = False
        for track in annotation_tracks(record):
            track_dir = directory / f'track_{track["track_id"]}'
            existing = track_complete(track_dir, signature, record['frame_count'])
            if existing:
                results.append(existing)
                continue
            track_dir.mkdir(exist_ok=True)
            save_json(track_dir / 'result.json', dict(state='running', run_signature=signature))
            update(phase='generating_masks', video_id=record['video_id'], track_id=track['track_id'],
                track_frames_done=0, track_frames_total=record['frame_count'])
            try:
                result = generate_track(model, tokenizer, record, track, track_dir, signature, update)
                results.append(result)
                overlay_changed = True
                (track_dir / 'error.json').unlink(missing_ok=True)
                consecutive_failures = 0
                print(f'{record["video_id"]} track {track["track_id"]}: {result["frames"]} masks, '
                    f'{result["nonempty_masks"]} nonempty, proxy IoU={result["mean_iou_vs_sam3"]}', flush=True)
            except Exception as exc:
                traceback.print_exc()
                save_json(track_dir / 'error.json', dict(state='failed', run_signature=signature,
                    video_id=record['video_id'], track_id=track['track_id'], error=str(exc)))
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    raise RuntimeError('Stopped after three consecutive target failures') from exc
            finally:
                gc.collect()
                torch.cuda.empty_cache()
        if results and (overlay_changed or not (directory / 'overlay.mp4').exists()):
            update(phase='rendering_overlay', video_id=record['video_id'], track_id=None)
            render_overlay(record, directory, results, update)
        save_json(directory / 'result.json', dict(run_signature=signature, video_id=record['video_id'],
            state='complete' if len(results) == len(record['tracks']) else 'complete_with_failures',
            tracks_complete=len(results), tracks_total=len(record['tracks']),
            frames=record['frame_count'], full_video=True))
    update(phase='complete', video_id=None, track_id=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=SDP / 'SDP-sama/full_masks_4b')
    parser.add_argument('--model', type=Path, default=SDP / '.checkpoints/SAMA_4B')
    parser.add_argument('--videos', nargs='+')
    parser.add_argument('--wait-for-lock', action='store_true')
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    records = records_for_test(args.videos)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        manifest = json.loads((args.output / 'run.json').read_text())
        return worker(args, records, manifest['signature'])
    runtime = json.loads((args.model / 'sdp_runtime.json').read_text())
    settings = dict(model=str(args.model), runtime=runtime,
        engine_sha256=hashlib.sha256(Path(__file__).with_name('sama_full_masks.py').read_bytes()).hexdigest(),
        dataset_sha256=hashlib.sha256((SDP / 'SDP-sama/dataset.json').read_bytes()).hexdigest(),
        method='SAMA [SEG] from one red-box anchor per track; integrated SAM2 forward/backward full-video tracking',
        decoder_precision='fp16', language_quantization='nf4', input_masks_used=False,
        comparison='SAM3 pseudo-reference overlap; not ground-truth accuracy')
    if args.model.name == 'SAMA_8B':
        settings['vision_batch_size'] = 2
    manifest = dict(**settings, signature=hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest())
    manifest_path = args.output / 'run.json'
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if {key: existing.get(key) for key in manifest} != manifest:
            raise RuntimeError('Output belongs to different settings or code; use a new --output')
        # Preserve the audit trail for a verified, compatible decoding repair.
        if 'compatible_decoder_updates' in existing:
            manifest['compatible_decoder_updates'] = existing['compatible_decoder_updates']
    base = dict(sam3_masks_complete=True, sam3_masks=78245, dataset_videos=171, physical_gpu=1,
        gpu_uuid=GPU_UUID, power_limit_w=200, model=runtime['repo'],
        input_masks_used=False, input_boxes_used=True, training_started=False,
        report=str(args.output / 'index.html'), inference_log=str(LOGS / ('sama_full_masks_8b.log' if args.model.name == 'SAMA_8B' else 'sama_full_masks.log')))
    process = None
    with (LOGS / '.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if args.wait_for_lock else fcntl.LOCK_NB))
        try:
            gpu_readings(200)
            save_json(manifest_path, manifest)
            report(args.output, records, manifest['signature'])
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU_UUID, BNB_CUDA_VERSION='118',
                LD_LIBRARY_PATH='/usr/local/cuda-11.8/targets/x86_64-linux/lib', HF_HUB_OFFLINE='1',
                OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
            command = ['/usr/bin/nice', '-n', '19', str(SDP / '.envs/sama/bin/python'), '-u',
                str(Path(__file__).resolve()), '--worker', '--model', str(args.model), '--output', str(args.output)]
            if args.videos:
                command.extend(['--videos', *args.videos])
            with (LOGS / ('sama_full_masks_8b.log' if args.model.name == 'SAMA_8B' else 'sama_full_masks.log')).open('a') as log:
                process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            started = time.time()
            previous_done = -1
            while process.poll() is None:
                path = args.output / 'progress.json'
                progress = json.loads(path.read_text()) if path.exists() else {}
                timestamp = max(started, progress.get('updated_at', 0))
                if time.time() - timestamp > 600:
                    raise RuntimeError('Mask generation has made no progress for ten minutes')
                if shutil.disk_usage(args.output).free < 2 * 1024**3:
                    raise RuntimeError('Stopped to retain 2 GB of free disk space')
                summary = report(args.output, records, manifest['signature'])
                if summary['tracks_complete'] != previous_done:
                    print(f'{summary["videos_complete"]}/{len(records)} videos; '
                        f'{summary["tracks_complete"]}/{summary["tracks_total"]} targets complete; '
                        f'{summary["tracks_failed"]} failed', flush=True)
                    previous_done = summary['tracks_complete']
                status(state='sama_full_masks_running', sama_pid=process.pid, sama_inference_enabled=True,
                    masks_complete=False, masks=summary['generated_masks'],
                    progress=summary, current=progress, gpu=gpu_readings(200), **base)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            summary = report(args.output, records, manifest['signature'])
            if process.returncode:
                raise RuntimeError(f'Full-mask worker exited with code {process.returncode}; see the inference log')
            state = 'sama_full_masks_complete' if not summary['tracks_failed'] else 'sama_full_masks_complete_with_failures'
            status(state=state, sama_inference_enabled=False, masks=summary['generated_masks'],
                masks_complete=summary['generated_masks'] == summary['total_expected_masks'], progress=summary, **base)
        except BaseException as exc:
            status(state='needs_attention', sama_inference_enabled=False, masks_complete=False, error=str(exc), **base)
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
