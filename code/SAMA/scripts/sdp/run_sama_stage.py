#!/usr/bin/env python3
"""Verify a prepared SAMA checkpoint and run a pilot on monitored GPU 1."""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from resume_work import GPU_UUID, LOGS, SDP, gpu_readings, status

PYTHON = str(SDP / '.envs/sama/bin/python')
SCRIPTS = SDP / 'SAMA/scripts/sdp'
MODEL = SDP / '.checkpoints/SAMA_1B'
WEIGHTS_SHA256 = '4e16eb9601b970e0a12666e2911b4b55dc9e4b7225401f085ac8d77359a4d9af'


def live_setup(pid):
    try:
        command = Path(f'/proc/{pid}/cmdline').read_text()
        return any(name in command for name in ('scripts/sdp/setup_sama.py',
            'scripts/sdp/download_sama_weights.py', 'scripts/sdp/prepare_sama_4b.py'))
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setup-pid', type=int, default=0)
    parser.add_argument('--setup-log', type=Path, default=LOGS / 'sama_setup_xet.log')
    parser.add_argument('--videos', nargs='+', default=['6. 6'])
    parser.add_argument('--frames', type=int, default=16)
    parser.add_argument('--output', type=Path, default=SDP / 'SDP-sama/results')
    parser.add_argument('--view', choices=['full', 'action'], default='full')
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--load-in-4bit', action='store_true')
    parser.add_argument('--wait-for-lock', action='store_true', help='Queue behind the current pipeline stage')
    parser.add_argument('--inference-log', type=Path, default=LOGS / 'sama_smoke.log')
    parser.add_argument('--compare-with', type=Path, help='Compare matched inputs and prompts against an earlier pilot')
    parser.add_argument('--prompt-style', choices=['general', 'events'], default='general')
    parser.add_argument('--all-tracks', action='store_true')
    args = parser.parse_args()
    runtime = json.loads((args.model / 'sdp_runtime.json').read_text())
    base = dict(masks_complete=True, masks=78245, videos=171, physical_gpu=1,
                gpu_uuid=GPU_UUID, power_limit_w=200,
                model=runtime['repo'], quantization='nf4_language_model' if args.load_in_4bit else None,
                prompt_style=args.prompt_style,
                setup_log=str(args.setup_log))
    environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': GPU_UUID,
                   'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1',
                   'HF_HUB_OFFLINE': '1'}
    if args.load_in_4bit:
        cuda_libraries = '/usr/local/cuda-11.8/targets/x86_64-linux/lib'
        environment.update(BNB_CUDA_VERSION='118',
            LD_LIBRARY_PATH=cuda_libraries + (':' + environment['LD_LIBRARY_PATH'] if environment.get('LD_LIBRARY_PATH') else ''))
    worker = None
    with (LOGS / '.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if args.wait_for_lock else fcntl.LOCK_NB))
        try:
            while live_setup(args.setup_pid):
                progress_file = LOGS / 'sama_download_progress.json'
                progress = json.loads(progress_file.read_text()) if progress_file.exists() else {}
                status(state='downloading_sama', setup_pid=args.setup_pid,
                       downloads_enabled=True, sama_inference_enabled=False, download=progress, **base)
                time.sleep(10)
            status(state='verifying_sama_checkpoint', **base)
            manifest_path = args.model / 'weights_manifest.json'
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text())
                if manifest['repo'] != runtime['repo'] or manifest['revision'] != runtime['revision']:
                    raise RuntimeError('Checkpoint manifest does not match the prepared runtime')
                files = manifest['files']
            elif runtime['repo'] == 'Sunye2311/SAMA_1B':
                files = [dict(filename='model.safetensors', size=3561190496, sha256=WEIGHTS_SHA256)]
            else:
                raise RuntimeError('Missing pinned weights manifest')
            for item in files:
                if Path(item['filename']).name != item['filename']:
                    raise RuntimeError('Invalid checkpoint filename')
                weights = args.model / item['filename']
                if not weights.exists() or weights.stat().st_size != item['size']:
                    raise RuntimeError(f'Checkpoint download did not finish: {weights}')
                digest = hashlib.sha256()
                with weights.open('rb') as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(block)
                if digest.hexdigest() != item['sha256']:
                    raise RuntimeError(f'Checkpoint checksum mismatch: {weights.name}')
            with (LOGS / 'sama_code_setup.log').open('a') as stream:
                subprocess.run(['/usr/bin/nice', '-n', '19', PYTHON, str(SCRIPTS / 'setup_sama.py'),
                                '--code-only', '--repo', runtime['repo'], '--model', str(args.model)], env=environment, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
            gpu_readings(200)
            results = []
            for video in args.videos:
                started = time.time()
                command = ['/usr/bin/nice', '-n', '19', PYTHON,
                        '-u', str(SCRIPTS / 'run_sama.py'), '--video', video,
                        '--frames', str(args.frames), '--output', str(args.output), '--view', args.view,
                        '--model', str(args.model), '--prompt-style', args.prompt_style]
                command.extend(['--all-tracks'] if args.all_tracks else ['--track', '0'])
                if args.load_in_4bit:
                    command.append('--load-in-4bit')
                with args.inference_log.open('a') as stream:
                    worker = subprocess.Popen(command, env=environment, stdout=stream, stderr=subprocess.STDOUT)
                while worker.poll() is None:
                    status(state='running_sama', sama_pid=worker.pid, current_video=video,
                           completed_results=results, downloads_enabled=False,
                           sama_inference_enabled=True, gpu=gpu_readings(200),
                           inference_log=str(args.inference_log), **base)
                    try:
                        worker.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                if worker.returncode:
                    raise RuntimeError(f'SAMA test exited with code {worker.returncode}; see {args.inference_log}.')
                result = args.output / (video + '.json')
                if not result.exists() or result.stat().st_mtime < started:
                    raise RuntimeError('SAMA did not write a new result.')
                data = json.loads(result.read_text())
                if not data.get('predictions') or any(not x['prediction'].strip() for x in data['predictions']):
                    raise RuntimeError('SAMA returned an empty answer.')
                results.append(str(result))
                print(f'Saved {result}', flush=True)
            comparison = None
            if args.compare_with:
                from compare_sama_pilot import compare
                comparison = str(compare(args.compare_with, args.output, args.videos))
            status(state='sama_pilot_complete' if len(results) > 1 else 'sama_smoke_complete',
                   result=results[-1], results=results, comparison=comparison,
                   sama_inference_enabled=False, downloads_enabled=False, **base)
            return 0
        except Exception as exc:
            if worker is not None and worker.poll() is None:
                worker.terminate()
                try:
                    worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
            status(state='needs_attention', error=str(exc), **base)
            print(str(exc), file=sys.stderr, flush=True)
            return 1


if __name__ == '__main__':
    sys.exit(main())
