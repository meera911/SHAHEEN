#!/usr/bin/env python3
"""Resume download -> real GPU smoke test -> 171 descriptions -> all native masks."""
import fcntl
import html
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from resume_work import GPU_UUID, LOGS, SDP, gpu_readings
from setup_sama import REVISIONS
from test_sama_videos import atomic, save_json

HERE = Path(__file__).resolve().parent
MODEL = SDP / '.checkpoints/SAMA_8B'
PYTHON = str(SDP / '.envs/sama/bin/python')
OUTPUT = SDP / 'SDP-sama'
ACTIVE = None
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU_UUID, BNB_CUDA_VERSION='118',
    LD_LIBRARY_PATH='/usr/local/cuda-11.8/targets/x86_64-linux/lib', HF_HUB_OFFLINE='1',
    OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def comparison():
    target = OUTPUT / 'comparison_4b_8b'
    target.mkdir(exist_ok=True)
    text = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>SAMA 4B / 8B comparison</title>',
        '<style>body{font:15px system-ui;max-width:1300px;margin:30px auto;padding:0 20px;line-height:1.6}details{border:1px solid #ddd;padding:15px;margin:15px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:24px}a{color:#0a4d8c}@media(max-width:750px){.pair{grid-template-columns:1fr}}</style>',
        '<h1>SAMA-4B / SAMA-8B video review</h1><p>Identical source videos and description prompts. '
        'Language models use NF4; other modules remain FP16. No fine-tuning. '
        'Descriptions are unverified. Mask scores compare against SAM3 pseudo-masks, not human ground truth.</p>',
        '<p><a href="../video_tests_4b/index.html">4B descriptions</a> · <a href="../video_tests_8b/index.html">8B descriptions</a> · '
        '<a href="../full_masks_4b/index.html">4B masks</a> · <a href="../full_masks_8b/index.html">8B masks</a></p>']
    for row in read(OUTPUT / 'dataset.json').get('videos', []):
        text.append('<details><summary>' + html.escape(row['video_id']) + '</summary><div class="pair">')
        for suffix in ['4b', '8b']:
            result = read(OUTPUT / ('video_tests_' + suffix) / (row['video_id'] + '.json'))
            scene = next((p['prediction'] for p in result.get('predictions', []) if p['track_id'] is None), 'Pending')
            text.append('<article><h3>SAMA-' + suffix.upper() + '</h3><p>' + html.escape(scene) + '</p></article>')
        text.append('</div></details>')
    atomic(target / 'index.html', '\n'.join(text) + '</html>')


def publish(stage, **extra):
    save_json(LOGS / 'sama_8b_pipeline.json', dict(stage=stage, updated_at=time.time(),
        model='Sunye2311/SAMA_8B', physical_gpu=1, power_limit_w=200, cutoff_c=75,
        descriptions=read(OUTPUT / 'video_tests_8b/summary.json'),
        masks=read(OUTPUT / 'full_masks_8b/summary.json'), **extra))


def run(command, stage, gpu=False):
    global ACTIVE
    publish(stage)
    with (LOGS / 'sama_8b_pipeline.log').open('a') as log:
        ACTIVE = subprocess.Popen(['/usr/bin/nice', '-n', '19', *command], env=ENV,
            stdout=log, stderr=subprocess.STDOUT)
        try:
            while ACTIVE.poll() is None:
                if gpu:
                    gpu_readings(200)
                publish(stage)
                comparison()
                try:
                    ACTIVE.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            if ACTIVE.returncode:
                raise RuntimeError(stage + ' failed. See logs/sama_8b_pipeline.log and the stage worker log.')
        finally:
            if ACTIVE.poll() is None:
                ACTIVE.terminate()
                try:
                    ACTIVE.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    ACTIVE.kill()
                    ACTIVE.wait()
            ACTIVE = None


def smoke_test():
    revision = REVISIONS['Sunye2311/SAMA_8B']
    existing = read(MODEL / 'runtime_tested.json')
    if existing.get('passed') and existing.get('revision') == revision:
        return
    directory = OUTPUT / 'smoke_8b'
    directory.mkdir(exist_ok=True)
    sys.path.insert(0, str(SDP / 'SAMA/cctvgpt'))
    import imageio_ffmpeg
    source = directory / 'input.mp4'
    row = next(r for r in read(OUTPUT / 'dataset.json')['videos'] if r['video_id'] == '1. 2')
    if not source.exists():
        run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-threads', '1', '-i', row['video'], '-frames:v', '16',
            '-an', '-c:v', 'libx264', '-threads', '1', '-pix_fmt', 'yuv420p', str(source)], 'Preparing a 16-frame smoke video')
    probe = dict(source=str(source), thumbnail=str(directory / 'thumbnail.jpg'),
        max_frames=3600, max_duration=120, result=str(directory / 'probe.json'))
    save_json(directory / 'probe-input.json', probe)
    run([PYTHON, str(SDP / 'SAMA/cctvgpt/media_tools.py'), 'probe', str(directory / 'probe-input.json')], 'Validating smoke video')
    record = read(directory / 'probe.json') | dict(model_key='sama-8b', model='SAMA-8B / NF4 language model')
    job = dict(source=str(source), record=record, kind='analysis', directory=str(directory),
        progress=str(directory / 'progress.json'), result=str(directory / 'result.json'),
        question='Describe the white SUV and its motion.', target='the white SUV', runtime_validation=True)
    save_json(directory / 'input.json', job)
    with (LOGS / '.pipeline.lock').open('a') as lock:
        publish('Waiting for GPU 1 for validation')
        fcntl.flock(lock, fcntl.LOCK_EX)
        gpu_readings(200)
        run([PYTHON, '-u', str(SDP / 'SAMA/cctvgpt/model_worker.py'), str(directory / 'input.json')],
            'Testing SAMA-8B descriptions and native masks', gpu=True)
        result = read(directory / 'result.json')
        assert result.get('answer') and not result.get('error'), result
        from PIL import Image
        import numpy as np
        masks = sorted((directory / 'masks/track_0').glob('frame_*.png'))
        assert len(masks) == record['frame_count'] == 16
        nonempty = 0
        for mask in masks:
            with Image.open(mask) as image:
                array = np.asarray(image)
                assert set(np.unique(array)).issubset({0, 255})
                nonempty += bool(array.any())
        assert nonempty, 'The smoke target has no foreground mask.'
        chat = job | dict(kind='chat', record=result['record'], question='What color is the SUV?',
            object_id=0, target='', result=str(directory / 'chat-result.json'),
            history=[dict(role='user',content=job['question']),dict(role='assistant',content=result['answer'])])
        save_json(directory / 'chat-input.json', chat)
        run([PYTHON, '-u', str(SDP / 'SAMA/cctvgpt/model_worker.py'), str(directory / 'chat-input.json')],
            'Testing SAMA-8B contextual chat', gpu=True)
        answer = read(directory / 'chat-result.json')
        assert answer.get('answer') and not answer.get('error'), answer
    save_json(MODEL / 'runtime_tested.json', dict(passed=True, revision=revision, tested_at=time.time(),
        physical_gpu=1, quantization='nf4_language_model', smoke_frames=16, nonempty_masks=nonempty,
        scene_answer=result['answer'], chat_answer=answer['answer'], evidence=str(directory)))


def main():
    with (LOGS / '.sama_8b_pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (MODEL / 'download_verified.json').is_file():
            state = read(LOGS / 'sama_8b_download.json')
            if state.get('state') == 'failed':
                raise RuntimeError('Checkpoint download needs attention: ' + state.get('error', 'Unknown error'))
            publish('Downloading SAMA-8B')
            time.sleep(10)
        smoke_test()
        run([PYTHON, '-u', str(HERE / 'test_sama_videos.py'), '--model', str(MODEL),
            '--output', str(OUTPUT / 'video_tests_8b'), '--wait-for-lock'], 'Testing descriptions on 171 videos', gpu=True)
        descriptions = read(OUTPUT / 'video_tests_8b/summary.json')
        if descriptions.get('failed') or descriptions.get('completed') != 171:
            raise RuntimeError('Description tests have unfinished or failed videos. Resume after reviewing the worker log.')
        run([PYTHON, '-u', str(HERE / 'batch_sama_masks.py'), '--model', str(MODEL),
            '--output', str(OUTPUT / 'full_masks_8b'), '--wait-for-lock'], 'Generating full-video native masks', gpu=True)
        masks = read(OUTPUT / 'full_masks_8b/summary.json')
        if masks.get('tracks_failed') or masks.get('videos_complete') != 171:
            raise RuntimeError('Mask tests have unfinished or failed targets. Resume after reviewing the worker log.')
        comparison()
        publish('Complete')


if __name__ == '__main__':
    def stop(signum, frame):
        raise KeyboardInterrupt('Stopping SAMA-8B pipeline')
    signal.signal(signal.SIGTERM, stop)
    try:
        main()
    except BaseException as exc:
        publish('Stopped; resume required', error=str(exc))
        raise
