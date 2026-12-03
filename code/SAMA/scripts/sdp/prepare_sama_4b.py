#!/usr/bin/env python3
"""Prepare the pinned 4B checkpoint for a subsequent quantized pilot."""
import fcntl
import json
import os
import subprocess
import sys
import time

from resume_work import LOGS, SDP, status
from setup_sama import REVISIONS


def main():
    from huggingface_hub import snapshot_download
    repo = 'Sunye2311/SAMA_4B'
    revision = REVISIONS[repo]
    model = SDP / '.checkpoints/SAMA_4B'
    python = str(SDP / '.envs/sama/bin/python')
    scripts = SDP / 'SAMA/scripts/sdp'
    metadata = json.loads((SDP / 'reports/sama_4b_metadata.json').read_text())
    if metadata['sha'] != revision:
        raise RuntimeError('The model metadata is not the pinned revision')
    files = [x for x in metadata['siblings'] if x['rfilename'].endswith('.safetensors')]
    base = dict(masks_complete=True, masks=78245, videos=171, model=repo,
                physical_gpu=1, power_limit_w=200, sama_inference_enabled=False)
    with (LOGS / '.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status(state='preparing_sama_4b_code', downloads_enabled=True, **base)
        snapshot_download(repo, revision=revision, local_dir=model,
                          ignore_patterns=['*.safetensors'], max_workers=2)
        subprocess.run([python, str(scripts / 'setup_sama.py'), '--repo', repo,
                        '--model', str(model), '--code-only'], check=True)
        manifest = dict(repo=repo, revision=revision, files=[dict(filename=x['rfilename'],
            size=x['size'], sha256=x['lfs']['sha256']) for x in files])
        (model / 'weights_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        for index, item in enumerate(files, 1):
            filename = item['rfilename']
            command = [python, '-u', str(scripts / 'download_sama_weights.py'), '--model', str(model),
                '--filename', filename, '--size', str(item['size']), '--sha256', item['lfs']['sha256'],
                '--url', f'https://huggingface.co/{repo}/resolve/{revision}/{filename}', '--cleanup-parts']
            worker = subprocess.Popen(command)
            while worker.poll() is None:
                progress_file = LOGS / 'sama_download_progress.json'
                progress = json.loads(progress_file.read_text()) if progress_file.exists() else {}
                if progress.get('filename') != filename:
                    progress = {}
                status(state='downloading_sama_4b', file_index=index, files=len(files),
                       filename=filename, download=progress, downloads_enabled=True, **base)
                try:
                    worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            if worker.returncode:
                raise RuntimeError(f'Checkpoint download failed for {filename}')
        status(state='sama_4b_ready', checkpoint=str(model), downloads_enabled=False,
               next_step='Load the language model in 4-bit and compare against the existing pilot.', **base)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        status(state='needs_attention', model='Sunye2311/SAMA_4B', error=str(exc), masks_complete=True)
        raise
