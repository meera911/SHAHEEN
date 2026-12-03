#!/usr/bin/env python3
"""Resume and verify the pinned public 8B checkpoint on the external model disk."""
import fcntl
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from resume_work import LOGS, SDP
from setup_sama import REVISIONS


def publish(**values):
    path = LOGS / 'sama_8b_download.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(updated_at=time.time(), **values), indent=2) + '\n')
    temporary.replace(path)


def main():
    model = SDP / '.checkpoints/SAMA_8B'
    revision = REVISIONS['Sunye2311/SAMA_8B']
    metadata = json.loads((SDP / 'reports/sama_8b_metadata.json').read_text())
    assert metadata['sha'] == revision
    if not Path('/media/basit/Backup Plus').is_mount() or not model.is_dir():
        raise RuntimeError('The Backup Plus model drive must be connected.')
    weights = json.loads((model / 'weights_manifest.json').read_text())['files']
    missing = sum(item['size'] for item in weights if not (model / item['filename']).exists())
    if shutil.disk_usage(model).free < missing + 6 * 1024**3:
        raise RuntimeError('Insufficient space for checkpoint download and verification.')
    python = SDP / '.envs/sama/bin/python'
    scripts = Path(__file__).resolve().parent
    with (LOGS / '.sama_8b_download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run([str(python), str(scripts / 'setup_sama.py'), '--repo', 'Sunye2311/SAMA_8B',
            '--model', str(model), '--code-only'], check=True)
        for number, item in enumerate(weights, 1):
            command = [str(python), '-u', str(scripts / 'download_sama_weights.py'),
                '--model', str(model), '--filename', item['filename'], '--size', str(item['size']),
                '--sha256', item['sha256'], '--connections', '4', '--cleanup-parts',
                '--url', f"https://huggingface.co/Sunye2311/SAMA_8B/resolve/{revision}/{item['filename']}"]
            with subprocess.Popen(command) as worker:
                while worker.poll() is None:
                    progress_path = LOGS / 'sama_download_progress.json'
                    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
                    if progress.get('filename') != item['filename']:
                        progress = {}
                    publish(state='downloading', file_index=number, files=len(weights),
                        progress=progress, completed_bytes=sum(x['size'] for x in weights[:number-1]),
                        total_bytes=sum(x['size'] for x in weights), revision=revision)
                    try:
                        worker.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
                if worker.returncode:
                    raise RuntimeError('Checkpoint download failed: ' + item['filename'])
        ready = dict(repo='Sunye2311/SAMA_8B', revision=revision, verified_at=time.time(),
            files=weights, checkpoint=str(model.resolve()))
        (model / 'download_verified.json').write_text(json.dumps(ready, indent=2) + '\n')
        publish(state='download_verified', **ready)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        publish(state='failed', error=str(exc))
        raise
