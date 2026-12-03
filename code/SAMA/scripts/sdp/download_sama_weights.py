#!/usr/bin/env python3
"""Resume the pinned public checkpoint with bounded HTTP range downloads."""
import argparse
import hashlib
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from resume_work import SDP

SIZE = 3561190496
SHA256 = '4e16eb9601b970e0a12666e2911b4b55dc9e4b7225401f085ac8d77359a4d9af'
URL = 'https://huggingface.co/Sunye2311/SAMA_1B/resolve/cfbce5231ac71f042dee946ca13867a8083fa6c9/model.safetensors'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', type=Path)
    parser.add_argument('--connections', type=int, choices=range(1, 9), default=8)
    parser.add_argument('--model', type=Path, default=SDP / '.checkpoints/SAMA_1B')
    parser.add_argument('--filename', default='model.safetensors')
    parser.add_argument('--size', type=int, default=SIZE)
    parser.add_argument('--sha256', default=SHA256)
    parser.add_argument('--url', default=URL)
    parser.add_argument('--cleanup-parts', action='store_true')
    args = parser.parse_args()
    if Path(args.filename).name != args.filename or not args.filename.endswith('.safetensors'):
        parser.error('Expected a safetensors filename without directories')
    if args.size < 1 or not re.fullmatch('[0-9a-f]{64}', args.sha256):
        parser.error('Invalid pinned file size or SHA-256')
    root = args.model
    root.mkdir(parents=True, exist_ok=True)
    destination = root / args.filename
    progress = SDP / 'logs/sama_download_progress.json'
    parts = root / ('.range_download' if args.filename == 'model.safetensors' else '.range_download_' + args.filename)
    parts.mkdir(exist_ok=True)
    partial = root / (args.filename + '.partial')
    manifest = parts / 'manifest.json'
    if destination.exists():
        if digest(destination) != args.sha256:
            raise RuntimeError('Existing checkpoint checksum does not match the pinned model.')
        print('Checkpoint already verified.', flush=True)
        return
    if manifest.exists():
        metadata = json.loads(manifest.read_text())
        if metadata['sha256'] != args.sha256:
            raise RuntimeError('Download state belongs to a different checkpoint.')
        prefix_size = metadata['prefix_size']
        ranges = metadata['ranges']
    else:
        prefix_size = args.prefix.stat().st_size if args.prefix else 0
        if not 0 <= prefix_size < args.size:
            raise ValueError('Invalid cached prefix size')
        if args.prefix:
            shutil.copyfile(args.prefix, partial)
        else:
            partial.touch()
        step = (args.size - prefix_size + args.connections - 1) // args.connections
        ranges = [[start, min(args.size - 1, start + step - 1)]
                  for start in range(prefix_size, args.size, step)]
        manifest.write_text(json.dumps(dict(prefix_size=prefix_size, ranges=ranges, sha256=args.sha256)))
    if not partial.exists() or partial.stat().st_size < prefix_size:
        raise RuntimeError('The cached prefix is missing or truncated.')
    started = time.monotonic()
    initial_bytes = sum(p.stat().st_size for p in parts.glob('part_*.bin'))

    def publish(state='downloading'):
        received = sum(p.stat().st_size for p in parts.glob('part_*.bin'))
        elapsed = time.monotonic() - started
        data = dict(state=state, filename=args.filename, bytes_available=prefix_size + received, total_bytes=args.size,
                    percent=round(100 * (prefix_size + received) / args.size, 2),
                    bytes_per_second=round((received - initial_bytes) / max(1, elapsed)),
                    elapsed_seconds=round(elapsed), updated_at=time.time(),
                    checkpoint_verified=state == 'complete')
        temp = progress.with_suffix('.tmp.json')
        temp.write_text(json.dumps(data, indent=2) + '\n')
        temp.replace(progress)

    def fetch(index, bounds):
        first, last = bounds
        path = parts / f'part_{index:02d}.bin'
        session = requests.Session()
        failures = 0
        try:
            while True:
                length = path.stat().st_size if path.exists() else 0
                if length == last - first + 1:
                    return
                if length > last - first + 1:
                    raise RuntimeError('A partial segment is larger than expected.')
                start = first + length
                try:
                    with session.get(args.url, params={'download': 'true', 'range_start': start},
                        headers={'Range': f'bytes={start}-{last}'}, stream=True, timeout=(20, 60)) as response:
                        response.raise_for_status()
                        match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                        if response.status_code != 206 or not match:
                            raise RuntimeError('Server did not honor the byte range.')
                        actual_first, actual_last, total = map(int, match.groups())
                        if actual_first != start or actual_last > last or total != args.size:
                            raise RuntimeError('Server returned an unexpected byte range.')
                        with path.open('ab') as stream:
                            for chunk in response.iter_content(256 * 1024):
                                if chunk:
                                    stream.write(chunk)
                            stream.flush()
                            os.fsync(stream.fileno())
                    failures = 0
                except (requests.RequestException, RuntimeError) as exc:
                    failures += 1
                    if failures > 12:
                        raise RuntimeError(f'Segment {index} failed repeatedly: {type(exc).__name__}') from None
                    print(f'Segment {index}: retry {failures} ({type(exc).__name__})', flush=True)
                    time.sleep(min(60, 5 * failures))
        finally:
            session.close()

    publish()
    with ThreadPoolExecutor(max_workers=args.connections) as pool:
        futures = [pool.submit(fetch, i, bounds) for i, bounds in enumerate(ranges)]
        while not all(future.done() for future in futures):
            publish()
            time.sleep(10)
        for future in futures:
            future.result()
    publish('verifying')
    with partial.open('r+b') as output:
        output.truncate(prefix_size)
        output.seek(prefix_size)
        for index in range(len(ranges)):
            with (parts / f'part_{index:02d}.bin').open('rb') as stream:
                shutil.copyfileobj(stream, output, 1024 * 1024)
        output.flush()
        os.fsync(output.fileno())
    if partial.stat().st_size != args.size or digest(partial) != args.sha256:
        raise RuntimeError('Checkpoint verification failed; the model will not be loaded.')
    partial.replace(destination)
    publish('complete')
    if args.cleanup_parts:
        for part in parts.glob('part_*.bin'):
            part.unlink()
        manifest.unlink()
        parts.rmdir()
    print('Checkpoint downloaded and SHA-256 verified.', flush=True)


if __name__ == '__main__':
    main()
