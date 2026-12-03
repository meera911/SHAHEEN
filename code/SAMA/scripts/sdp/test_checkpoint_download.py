"""Check range resumption and rejection of an invalid cached prefix."""
import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import download_sama_weights as download


class DownloadTests(unittest.TestCase):
    def run_download(self, root, content, prefix, resume=False):
        model = root / '.checkpoints/SAMA_1B'
        model.mkdir(parents=True)
        (root / 'logs').mkdir()
        source = root / 'prefix.bin'
        source.write_bytes(prefix)
        starts = []
        if resume:
            parts = model / '.range_download'
            parts.mkdir()
            step = (len(content) - len(prefix) + 1) // 2
            ranges = [[start, min(len(content) - 1, start + step - 1)]
                      for start in range(len(prefix), len(content), step)]
            (parts / 'manifest.json').write_text(json.dumps(dict(prefix_size=len(prefix), ranges=ranges,
                sha256=hashlib.sha256(content).hexdigest())))
            (model / 'model.safetensors.partial').write_bytes(prefix)
            (parts / 'part_00.bin').write_bytes(content[len(prefix):len(prefix) + 12345])

        class Response:
            status_code = 206
            def __init__(self, first, last):
                self.data = content[first:last + 1]
                self.headers = {'Content-Range': f'bytes {first}-{last}/{len(content)}'}
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def raise_for_status(self): pass
            def iter_content(self, *args): yield self.data

        class Session:
            def get(self, url, *, headers, **kwargs):
                first, last = map(int, headers['Range'].removeprefix('bytes=').split('-'))
                starts.append(first)
                return Response(first, last)
            def close(self): pass

        sleep = time.sleep
        with patch.object(download, 'SDP', root), patch.object(download, 'SIZE', len(content)), \
             patch.object(download, 'SHA256', hashlib.sha256(content).hexdigest()), \
             patch.object(download.requests, 'Session', Session), \
             patch.object(download.time, 'sleep', lambda seconds: sleep(min(seconds, 0.01))), \
             patch('sys.argv', ['download', '--prefix', str(source), '--connections', '2']):
            download.main()
        return model / 'model.safetensors', starts

    def test_resumes_existing_segment_and_checks_final_hash(self):
        content = bytes(range(256)) * 1024
        with tempfile.TemporaryDirectory() as temporary:
            path, starts = self.run_download(Path(temporary), content, content[:65536], resume=True)
            self.assertEqual(path.read_bytes(), content)
            self.assertIn(65536 + 12345, starts)
            self.assertNotIn(65536, starts)

    def test_corrupt_prefix_never_becomes_a_model(self):
        content = bytes(range(256)) * 1024
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(RuntimeError, 'verification failed'):
                self.run_download(root, content, b'!' * 65536)
            self.assertFalse((root / '.checkpoints/SAMA_1B/model.safetensors').exists())


if __name__ == '__main__':
    unittest.main()
