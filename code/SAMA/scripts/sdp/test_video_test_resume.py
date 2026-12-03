"""Check that resumable testing accepts only complete results from the same run."""
import json
import tempfile
import unittest
from pathlib import Path

from test_sama_videos import results_for


class ResumeTests(unittest.TestCase):
    def test_other_configuration_and_empty_answers_are_not_resumed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'a.json'
            data = dict(video_id='a', test_run_signature='old', predictions=[dict(prediction='A car moves.')])
            path.write_text(json.dumps(data))
            self.assertEqual(results_for(root, [dict(video_id='a')], 'new'), ({}, {}))
            data.update(test_run_signature='new', predictions=[dict(prediction='')])
            path.write_text(json.dumps(data))
            self.assertEqual(results_for(root, [dict(video_id='a')], 'new'), ({}, {}))

    def test_successful_retry_is_not_also_counted_as_failed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'a.json').write_text(json.dumps(dict(video_id='a', test_run_signature='same',
                predictions=[dict(prediction='A car moves.')])) )
            (root / 'a.error.json').write_text(json.dumps(dict(test_run_signature='same', error='Old failure')))
            completed, failed = results_for(root, [dict(video_id='a')], 'same')
            self.assertEqual(list(completed), ['a'])
            self.assertFalse(failed)


if __name__ == '__main__':
    unittest.main()
