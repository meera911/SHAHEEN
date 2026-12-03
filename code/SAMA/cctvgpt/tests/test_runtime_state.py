import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime_state import training_state


class RuntimeStateTests(unittest.TestCase):
    def test_completed_custom_stage_does_not_need_a_live_controller(self):
        for stage in ['Complete','V6 pilot complete; review validation results','Matched detector-guided dialogue comparison complete']:
            value=training_state(dict(stage=stage,controller_pid=9999999))
            self.assertEqual(value['state'],'completed');self.assertFalse(value['interrupted'])

    def test_stale_running_stage_is_interrupted(self):
        value=training_state(dict(stage='Training',controller_pid=9999999))
        self.assertEqual(value['state'],'interrupted');self.assertTrue(value['interrupted'])

    def test_pid_is_verified_against_the_controller_command(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);p=root/'42';p.mkdir();(p/'cmdline').write_bytes(b'python\0run_8b_finetuning.py\0--v6')
            self.assertTrue(training_state(dict(stage='Training',controller_pid=42),root)['running'])
            (p/'cmdline').write_bytes(b'another-process')
            self.assertFalse(training_state(dict(stage='Training',controller_pid=42),root)['running'])

    def test_error_is_not_hidden_as_completion(self):
        self.assertEqual(training_state(dict(stage='Complete',error='Failed saving result'))['state'],'failed')


if __name__=='__main__':unittest.main()
