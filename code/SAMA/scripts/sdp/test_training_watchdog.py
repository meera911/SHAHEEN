"""A GPU guard failure must also stop a wrapper's child worker."""
import os
import json
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import run_8b_finetuning as controller


class WatchdogTests(unittest.TestCase):
    def test_completed_v6_runtime_needs_no_gpu(self):
        import prepare_8b_v6
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/multiturn_8b_v6';out.mkdir(parents=True)
            (out/'runtime_smoke.json').write_text('{"passed":true}')
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(prepare_8b_v6,'preflight'),\
                    patch.object(sys,'argv',['controller','--v6-runtime']),patch.object(controller,'fans_ready',side_effect=AssertionError('No GPU needed.')):
                controller.main()

    def test_v4_resume_runs_only_pending_runtime_check(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/multiturn_8b_v4';out.mkdir(parents=True)
            for name,value in [('train_result.json',{'passed':True}),('evaluation.json',{'technical_checks_passed':True}),('adapter_release.json',{'runtime_smoke_passed':False})]:
                (out/name).write_text(json.dumps(value))
            calls=[]
            def run(command,stage):
                calls.append(command);(out/'runtime_smoke.json').write_text(json.dumps(dict(passed=True)))
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(sys,'argv',['controller','--v4']),\
                    patch.object(controller,'fans_ready',return_value=True),patch.object(controller,'run',side_effect=run):
                controller.main()
            self.assertEqual(len(calls),1)
            self.assertTrue(calls[0][-1].endswith('smoke_8b_v4_runtime.py'))

    def test_completed_v4_experiment_needs_no_gpu_or_fan_watcher(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/multiturn_8b_v4';out.mkdir(parents=True)
            for name,value in [('train_result.json',{'passed':True}),('evaluation.json',{'technical_checks_passed':True,'normal_use_approved':False})]:
                (out/name).write_text(json.dumps(value))
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(sys,'argv',['controller','--v4']),\
                    patch.object(controller,'fans_ready',side_effect=AssertionError('No fan watcher is needed.')),\
                    patch.object(controller,'gpu_readings',side_effect=AssertionError('No GPU query is needed.')):
                controller.main()
            self.assertEqual(json.loads((root/'sama_8b_finetune_status.json').read_text())['stage'],'Complete')

    def test_completed_region_comparison_needs_no_gpu_or_fan_watcher(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/region_probe_8b_full';out.mkdir(parents=True)
            (out/'results.json').write_text(json.dumps(dict(passed=True,annotation_assisted=True)))
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(sys,'argv',['controller','--region-full']),\
                    patch.object(controller,'fans_ready',side_effect=AssertionError('No fan watcher is needed.')),\
                    patch.object(controller,'gpu_readings',side_effect=AssertionError('No GPU query is needed.')):
                controller.main()
            self.assertEqual(json.loads((root/'sama_8b_finetune_status.json').read_text())['stage'],'Complete')

    def test_completed_experiment_needs_no_gpu_or_fan_watcher(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/multiturn_8b_v3';out.mkdir(parents=True)
            for name,value in [('train_result.json',{'passed':True}),('evaluation.json',{'technical_checks_passed':True}),('runtime_smoke.json',{'passed':True})]:
                (out/name).write_text(json.dumps(value))
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(sys,'argv',['controller','--v3']),\
                    patch.object(controller,'fans_ready',side_effect=AssertionError('No fan watcher is needed.')),\
                    patch.object(controller,'gpu_readings',side_effect=AssertionError('No GPU query is needed.')):
                controller.main()
            self.assertEqual(json.loads((root/'sama_8b_finetune_status.json').read_text())['stage'],'Complete')

    def test_guard_failure_stops_the_whole_worker_process_group(self):
        with tempfile.TemporaryDirectory() as folder:
            marker=Path(folder)/'child.pid'
            child='import time;time.sleep(60)'
            wrapper='import subprocess,sys,time;from pathlib import Path;p=subprocess.Popen([sys.executable,"-c",'+repr(child)+']);Path('+repr(str(marker))+').write_text(str(p.pid));time.sleep(60)'
            def guard(power):
                deadline=time.monotonic()+3
                while not marker.exists() and time.monotonic()<deadline:time.sleep(.01)
                raise ValueError('Test temperature guard stopped the job')
            with patch.object(controller,'LOGS',Path(folder)),patch.object(controller,'gpu_readings',guard):
                with self.assertRaisesRegex(ValueError,'temperature guard'):
                    controller.run([sys.executable,'-c',wrapper],'Test')
            self.assertTrue(marker.exists())
            pid=int(marker.read_text());path=Path(f'/proc/{pid}/stat')
            deadline=time.monotonic()+2
            while path.exists() and path.read_text().split()[2]!='Z' and time.monotonic()<deadline:time.sleep(.01)
            alive=path.exists() and path.read_text().split()[2]!='Z'
            if alive:os.kill(pid,signal.SIGKILL)
            self.assertFalse(alive,'The child GPU worker survived its parent guard.')


if __name__=='__main__':unittest.main()
