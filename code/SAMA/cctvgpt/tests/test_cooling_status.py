import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import jobs


class CoolingStatusTests(unittest.TestCase):
    def test_idle_helper_is_ready_but_not_full(self):
        self.check('automatic',27,True,False)

    def test_active_helper_requires_both_full_targets(self):
        self.check('full',100,True,True)
        self.check('full',50,True,False)

    def check(self,mode,target,ready,full):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);(base/'logs').mkdir();p=base/'logs/shaheen_gpu1_runtime_fans.json'
            value=dict(gpu_uuid=jobs.GPU_UUID,updated_at=time.time(),mode=mode,fans=[dict(target=target),dict(target=target)])
            p.write_text(json.dumps(value))
            with patch.object(jobs,'SDP',base):
                self.assertEqual(jobs.cooling_status(),dict(ready=ready,full=full))
                value['updated_at']-=30;p.write_text(json.dumps(value))
                self.assertFalse(jobs.cooling_status()['ready'])

    def test_missing_helper_is_not_ready(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(jobs,'SDP',Path(folder)):
            self.assertEqual(jobs.cooling_status(),dict(ready=False,full=False))


if __name__=='__main__':unittest.main()
