import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chat_policy import model_history
from visual_sampling import evidence_samples, reviewer_window


class VisualSamplingTests(unittest.TestCase):
    def test_previous_global_recipe_and_native_path(self):
        frames, dense = evidence_samples(225,None)
        self.assertEqual(frames,[0,7,14,22,29,36,43,51,58,65,72,79,87,94,101,108,
                                 116,123,130,137,145,152,159,166,173,181,188,195,202,210,217,224])
        self.assertIsNone(dense)

    def test_reserves_key_inside_scene_and_local_context(self):
        selected=dict(first=171,last=235,key_frame=234,source='reviewer')
        frames, dense=evidence_samples(460,selected)
        self.assertEqual(len(frames),32)
        self.assertEqual(frames,sorted(set(frames)))
        self.assertEqual(len(dense),5)
        self.assertTrue({171,234,235} <= set(frames[i] for i in dense))
        self.assertEqual(sum(171<=f<=235 for f in frames),24)
        self.assertLess(frames[0],171)
        self.assertGreater(frames[-1],235)

    def test_one_frame_at_either_end_and_whole_short_clips(self):
        for n in (1,4,7,32,33,600):
            for first,last,key in ((0,0,0),(n-1,n-1,n-1),(0,n-1,n//2)):
                frames,dense=evidence_samples(n,dict(first=first,last=last,key_frame=key))
                self.assertEqual(len(frames),min(32,n))
                self.assertEqual(len(dense),min(5,n))
                self.assertEqual(frames,sorted(set(frames)))
                self.assertTrue({first,last,key} <= set(frames[i] for i in dense))

    def test_legacy_seconds_interval_and_key_only(self):
        record=dict(frame_count=100,fps=30)
        event=dict(id='d',source='reviewer',start_time=0.3,end_time=0.7,key_frame=18)
        self.assertEqual(reviewer_window(event,record),dict(first=9,last=20,key_frame=18,source='reviewer',detection_id='d'))
        event=dict(id='d',source='reviewer',key_frame=31)
        self.assertEqual(reviewer_window(event,record)['first'],31)
        self.assertIsNone(reviewer_window(dict(event,source='model'),record))
        self.assertIsNone(reviewer_window(dict(event,key_frame=None),record))

    def test_bounds_are_validated(self):
        for first,last,key in ((-1,2,0),(0,200,30),(10,9,9),(3,9,10),(True,2,2)):
            with self.assertRaises(ValueError):evidence_samples(100,dict(first=first,last=last,key_frame=key))

    def test_episode_history_excludes_foreign_and_unselected_turns(self):
        focused=dict(source='shoulder_geometry',job_id='j',region=0,event=1,first=0,last=10,key_frame=4)
        rows=[]
        for i,w in enumerate([None,dict(focused,job_id='old'),dict(focused,region=2),dict(focused,event=2),focused]):
            rows += [dict(id=2*i+1,role='user',content=f'Q{i}'),dict(id=2*i+2,role='assistant',content=f'A{i}',
                     answer_source='sama_model',generation=json.dumps(dict(visual_window=w,model_output=f'A{i}')))]
        self.assertEqual([r['message_id'] for r in model_history(rows,focused)],[9,10])
        self.assertEqual(len(model_history(rows)),10)
        self.assertEqual(model_history([rows[-1]],focused),[])
