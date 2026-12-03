"""Leakage, coverage, bounds and guarded stage handoff for the supplied-GT pilot."""
import copy
import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import prepare_8b_v6 as data
import finetune_8b_v6 as train
import run_8b_finetuning as controller
from v5_schedule import schedule,coverage


class TemporalPilotTests(unittest.TestCase):
    def test_design_equality_survives_json_turn_keys(self):
        value={'coverage':{'natural_examples_by_turn':{0:35,1:39,4:41}}}
        self.assertEqual(train.canonical_design(value),json.loads(json.dumps(value)))
        self.assertEqual(train.canonical_design(value),train.canonical_design(train.canonical_design(value)))

    def test_training_selection_retains_normals_and_twenty_categories(self):
        rows=[dict(video_id=f'{c}.{i}',class_id=f'SDP-{c:02d}',has_violation=c<18)
              for c in range(1,21) for i in range(1,4)]
        selected=data.select_training(rows)
        self.assertEqual(len(selected),32)
        self.assertEqual(len({r['class_id'] for r in selected}),20)
        self.assertTrue(all(r in selected for r in rows if not r['has_violation']))
        self.assertEqual(selected,data.select_training(list(reversed(rows))))

    def test_all_five_tasks_are_exposed_before_selection(self):
        rows=[dict(id=str(i),class_id=f'SDP-{i%20+1:02d}') for i in range(32)]
        plan=schedule(rows,rows,64,turns=range(5),classification_slots=1,question_count=5)
        c=coverage(plan,64,rows,rows,range(5))
        self.assertTrue(c['complete']);self.assertEqual(c['natural_pairs_seen'],160)
        with self.assertRaises(ValueError): schedule(rows,rows,64,turns=range(5),classification_slots=1)

    def test_timing_prompt_has_only_clip_metadata_and_preserves_raw_values(self):
        row=dict(video_id='3.2',frame_count=10,has_violation=True,bounded_interval_seconds=[.1234,.333333],
                 raw_interval_seconds=[.1234,.4],messages=[dict(role='user',content='Q'),dict(role='assistant',content='A')]*4)
        original=copy.deepcopy(row)
        timeline=dict(times=[Fraction(i,30) for i in range(10)],durations=[Fraction(1,30)]*10)
        result=data.enrich(row,timeline)
        self.assertEqual(row,original)
        self.assertEqual(result['raw_interval_seconds'],[.1234,.4])
        self.assertEqual(json.loads(result['messages'][9]['content']),dict(start_seconds=.123,end_seconds=.333))
        question=result['messages'][8]['content']
        self.assertNotIn('.1234',question);self.assertNotIn('SDP-03',question);self.assertNotIn('3.2',question)
        self.assertEqual(result['sampled_frame_indices'],list(range(10)))

    def test_generation_blanks_all_reference_answers(self):
        row=dict(messages=[dict(role='user',content='Q'),dict(role='assistant',content='SECRET')]*5)
        cleaned=train.generation_row(row)
        self.assertNotIn('SECRET',str(cleaned));self.assertIn('SECRET',str(row))

    def test_timestamp_parser_rejects_nonfinite_partial_and_outside_clip(self):
        for text in ['{"start_seconds":NaN,"end_seconds":3}','{"start_seconds":null,"end_seconds":3}',
                     '{"start_seconds":true,"end_seconds":3}','{"start_seconds":1,"end_seconds":9}',
                     '{"start_seconds":2,"end_seconds":2}','[]']:
            self.assertFalse(train.parse_interval(text,5)['valid'],text)
        self.assertEqual(train.parse_interval('{"start_seconds":null,"end_seconds":null}',5),dict(valid=True,interval=None))
        self.assertEqual(train.parse_interval('```json\n{"start_seconds":1,"end_seconds":3}\n```',5)['interval'],[1,3])
        self.assertAlmostEqual(train.interval_iou([1,3],[2,4]),1/3)

    def test_controller_runs_sequential_pending_stages(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/multiturn_8b_v6';out.mkdir(parents=True)
            (out/'cache_result.json').write_text('{"passed":true}')
            calls=[]
            def run(command,label):
                stage=command[-1];calls.append(stage)
                name='evaluation.json' if stage=='evaluate' else stage+'_result.json'
                (out/name).write_text(json.dumps(dict(passed=True,technical_checks_passed=True)))
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(data,'preflight'),\
                 patch.object(sys,'argv',['controller','--v6']),patch.object(controller,'fans_ready',return_value=True),\
                 patch.object(controller,'run',side_effect=run):
                controller.main()
            self.assertEqual(calls,['pilot','train','evaluate'])

    def test_completed_controller_needs_no_gpu(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/multiturn_8b_v6';out.mkdir(parents=True)
            (out/'evaluation.json').write_text('{"technical_checks_passed":true}')
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(data,'preflight'),\
                 patch.object(sys,'argv',['controller','--v6']),patch.object(controller,'fans_ready',side_effect=AssertionError('GPU unnecessary')):
                controller.main()


if __name__=='__main__':unittest.main()
