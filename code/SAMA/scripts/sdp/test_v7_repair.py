"""Balanced exposure, training-only model histories and anti-collapse checks."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prepare_8b_v7 as data
import finetune_8b_v7 as train
import run_8b_finetuning as controller


def sources():
    result=[dict(id=f'event{i}',video_id=f'{i%17+1}.{i}',class_id=f'SDP-{i%17+1:02d}',has_violation=True) for i in range(27)]
    result += [dict(id=f'normal{i}',video_id=f'{18+i%3}.{i}',class_id=f'SDP-{18+i%3:02d}',has_violation=False) for i in range(5)]
    for r in result:
        r.update(source_video_sha256=r['id'],messages=[dict(role='user',content=f'<video>\nquestion{t}') if j%2==0 else
            dict(role='assistant',content='REFERENCE') for t in range(5) for j in range(2)])
    return result


class RepairTests(unittest.TestCase):
    def test_balanced_updates_cover_every_source_task_without_mutating_inputs(self):
        rows=sources();before=copy.deepcopy(rows);plan=data.schedule(rows)
        self.assertEqual(rows,before);self.assertEqual(len(plan),256)
        self.assertTrue(data.coverage(plan,rows)['complete'])
        for i in range(0,len(plan),4):
            update=plan[i:i+4]
            self.assertEqual(sum(r['has_violation'] for r,_ in update),2)
            self.assertEqual(tuple(t for _,t in update),data.TASKS)
        for task in data.TASKS:
            self.assertEqual(sum(not r['has_violation'] for r,t in plan if t==task),32)
        self.assertEqual(data.plan_digest(plan),data.plan_digest(data.schedule(list(reversed(rows)))))

    def test_normals_receive_all_three_history_modes(self):
        rows=sources();plan=data.schedule(rows)
        for row in rows:
            if row['has_violation']:continue
            for task in (2,4):
                modes={r['_history_mode'] for r,t in plan if r['id']==row['id'] and t==task}
                self.assertEqual(modes,{'independent','reference','generated'})

    def test_short_schedule_fails(self):
        with self.assertRaises(ValueError):data.schedule(sources(),32)

    def test_generated_history_uses_no_reference_answers(self):
        row=sources()[-1];row['_history_mode']='generated'
        history=[dict(role='user' if i%2==0 else 'assistant',content=f'MODEL{i}') for i in range(8)]
        value=train.history_for(row,2,{row['id']:dict(history=history)})
        self.assertEqual(value,history[:4]);self.assertNotIn('REFERENCE',str(value))
        row['_history_mode']='independent';self.assertEqual(train.history_for(row,4,{}),[])

    def test_repair_history_rejects_validation_sources_or_reference_generation(self):
        rows=sources();selected=data.repair_sources(rows);records={}
        for row in selected:
            history=[]
            for t in range(4):
                history.extend([dict(role='user',content=f'question{t}'),dict(role='assistant',content='MODEL')])
            records[row['id']]=dict(source_sha256=row['source_video_sha256'],history=history)
        value=dict(adapter_sha256='abc',reference_answers_supplied=False,generated_history=True,split='train',records=records)
        self.assertEqual(train.validate_rollouts(value,rows,'abc'),records)
        bad=copy.deepcopy(value);bad['split']='validation'
        with self.assertRaises(ValueError):train.validate_rollouts(bad,rows,'abc')
        bad=copy.deepcopy(value);bad['reference_answers_supplied']=True
        with self.assertRaises(ValueError):train.validate_rollouts(bad,rows,'abc')
        bad=copy.deepcopy(value);bad['records']['held-out-video']={}
        with self.assertRaises(ValueError):train.validate_rollouts(bad,rows,'abc')

    def test_all_normal_collapse_cannot_qualify(self):
        predictions=[]
        for i,event in enumerate([True]*13+[False]*2):
            predictions.append(dict(has_violation=event,predicted_category='SDP-18',reference_category='SDP-01' if event else 'SDP-18',
                time_prediction=dict(valid=True,interval=None),temporal_iou=0.,full_clip_iou=.5 if event else 0.,reference_interval=[1,2] if event else None))
        dialogues=[dict(time_prediction=dict(valid=True,interval=None))]*2
        metric=train.extended_metrics(predictions,dialogues,dict(category_correct=6,event_detection_correct=11))
        self.assertFalse(metric['non_regression_passed']);self.assertLess(metric['score'],-90)
        self.assertEqual(metric['event_detection_correct'],0)

    def test_controller_skips_completed_rollouts_and_runs_stages_sequentially(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/multiturn_8b_v7';out.mkdir(parents=True)
            (out/'rollouts_result.json').write_text('{"passed":true}')
            calls=[]
            def run(command,label):
                stage=command[-1];calls.append(stage)
                name='evaluation.json' if stage=='evaluate' else stage+'_result.json'
                (out/name).write_text(json.dumps(dict(passed=True,technical_checks_passed=True)))
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(data,'preflight'),\
                patch.object(sys,'argv',['controller','--v7']),patch.object(controller,'fans_ready',return_value=True),patch.object(controller,'run',side_effect=run):
                controller.main()
            self.assertEqual(calls,['pilot','train','evaluate'])

    def test_completed_controller_does_not_wait_for_fans(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/multiturn_8b_v7';out.mkdir(parents=True)
            (out/'evaluation.json').write_text('{"technical_checks_passed":true}')
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(data,'preflight'),\
                patch.object(sys,'argv',['controller','--v7']),patch.object(controller,'fans_ready',side_effect=AssertionError('GPU unnecessary')):
                controller.main()


if __name__=='__main__':unittest.main()
