"""V8 generation stays model-based and cannot qualify by predicting normal always."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import finetune_8b_v8 as train
import run_8b_finetuning as controller


class TrainingTests(unittest.TestCase):
    def test_runtime_schedule_handoff_is_a_plan_not_a_pilot_design(self):
        row=dict(id='source_a');plan=[dict(source_id='source_a',task=-1),dict(source_id='source_a',task=0)]
        self.assertEqual(train.training_pairs([row],plan),[(row,-1),(row,0)])
        with self.assertRaises(ValueError):train.training_pairs([row],dict(selected_source_ids=['source_a']))
        with self.assertRaises(ValueError):train.training_pairs([row],[dict(source_id='held_out',task=0)])

    def test_unconstrained_name_matching_rejects_unknown_or_conflicting_categories(self):
        names={'SDP-01':'Sudden vehicle swerving','SDP-06':'Tailgating','SDP-18':'Standard Driving Behavior on Highways'}
        self.assertEqual(train.parsed_category('The violation type is sudden vehicle swerving.',names),'SDP-01')
        self.assertIsNone(train.parsed_category('The violation is speeding.',names))
        self.assertIsNone(train.parsed_category('Tailgating (SDP-18)',names))
        self.assertEqual(train.parsed_category('SDP-06',names),'SDP-06')

    def test_unknown_normal_answer_is_not_counted_as_a_correct_negative(self):
        self.assertIsNone(train.violation_claim('It is uncertain from the footage.',None))
        self.assertTrue(train.violation_claim('The violation is speeding.',None))
        self.assertFalse(train.violation_claim('No traffic violation is apparent.',None))
        self.assertTrue(train.violation_claim('No violation, but tailgating.', 'SDP-06'))

    def test_normal_collapse_fails_event_nonregression(self):
        predictions=[]
        for event in [True]*13+[False]*2:
            answer=dict(category='SDP-18',violation_claim=False)
            predictions.append(dict(has_violation=event,reference_category='SDP-01' if event else 'SDP-18',
                category_prediction='SDP-18',direct=answer,generic=answer,followup=answer))
        reference=dict(category_correct=6,event_detections=11,normal_category_false_positives=1,**{a+'_normal_false_claims':2 for a in ['direct','generic','followup']})
        result=train.metrics(predictions,reference)
        self.assertFalse(result['non_regression_passed']);self.assertEqual(result['event_detections'],0)
        self.assertLess(result['score'],-9)

    def test_more_normal_classifier_false_alarms_cannot_pass_gate(self):
        predictions=[]
        for i,event in enumerate([True]*13+[False]*2):
            answer=dict(category='SDP-01',violation_claim=True)
            predictions.append(dict(has_violation=event,reference_category='SDP-01' if event else 'SDP-18',
                category_prediction='SDP-01',direct=answer,generic=answer,followup=answer))
        reference=dict(category_correct=6,event_detections=11,normal_category_false_positives=1,
            **{a+'_normal_false_claims':2 for a in ['direct','generic','followup']})
        self.assertFalse(train.metrics(predictions,reference)['non_regression_passed'])

    def test_completed_v8_does_not_initialize_cuda(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/multiturn_8b_v8';out.mkdir(parents=True)
            (out/'evaluation.json').write_text('{"technical_checks_passed":true}')
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(train,'preflight'),\
                    patch.object(sys,'argv',['controller','--v8']),patch.object(controller,'fans_ready',side_effect=AssertionError('GPU not required.')):
                controller.main()

    def test_controller_resumes_only_remaining_v8_stages(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/multiturn_8b_v8';out.mkdir(parents=True)
            (out/'cache_result.json').write_text('{"passed":true}');calls=[]
            def run(command,label):
                stage=command[-1];calls.append(stage);name='evaluation.json' if stage=='evaluate' else stage+'_result.json'
                (out/name).write_text('{"passed":true,"technical_checks_passed":true}')
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(train,'preflight'),\
                    patch.object(sys,'argv',['controller','--v8']),patch.object(controller,'fans_ready',return_value=True),\
                    patch.object(controller,'run',side_effect=run):controller.main()
            self.assertEqual(calls,['train','evaluate'])


if __name__=='__main__':unittest.main()
