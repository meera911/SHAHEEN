"""A checkpoint must retain event recognition and timing while fixing false alarms."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evaluate_8b_v7_checkpoints as audit
import run_8b_finetuning as controller


def predictions():
    result=[]
    for i in range(15):
        event=i<13
        reference='SDP-01' if event else 'SDP-18' if i==13 else 'SDP-19'
        predicted=('SDP-01' if i<4 else 'SDP-02' if i<11 else 'SDP-18') if event else reference
        result.append(dict(has_violation=event,reference_category=reference,predicted_category=predicted,
            time_prediction=dict(valid=True,interval=[0,1] if event else None),reference_interval=[0,1] if event else None,
            temporal_iou=.4 if event else 0.,full_clip_iou=.5 if event else 0.))
    return result


BASELINE=dict(category_correct=6,event_detection_correct=11,event_mean_temporal_iou=.3169,
              normal_category_false_positives=1,normal_timestamp_false_events=2)


class CheckpointAuditTests(unittest.TestCase):
    def test_candidate_preserving_all_metrics_can_qualify(self):
        result=audit.assessment(predictions(),BASELINE)
        self.assertTrue(result['qualifies_for_further_review'])
        self.assertEqual(result['category_correct'],6);self.assertEqual(result['event_detection_correct'],11)

    def test_null_timestamps_for_events_cannot_win_by_fixing_normals(self):
        rows=predictions()
        for row in rows:
            row['time_prediction']=dict(valid=True,interval=None);row['temporal_iou']=0.
        result=audit.assessment(rows,BASELINE)
        self.assertFalse(result['qualifies_for_further_review'])
        self.assertFalse(result['non_regression_checks']['event_timing'])

    def test_all_normal_collapse_fails_detection_and_accuracy(self):
        rows=predictions()
        for row in rows:row['predicted_category']='SDP-18'
        result=audit.assessment(rows,BASELINE)
        self.assertFalse(result['qualifies_for_further_review']);self.assertEqual(result['event_detection_correct'],0)

    def test_unchanged_false_alarm_count_does_not_qualify(self):
        baseline=copy.deepcopy(BASELINE);baseline.update(normal_category_false_positives=0,normal_timestamp_false_events=0)
        result=audit.assessment(predictions(),baseline)
        self.assertTrue(result['non_regression_passed']);self.assertFalse(result['qualifies_for_further_review'])

    def test_modified_inputs_fail_cpu_preflight(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'weights';source.write_text('original')
            manifest=dict(schema='sama-v7-earlier-checkpoint-audit-v1',optimizer_steps=list(audit.CHECKPOINTS),
                input_sha256={str(source):audit.digest(source)})
            (root/'manifest.json').write_text(json.dumps(manifest));source.write_text('changed')
            with patch.object(audit.v7,'preflight',return_value=({}, {}, [], {})):
                with self.assertRaisesRegex(ValueError,'input changed'):audit.preflight(root)

    def test_completed_audit_does_not_need_fans_or_gpu(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/multiturn_8b_v7/checkpoint_audit';out.mkdir(parents=True)
            (out/'results.json').write_text('{"technical_checks_passed":true}')
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(audit,'preflight'),\
                patch.object(sys,'argv',['controller','--v7-checkpoints']),patch.object(controller,'fans_ready',side_effect=AssertionError('GPU unnecessary')):
                controller.main()


if __name__=='__main__':unittest.main()
