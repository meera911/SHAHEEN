"""Inference context must contain predictions only, with fresh generated history."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evaluate_detector_guided_dialogue as probe
import run_8b_finetuning as controller


class DetectorDialogueTests(unittest.TestCase):
    def test_reference_labels_cannot_enter_model_hint(self):
        category=dict(predicted_category='SDP-18',reference_category='SECRET',video_id='18.1')
        head=dict(predicted_event=True,reference_interval=[123,456],has_violation=False,model_output='SECRET')
        hint=probe.hint_from_predictions(category,head)
        self.assertEqual(hint,dict(category_classifier_event=False,auxiliary_head_event=True,models_disagree=True))
        text=probe.model_context(hint)
        self.assertNotIn('SECRET',text);self.assertNotIn('123',text);self.assertNotIn('18.1',text)
        self.assertIn('not ground truth',text)
        changed=copy.deepcopy(head);changed['has_violation']=True;changed['reference_interval']=[8,9]
        self.assertEqual(hint,probe.hint_from_predictions(category,changed))

    def test_inference_row_discards_all_source_answers_and_labels(self):
        row=dict(id='sama_18_1',class_id='SECRET',start_seconds=123,messages=[dict(role='assistant',content='SECRET')]*10)
        hint=dict(category_classifier_event=False,auxiliary_head_event=True,models_disagree=True)
        value=probe.inference_row(row,2,hint)
        self.assertEqual(set(value),{'id','messages'})
        self.assertNotIn('SECRET',str(value));self.assertNotIn('123',str(value))
        self.assertTrue(all(m['content']=='' for m in value['messages'] if m['role']=='assistant'))
        self.assertEqual(value['messages'][0]['content'],probe.QUESTIONS[0])
        self.assertIn('Additional estimates',value['messages'][4]['content'])

    def test_unknown_prediction_is_not_treated_as_normal(self):
        hint=probe.hint_from_predictions(dict(predicted_category=None),dict(predicted_event=False))
        self.assertIsNone(hint['category_classifier_event']);self.assertFalse(hint['models_disagree'])
        with self.assertRaises(ValueError):probe.hint_from_predictions(dict(predicted_category='SDP-00'),dict(predicted_event=False))
        with self.assertRaises(ValueError):probe.hint_from_predictions(dict(predicted_category='SDP-01'),dict(predicted_event=1))

    def test_selection_depends_on_model_disagreement_not_reference(self):
        hints={'18.1':dict(models_disagree=True),'19.4':dict(models_disagree=True),'1.4':dict(models_disagree=True),
               '2.9':dict(models_disagree=False),'3.5':dict(models_disagree=False)}
        self.assertEqual(probe.selected_ids(hints),['1.4','18.1','19.4','2.9','3.5'])

    def test_completed_comparison_needs_no_gpu(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/detector_guided_dialogue_v1';out.mkdir(parents=True)
            (out/'results.json').write_text('{"technical_checks_passed":true}')
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(probe,'preflight'),\
                patch.object(sys,'argv',['controller','--detector-dialogue']),patch.object(controller,'fans_ready',side_effect=AssertionError('GPU unnecessary')):
                controller.main()


if __name__=='__main__':unittest.main()
