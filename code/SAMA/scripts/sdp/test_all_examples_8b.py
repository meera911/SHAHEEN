"""Guard against label leakage, invented dialogue, and unsafe audit resumption."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import evaluate_all_8b_v8 as audit
import run_8b_finetuning as controller


class AuditTests(unittest.TestCase):
    def test_reference_labels_and_timestamps_cannot_change_generation_request(self):
        case=dict(id='opaque',class_id='SDP-08',category_name='Phone',messages=[dict(role='assistant',content='SECRET')],
                  start_seconds=5,training_history={'messages':['SECRET']})
        altered=dict(case,class_id='SDP-18',category_name='Normal',start_seconds=0)
        for arm in audit.ARMS:
            self.assertEqual(audit.request_for(case,arm),audit.request_for(altered,arm))
            text=json.dumps(audit.request_for(case,arm))
            self.assertNotIn('SECRET',text);self.assertNotIn('Phone',text)
            self.assertNotIn('start_seconds',text);self.assertNotIn('training_history',text)

    def test_followup_uses_generated_scene_not_category_reference(self):
        case=dict(id='opaque')
        history=[dict(role='user',content=audit.SCENE),dict(role='assistant',content='Actual scene')]
        result=audit.request_for(case,'followup',history)
        self.assertEqual(result['history'],history)
        self.assertEqual(result['row']['messages'][3]['content'],'')
        self.assertEqual(audit.request_for(case,'scene')['row']['messages'][0]['content'],audit.SCENE)

    def test_stale_adapter_or_fabricated_followup_is_rejected(self):
        manifest=dict(adapter_sha256={'v6':'weights'},categories={'SDP-01':'Swerving'})
        case=dict(id='opaque',source_video_sha256='source')
        with patch.object(audit.data,'digest',return_value='manifest'):
            saved=audit.empty_prediction(case,'v6',manifest)
            self.assertEqual(audit.validate_prediction(saved,case,'v6',manifest),saved)
            stale=copy.deepcopy(saved);stale['adapter_sha256']='changed'
            with self.assertRaises(ValueError):audit.validate_prediction(stale,case,'v6',manifest)
            saved['replies']['scene']=dict(question=audit.SCENE,model_output='Generated',cached_response=False,history_messages_supplied=0)
            saved['replies']['followup']=dict(question=audit.QUESTIONS['followup'],model_output='Type',cached_response=False,
                history_messages_supplied=2,history=[dict(role='user',content=audit.SCENE),dict(role='assistant',content='Reference')])
            with self.assertRaises(ValueError):audit.validate_prediction(saved,case,'v6',manifest)

    def test_completed_audit_never_initializes_cuda(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/all_examples_8b_v8';out.mkdir(parents=True)
            (out/'results.json').write_text('{"technical_checks_passed":true}')
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(audit,'preflight'),\
                    patch.object(sys,'argv',['controller','--v8-all']),patch.object(controller,'fans_ready',side_effect=AssertionError('No GPU required')):
                controller.main()

    def test_controller_resumes_remaining_stages_without_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/all_examples_8b_v8';out.mkdir(parents=True)
            (out/'cache_result.json').write_text('{"passed":true}');calls=[]
            def run(command,label):
                stage=command[-1];calls.append(stage)
                (out/(stage+'_result.json')).write_text('{"passed":true}')
                if stage=='score':(out/'results.json').write_text('{"technical_checks_passed":true}')
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(audit,'preflight'),\
                    patch.object(sys,'argv',['controller','--v8-all']),patch.object(controller,'fans_ready',return_value=True),\
                    patch.object(controller,'run',side_effect=run):controller.main()
            self.assertEqual(calls,['generate','score'])

    def test_wilson_interval_covers_small_sample_uncertainty(self):
        low,high=audit.wilson(4,15)
        self.assertLess(low,4/15);self.assertGreater(high,4/15)
        self.assertIsNone(audit.wilson(0,0))


if __name__=='__main__':unittest.main()
