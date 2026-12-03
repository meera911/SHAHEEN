"""The V8 pilot uses new targets, fixed training sources and the guarded GPU path."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pilot_8b_v8 as pilot
import prepare_8b_v8 as data
import run_8b_finetuning as controller
from test_v8_preparation import source


class PilotTests(unittest.TestCase):
    def test_cached_old_prompt_and_labels_cannot_enter_new_examples(self):
        row=data.make_row(source(1),'train');visual=object()
        cached=dict(visual=visual,recipe=pilot.RECIPE,question=data.QUESTIONS[2],source_sha256=row['source_video_sha256'],
            labels='SECRET_OLD_ANSWER',input_ids='SECRET_OLD_PROMPT',prefix_length=123)
        self.assertIs(pilot.visual_only(cached,row,2),visual)
        for key in ['recipe','question','source_sha256']:
            changed=dict(cached);changed[key]='wrong'
            with self.assertRaises(ValueError):pilot.visual_only(changed,row,2)
        with self.assertRaises(ValueError):pilot.visual_only(cached,row,2,'new-v8-signature')

    def test_memory_sources_include_long_history_long_target_normal_and_event(self):
        records=[data.make_row(source(1,i),'train') for i in range(5)]+[data.make_row(source(18),'train')]
        records[1]['training_history']=dict(messages=[dict(role='assistant',content='x'*500)])
        records[2]['messages'][1]['content']='long target '*100
        before=copy.deepcopy(records);selected=pilot.pilot_sources(records)
        self.assertEqual(records,before);self.assertEqual(len({r['id'] for r in selected}),4)
        self.assertIn(records[1],selected);self.assertIn(records[2],selected)
        self.assertTrue(any(not r['has_violation'] for r in selected));self.assertTrue(any(r['has_violation'] for r in selected))
        self.assertEqual(selected,pilot.pilot_sources(list(reversed(records))))

    def test_completed_pilot_does_not_wait_for_fans(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/multiturn_8b_v8';out.mkdir(parents=True)
            (out/'pilot_result.json').write_text('{"passed":true}')
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(pilot,'preflight'),\
                    patch.object(sys,'argv',['controller','--v8-pilot']),patch.object(controller,'fans_ready',side_effect=AssertionError('No GPU required.')):
                controller.main()

    def test_controller_finishes_only_the_cache_and_four_step_pilot(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/multiturn_8b_v8';out.mkdir(parents=True);calls=[]
            def run(command,stage):
                calls.append(command[-1]);name='pilot_cache_result.json' if command[-1]=='cache' else 'pilot_result.json'
                (out/name).write_text('{"passed":true}')
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(pilot,'preflight'),\
                    patch.object(sys,'argv',['controller','--v8-pilot']),patch.object(controller,'fans_ready',return_value=True),\
                    patch.object(controller,'run',side_effect=run):
                controller.main()
            self.assertEqual(calls,['cache','pilot'])


if __name__=='__main__':unittest.main()
