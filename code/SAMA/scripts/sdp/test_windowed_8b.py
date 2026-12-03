"""Window inference cannot receive event boundaries or ground-truth categories."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import evaluate_windowed_8b as probe
import run_8b_finetuning as controller


class WindowTests(unittest.TestCase):
    def test_three_windows_cover_clip_and_use_only_source_timeline(self):
        times=[i/10 for i in range(100)];views=probe.window_plan(times,10.)
        self.assertEqual([v['input_interval_seconds'] for v in views],[[0.,10.],[0.,5.],[2.5,7.5],[5.,10.]])
        for view in views:
            self.assertLessEqual(len(view['indices']),32)
            self.assertEqual(view['indices'],sorted(set(view['indices'])))
            a,b=view['input_interval_seconds']
            self.assertTrue(all(a<=times[i]<b for i in view['indices']))
        self.assertEqual(views[0]['indices'][0],0);self.assertEqual(views[0]['indices'][-1],99)

    def test_variable_frame_rate_boundaries_and_very_short_clip(self):
        times=[0.,.03,.19,.2,.45,.7,.9]
        views=probe.window_plan(times,1.)
        self.assertEqual(views[2]['indices'],[4,5])
        self.assertEqual(probe.window_plan([0.],.1)[-1]['indices'],[0])
        with self.assertRaises(ValueError):probe.window_plan([0.,float('nan')],1.)
        with self.assertRaises(ValueError):probe.window_plan([.5,.1],1.)

    def test_majority_and_tie_are_independent_of_whole_video_prediction(self):
        values=dict(whole='SDP-01',window_0='SDP-18',window_1='SDP-18',window_2='SDP-03')
        vote=probe.vote_windows(values);self.assertEqual(vote['category'],'SDP-18');self.assertEqual(vote['selected_view'],'window_1')
        values['whole']='SDP-08';self.assertEqual(probe.vote_windows(values),vote)
        values.update(window_0='SDP-01',window_1='SDP-02',window_2='SDP-03')
        self.assertEqual(probe.vote_windows(values)['category'],'SDP-02');self.assertTrue(probe.vote_windows(values)['tied'])
        values['window_0']='SECRET'
        with self.assertRaises(ValueError):probe.vote_windows(values)

    def test_inference_questions_contain_no_labels_or_reference_answers(self):
        row=probe.inference_row('opaque_case')
        self.assertEqual(set(row),{'id','class_id','messages'})
        self.assertEqual(row['class_id'],'SDP-01')  # Discarded fixed-format target, not a source label.
        self.assertTrue(all(m['content']=='' for m in row['messages'] if m['role']=='assistant'))
        self.assertEqual([m['content'] for m in row['messages'] if m['role']=='user'],list(probe.QUESTIONS))

    def test_finished_comparison_needs_no_gpu_or_fan_watcher(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'SDP-sama/windowed_8b_v1';out.mkdir(parents=True)
            (out/'results.json').write_text('{"technical_checks_passed":true}')
            with patch.object(controller,'SDP',root),patch.object(controller,'LOGS',root),patch.object(probe,'preflight'),\
                    patch.object(sys,'argv',['controller','--window-comparison']),\
                    patch.object(controller,'fans_ready',side_effect=AssertionError('GPU not needed.')):
                controller.main()

    def test_scoring_excludes_training_demonstration_and_keeps_normal_false_alarms(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);cases=[dict(case_id='a',qualitative=False,source_sha256='source_a'),
                dict(case_id='b',qualitative=False,source_sha256='source_b')]
            manifest=dict(cases=cases,expected_category_generations=16,expected_dialogue_replies=0,scope='test')
            (root/'references.json').write_text(json.dumps(dict(
                a=dict(video_id='normal',scope='validation',category='SDP-18',has_violation=False,interval=None),
                b=dict(video_id='training',scope='training_case_study',category='SDP-01',has_violation=True,interval=[0,1]))))
            for case in cases:
                for variant in probe.VARIANTS:
                    value=dict(manifest_sha256='signature',case_id=case['case_id'],source_sha256=case['source_sha256'],variant=variant,
                        views={view:dict(model_output='SDP-18' if view=='whole' else 'SDP-01') for view in probe.VIEWS})
                    (root/(case['case_id']+'.'+variant+'.json')).write_text(json.dumps(value))
            with patch.object(probe,'OUT',root),patch.object(probe,'preflight',return_value=manifest),\
                    patch.object(probe,'digest',return_value='signature'):
                probe.score()
            result=json.loads((root/'results.json').read_text())
            for value in result['metrics'].values():
                self.assertEqual(value['whole']['videos'],1)
                self.assertEqual(value['whole']['category_correct'],1)
                self.assertEqual(value['windowed']['normal_false_positives'],1)
                self.assertEqual(value['whole']['event_videos'],0)


if __name__=='__main__':unittest.main()
