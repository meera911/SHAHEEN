"""V5 coverage and reviewed-target provenance; CPU only."""
import copy
import hashlib
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from v5_schedule import schedule, coverage, required_steps
from prepare_8b_v5 import prepare, QUESTIONS, SCHEMA, review_fingerprint
from finetune_8b_v5 import preflight, generation_row, require_controller


class V5ScheduleTests(unittest.TestCase):
    def pools(self):
        natural=[dict(id=str(i),class_id=f'SDP-{18 if i<5 else 4:02d}') for i in range(11)]
        classification=natural+[dict(id=str(i),class_id='SDP-01') for i in range(11,89)]
        return classification,natural

    def test_real_v4_pool_sizes_cover_all_22_pairs_and_89_classes_before_selection(self):
        classes,natural=self.pools();plan=schedule(classes,natural,96)
        result=coverage(plan,32,classes,natural)
        self.assertTrue(result['complete'],result)
        self.assertEqual(result['natural_pairs_seen'],22)
        self.assertEqual(result['category_sources_seen'],89)
        self.assertEqual(plan,schedule(classes,natural,96))

    def test_all_four_questions_covered_before_repetition_and_pool_not_mutated(self):
        classes,natural=self.pools();before=copy.deepcopy((classes,natural))
        plan=schedule(classes,natural,96,turns=range(4),classification_slots=1)
        self.assertTrue(coverage(plan,required_steps(classes,natural,range(4),1),classes,natural,range(4))['complete'])
        first=[(r['id'],t) for r,t in plan if t>=0][:44]
        self.assertEqual(len(set(first)),44)
        self.assertEqual((classes,natural),before)

    def test_insufficient_budget_duplicate_sources_and_invalid_tasks_fail(self):
        classes,natural=self.pools()
        for kwargs in [dict(steps=1),dict(steps=96,turns=(0,0)),dict(steps=96,turns=(True,1))]:
            with self.assertRaises(ValueError):schedule(classes,natural,**kwargs)
        with self.assertRaises(ValueError):schedule(classes,natural+natural[:1],96)

    def test_empty_dataset_fails_before_gpu_or_fan_wait(self):
        import json
        import run_8b_finetuning as controller
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'data_summary.json').write_text(json.dumps(dict(dataset_prepared=False,readiness_reasons=['No reviewed answers.'])))
            with self.assertRaisesRegex(ValueError,'No reviewed answers'):preflight(root)
        with patch('sys.argv',['run_8b_finetuning.py','--v5']),patch('finetune_8b_v5.preflight',side_effect=ValueError('missing review')),patch.object(controller,'ROOT',controller.ROOT),patch.object(controller,'fans_ready') as fans,patch.object(controller.subprocess,'Popen') as process:
            with self.assertRaisesRegex(ValueError,'missing review'):controller.main()
            fans.assert_not_called();process.assert_not_called()

    def test_direct_gpu_stage_needs_the_live_parent_controller(self):
        with patch('os.getppid',return_value=123),patch.dict('os.environ',{},clear=True):
            with self.assertRaises(ValueError):require_controller()
        with patch('os.getppid',return_value=123),patch.dict('os.environ',{'SAMA_8B_GUARDED_CONTROLLER_PID':'123'}):
            require_controller()


class V5PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'source.mp4';self.path.write_bytes(b'QA source')
        self.digest=hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.sources={self.digest:dict(video=str(self.path),video_id='fixture',split='train',fps=25,frame_count=100,
            messages=[dict(role='assistant',content='UNVERIFIED_REFERENCE_MUST_NOT_APPEAR')])}
        self.categories={'SDP-01':'Swerving','SDP-18':'Normal highway'}
        review=dict(annotation_source='reviewer',kind='event',class_id='SDP-01',video=str(self.path),
            source_video_sha256=self.digest,split='train',analysis_id='QA',start_frame=5,end_frame=15,key_frame=10,
            track_id=0,explanation='QA visible lateral movement.',evidence_basis='visible',source_reference='')
        self.row=dict(video=str(self.path),video_id='fixture',split='train',analysis_id='QA',
            source_video_sha256=self.digest,annotation_source='saved_reviewer_dialogue',dialogue_schema=SCHEMA,
            reviewed_by_user_id=1,reviewed_at='2026-12-01T00:00:00Z',visual_only_training_eligible=True,
            finding='potential',reviewed_class_id='SDP-01',class_ids=['SDP-01'],reviews=[review],
            messages=[m for key,q in QUESTIONS for m in [dict(role='user',content=q),dict(role='assistant',content='QA reviewed '+key)]])
        event=dict(review,object_id=review['track_id'])
        self.row['review_sha256']=review_fingerprint(self.row,[event])

    def test_only_saved_answers_become_targets_with_no_unverified_reference(self):
        data,excluded=prepare([self.row],self.sources,self.categories)
        self.assertFalse(excluded);self.assertEqual(len(data['train']),1)
        row=data['train'][0]
        self.assertEqual(row['messages'][5]['content'],'QA reviewed assessment')
        self.assertEqual(row['temporal_targets'][0]['key_frame'],10)
        self.assertNotIn('UNVERIFIED_REFERENCE',str(data))
        self.assertFalse(row['temporal_localization_training_ready'])

    def test_empty_answer_stale_review_test_source_and_provisional_origin_rejected(self):
        changes=[dict(annotation_source='assistant_sampled_frame_inspection'),dict(split='test'),dict(review_sha256='stale')]
        for change in changes:
            with self.subTest(change=change),self.assertRaises(ValueError):prepare([dict(self.row,**change)],self.sources,self.categories)
        row=copy.deepcopy(self.row);row['messages'][5]['content']=''
        with self.assertRaises(ValueError):prepare([row],self.sources,self.categories)
        with self.assertRaises(ValueError):prepare([self.row,self.row],self.sources,self.categories)

    def test_unknown_or_reported_event_support_excludes_source(self):
        for basis in ('unknown','source_report'):
            row=copy.deepcopy(self.row);row['reviews'][0]['evidence_basis']=basis
            data,excluded=prepare([row],self.sources,self.categories)
            self.assertFalse(data['train']);self.assertEqual(len(excluded),1)

    def test_changed_source_bytes_rejected(self):
        self.path.write_bytes(b'changed')
        with self.assertRaises(ValueError):prepare([self.row],self.sources,self.categories)

    def test_normal_answers_are_preserved_without_invented_event_intervals(self):
        row=copy.deepcopy(self.row)
        row.update(finding='none',reviewed_class_id='SDP-18',class_ids=['SDP-18'])
        row['reviews'][0].update(kind='normal_clip',class_id='SDP-18',start_frame=None,end_frame=None,key_frame=None,track_id=None)
        row['review_sha256']=review_fingerprint(row,[])
        data,excluded=prepare([row],self.sources,self.categories)
        self.assertFalse(excluded)
        self.assertEqual(data['train'][0]['temporal_targets'],[])
        self.assertEqual(data['train'][0]['messages'][5]['content'],'QA reviewed assessment')

    def test_attached_review_from_other_analysis_and_category_tampering_rejected(self):
        for change in ('analysis','category'):
            row=copy.deepcopy(self.row)
            if change=='analysis':row['reviews'][0]['analysis_id']='OTHER'
            else:row['class_ids']=['SDP-18']
            with self.assertRaises(ValueError):prepare([row],self.sources,self.categories)

    def test_generation_removes_all_reference_answers_without_changing_training_data(self):
        original=copy.deepcopy(self.row)
        stripped=generation_row(self.row)
        self.assertTrue(all(m['content']=='' for m in stripped['messages'] if m['role']=='assistant'))
        self.assertEqual(stripped['messages'][0],self.row['messages'][0])
        self.assertEqual(self.row,original)


if __name__=='__main__':unittest.main()
