"""Reviewed-only preparation: source identity, split boundaries and evidence provenance."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from prepare_reviewed_multiturn import prepare


class ReviewedMultiturnTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
        self.path=Path(self.folder.name)/'video.mp4';self.path.write_bytes(b'reviewed source fixture')
        self.digest=hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.sources={self.digest:dict(video=str(self.path),video_id='fixture',split='train',frame_count=100,fps=25,
            messages=[dict(role='assistant',content='UNREVIEWED REFERENCE MUST NOT ENTER TRAINING')])}
        self.categories={'SDP-01':'Sudden swerving','SDP-02':'Unsafe tires','SDP-18':'Normal driving'}
        self.review=dict(video=str(self.path),source_video_sha256=self.digest,video_id='fixture',split='train',
            annotation_source='reviewer',kind='event',class_id='SDP-01',start_frame=5,end_frame=15,key_frame=10,
            track_id=0,explanation='A vehicle visibly changes lane.',evidence_basis='visible',source_reference='')

    def test_visual_review_creates_ordered_multiturn_and_exact_targets_without_reference_answers(self):
        examples,excluded=prepare([self.review],self.sources,self.categories)
        self.assertFalse(excluded);self.assertFalse(examples['validation'])
        row=examples['train'][0]
        self.assertEqual([message['role'] for message in row['messages']],['user','assistant']*4)
        self.assertIn('5–15 inclusive',row['messages'][5]['content'])
        self.assertIn('key frame 10 (0.400 s)',row['messages'][5]['content'])
        self.assertEqual(row['temporal_targets'][0]['track_id'],0)
        self.assertNotIn('UNREVIEWED REFERENCE',str(examples))
        self.assertTrue(row['source_hash_verified_at_preparation'])

    def test_unknown_or_external_labels_exclude_the_entire_source_from_visual_training(self):
        for basis,reason in [('unknown','visual_evidence_not_confirmed'),('source_report','external_context_required')]:
            with self.subTest(basis=basis):
                ambiguous=dict(self.review,class_id='SDP-02',evidence_basis=basis,source_reference='Fixture source')
                examples,excluded=prepare([self.review,ambiguous],self.sources,self.categories)
                self.assertFalse(examples['train'])
                self.assertIn(reason,excluded[0]['reasons'])
                self.assertEqual(excluded[0]['reviews'][1]['source_reference'],'Fixture source')

    def test_source_changes_test_split_and_invalid_frames_are_rejected(self):
        with self.assertRaises(ValueError):prepare([dict(self.review,split='test')],self.sources,self.categories)
        with self.assertRaises(ValueError):prepare([dict(self.review,key_frame=16)],self.sources,self.categories)
        self.path.write_bytes(b'changed')
        with self.assertRaises(ValueError):prepare([self.review],self.sources,self.categories)

    def test_normal_assessment_has_no_invented_event_targets(self):
        row=dict(self.review,kind='normal_clip',class_id='SDP-18',start_frame=None,end_frame=None,key_frame=None,
            track_id=None,evidence_basis='unknown')
        examples,excluded=prepare([row],self.sources,self.categories)
        self.assertEqual(examples['train'][0]['temporal_targets'],[])
        self.assertIn('No violation event interval',examples['train'][0]['messages'][5]['content'])
        self.assertFalse(excluded)


if __name__=='__main__':unittest.main()
