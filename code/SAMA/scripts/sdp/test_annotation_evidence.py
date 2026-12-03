"""Flags request evidence review; they never rewrite an annotation."""
import copy
import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import audit_annotation_evidence as audit
from audit_annotation_evidence import evidence_flags


class AnnotationEvidenceTests(unittest.TestCase):
    def test_cause_category_is_flagged_without_declaring_it_wrong(self):
        row=dict(class_id='SDP-08',messages=[dict(role='assistant',content='A car follows another car and collides.')])
        original=copy.deepcopy(row);flags,plates=evidence_flags(row)
        self.assertIn('cause_or_condition_evidence_needs_review',flags)
        self.assertEqual(plates,[]);self.assertEqual(row,original)

    def test_only_supplied_assistant_plate_identifiers_are_flagged(self):
        row=dict(class_id='SDP-01',messages=[dict(role='user',content='Is plate number 999 visible?'),
            dict(role='assistant',content='A car with plate number(123). Plate number 123 is the same vehicle.')])
        flags,plates=evidence_flags(row)
        self.assertEqual(plates,['123']);self.assertIn('confirm_identifier_is_annotation_label_or_visible_plate',flags)

    def test_normal_reference_is_not_flagged_for_a_phone_question(self):
        row=dict(class_id='SDP-18',messages=[dict(role='user',content='Was the driver using a mobile phone?'),dict(role='assistant',content='No violation is described.')])
        self.assertEqual(evidence_flags(row),([],[]))

    def test_rerun_keeps_review_notes_and_preserves_source_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);splits=root/'splits';splits.mkdir()
            row=dict(video_id='8.1',split='train',class_id='SDP-08',source_video_sha256='qa-source',
                messages=[dict(role='user' if i%2==0 else 'assistant',content='QA text') for i in range(8)])
            original=json.dumps(row)+'\n';(splits/'train.jsonl').write_text(original);(splits/'validation.jsonl').write_text('')
            with patch.object(audit,'OUT',root/'audit'),patch.object(audit,'SPLITS',splits),patch.object(audit,'category_menu',return_value='SDP-08: Phone use'),contextlib.redirect_stdout(io.StringIO()):
                audit.main();queue=audit.OUT/'review_queue.csv'
                with queue.open(newline='') as stream:entries=list(csv.DictReader(stream))
                entries[0]['review_notes']='Need source context.'
                with queue.open('w',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(entries[0]));writer.writeheader();writer.writerows(entries)
                audit.main()
                with queue.open(newline='') as stream:updated=list(csv.DictReader(stream))
                self.assertEqual(updated[0]['review_notes'],'Need source context.')
                self.assertEqual((splits/'train.jsonl').read_text(),original)


if __name__=='__main__':unittest.main()
