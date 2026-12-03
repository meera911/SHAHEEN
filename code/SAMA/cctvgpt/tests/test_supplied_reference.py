"""Reference lookup is content-bound, stale-safe and independent of model findings."""
import hashlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from supplied_reference import reference_for_source,checksum,SCHEMA


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.workspace=tempfile.TemporaryDirectory();self.addCleanup(self.workspace.cleanup)
        self.root=Path(self.workspace.name);self.source=self.root/'1. 1.mp4';self.source.write_bytes(b'original video bytes')
        self.annotation=self.root/'source.xlsx';self.annotation.write_bytes(b'annotation version one')
        self.index=self.root/'index.json'
        records={hashlib.sha256(self.source.read_bytes()).hexdigest():dict(video_id='1.1',class_id='SDP-01',
            frame_count=2,frame_timestamps=[0.,.05],catalog=dict(name_en='Supplied category'))}
        value=dict(schema=SCHEMA,input_sha256={str(self.annotation):hashlib.sha256(self.annotation.read_bytes()).hexdigest()},
                   records=records,records_sha256=checksum(records))
        self.index.write_text(json.dumps(value))

    def test_renamed_copy_matches_but_same_filename_different_bytes_does_not(self):
        renamed=self.root/'renamed.mp4';renamed.write_bytes(self.source.read_bytes())
        value=reference_for_source(renamed,self.index)
        self.assertTrue(value['available']);self.assertEqual(value['video_id'],'1.1')
        self.assertFalse(value['model_prediction']);self.assertFalse(value['reviewer_assessment'])
        self.source.write_bytes(b'a completely different video')
        self.assertEqual(reference_for_source(self.source,self.index)['status'],'not_matched')

    def test_changed_annotations_invalidate_cached_reference(self):
        self.assertTrue(reference_for_source(self.source,self.index)['available'])
        self.annotation.write_bytes(b'annotation version two')
        value=reference_for_source(self.source,self.index)
        self.assertFalse(value['available']);self.assertEqual(value['status'],'stale')

    def test_changed_bytes_are_detected_even_with_identical_metadata_signatures(self):
        with patch('supplied_reference.signature',return_value=(1,2,3,4,5)):
            self.assertTrue(reference_for_source(self.source,self.index)['available'])
            self.annotation.write_bytes(b'annotation version two')
            self.assertEqual(reference_for_source(self.source,self.index)['status'],'stale')

    def test_changed_index_records_fail_closed(self):
        data=json.loads(self.index.read_text());next(iter(data['records'].values()))['class_id']='SDP-20'
        self.index.write_text(json.dumps(data))
        self.assertEqual(reference_for_source(self.source,self.index)['status'],'stale')

    def test_caller_cannot_modify_cached_reference(self):
        value=reference_for_source(self.source,self.index);value['catalog']['name_en']='changed';value['frame_timestamps'][0]=999
        fresh=reference_for_source(self.source,self.index)
        self.assertEqual(fresh['catalog']['name_en'],'Supplied category');self.assertEqual(fresh['frame_timestamps'][0],0.)

    def test_missing_source_or_index_is_not_presented_as_a_match(self):
        self.assertFalse(reference_for_source(self.root/'missing.mp4',self.index)['available'])
        self.assertFalse(reference_for_source(self.source,self.root/'missing.json')['available'])


if __name__=='__main__':unittest.main()
