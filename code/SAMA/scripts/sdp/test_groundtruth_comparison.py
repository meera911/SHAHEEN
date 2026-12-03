"""Validate reference comparison metrics and immutable input snapshots."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import compare_original_groundtruth as comparison


class ComparisonTests(unittest.TestCase):
    def test_identifiers_preserve_distinct_tenth_clip(self):
        self.assertEqual(comparison.key('1. 10'),'1.10')
        self.assertNotEqual(comparison.key('1. 10'),comparison.key('1. 1'))

    def test_word_order_changes_rouge_but_not_bag_overlap(self):
        exact=comparison.overlap('A car stops.','a car stops')
        self.assertEqual(exact['rouge_l_f1'],1)
        self.assertTrue(exact['normalized_exact'])
        reversed=comparison.overlap('red car stops','stops car red')
        self.assertEqual(reversed['token_f1'],1)
        self.assertAlmostEqual(reversed['rouge_l_f1'],1/3)

    def test_category_and_event_presence_are_distinct(self):
        rows=[dict(reference='SDP-01',predicted='SDP-04'),dict(reference='SDP-05',predicted='SDP-18'),
              dict(reference='SDP-18',predicted='SDP-19'),dict(reference='SDP-19',predicted='SDP-07')]
        result=comparison.classification_metrics(rows)
        self.assertEqual(result['correct'],0)
        self.assertEqual(result['event_presence_true_positives'],1)
        self.assertEqual(result['normal_false_positives'],1)
        self.assertEqual(result['event_presence_recall'],.5)

    def test_invalid_answers_are_counted_not_treated_as_correct_normal(self):
        result=comparison.classification_metrics([dict(reference='SDP-01',predicted=None),
            dict(reference='SDP-18',predicted=None)])
        self.assertEqual(result['invalid_outputs'],2)
        self.assertEqual(result['normal_invalid'],1)
        self.assertEqual(result['normal_category_correct'],0)
        self.assertIsNone(result['event_presence_precision'])

    def test_changed_original_cannot_overwrite_saved_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);p=root/'original.json';p.write_text(json.dumps({'answer':'original'}))
            with patch.object(comparison,'SDP',root):
                run=comparison.Comparison(root/'report');run.read(p)
                p.write_text(json.dumps({'answer':'edited'}))
                with self.assertRaises(ValueError):run.read(p)
                saved=json.loads((root/'report/inputs/original.json').read_text())
                self.assertEqual(saved['answer'],'original')


if __name__=='__main__':unittest.main()
