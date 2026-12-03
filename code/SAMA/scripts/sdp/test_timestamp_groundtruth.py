"""Timestamp precision, source boundaries and derived preview provenance."""
from fractions import Fraction
import unittest
from prepare_timestamp_groundtruth import video_id,seconds,derive_interval


class TimestampGroundtruthTests(unittest.TestCase):
    def test_video_ids_preserve_tenth_clip_and_normalize_nonbreaking_spaces(self):
        self.assertEqual(video_id('1. 10\u00a0'),'1.10')
        self.assertNotEqual(video_id('1.10'),video_id('1.1'))
        self.assertEqual(video_id('07. 014'),'7.14')

    def test_seconds_are_exact_and_none_is_not_zero(self):
        self.assertEqual(seconds('2.9s'),Fraction(29,10))
        self.assertEqual(seconds('00:02.5'),Fraction(5,2))
        self.assertEqual(seconds('0.0s'),0)
        self.assertIsNone(seconds('none'))
        for value in ['-1s','NaN','00:70','3 frames']:
            with self.subTest(value=value),self.assertRaises(ValueError):seconds(value)

    def test_minor_end_overrun_is_bounded_without_changing_raw_annotation(self):
        timeline=dict(times=[Fraction(n,30) for n in range(215)],durations=[Fraction(1,30)]*215,method='test_pts')
        result=derive_interval(seconds('2.9s'),seconds('7.2s'),timeline)
        self.assertEqual(result['raw_interval_seconds'],[2.9,7.2])
        self.assertAlmostEqual(result['bounded_interval_seconds'][1],215/30)
        self.assertTrue(result['sampling_eligible']);self.assertTrue(result['end_was_bounded'])
        self.assertEqual(result['end_frame_inclusive_derived'],214)
        self.assertIn('not_a_supplied_keyframe',result['preview_method'])

    def test_actual_last_frame_duration_clears_the_nominal_fps_false_alarm(self):
        timeline=dict(times=[Fraction(n,25) for n in range(197)],
            durations=[Fraction(1,25)]*196+[Fraction(1917,25000)],method='test_pts')
        result=derive_interval(Fraction(0),Fraction(79,10),timeline)
        self.assertFalse(result['end_was_bounded'])
        self.assertEqual(result['end_frame_inclusive_derived'],196)
        self.assertAlmostEqual(result['video_duration_seconds'],7.91668)

    def test_large_overrun_or_outside_start_does_not_silently_become_training_data(self):
        timeline=dict(times=[Fraction(0),Fraction(1)],durations=[Fraction(1)]*2,method='test_pts')
        result=derive_interval(Fraction(0),Fraction(5),timeline)
        self.assertFalse(result['sampling_eligible'])
        with self.assertRaises(ValueError):derive_interval(Fraction(3),Fraction(4),timeline)
        with self.assertRaises(ValueError):derive_interval(Fraction(1),Fraction(1),timeline)


if __name__=='__main__':unittest.main()
