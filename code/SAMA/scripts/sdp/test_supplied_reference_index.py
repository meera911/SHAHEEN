"""Reference evidence must not invent before/after frames beyond the source."""
from fractions import Fraction
import unittest
from prepare_supplied_reference import reference_record


class ReferenceIndexTests(unittest.TestCase):
    def record(self,start,end):
        timeline=dict(times=[Fraction(i,4) for i in range(4)],durations=[Fraction(1,4)]*4)
        row=dict(video_id='1.1',class_id='SDP-01',has_violation=True,catalog={},timestamp_row=2,
            bounded_interval_seconds=[start,end],start_frame_derived=int(start*4),end_frame_inclusive_derived=int(end*4)-1,
            preview_frame_derived=min(3,int((start+end)*2)),start_seconds=start,end_seconds=end,end_was_bounded=False)
        return reference_record(row,timeline)

    def test_full_clip_has_no_fabricated_before_or_after_frame(self):
        value=self.record(0.,1.)
        self.assertEqual([p['kind'] for p in value['evidence_frames']],['reference_start','reference_within','reference_end'])

    def test_context_points_lie_outside_the_half_open_event(self):
        value=self.record(.25,.75);points=value['evidence_frames']
        self.assertLess(points[0]['timestamp'],.25)
        self.assertGreaterEqual(points[-1]['timestamp'],.75)
        for point in points:
            if point['kind'] in ('reference_start','reference_within','reference_end'):
                self.assertTrue(.25<=point['timestamp']<.75)


if __name__=='__main__':unittest.main()
