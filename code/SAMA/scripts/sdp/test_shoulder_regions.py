import unittest
from unittest.mock import patch

from shoulder_regions import measurements, merge_events, region_list, summarize_regions
from test_shoulder_pass_geometry import scene


def config(name='Original',kind='shoulder'):
    return dict(name=name,kind=kind,side='left',direction='up',
                edge=[[.3,0],[.3,1]],outer=[[0,0],[0,1]],lane_limit=[])


class RegionTests(unittest.TestCase):
    def test_legacy_and_bounded_lane_validation(self):
        original=config()
        self.assertEqual(region_list(original),[original])
        with self.assertRaises(ValueError):
            region_list(dict(regions=[original,original]))
        with self.assertRaises(ValueError):
            region_list(dict(original,lane_limit=[[.1,0],[.2,1]]))
        with self.assertRaises(ValueError):
            region_list(dict(original,kind='island',lane_limit=[[.8,0],[.8,1]]))

    def test_other_region_actor_and_off_ramp_peer_are_excluded(self):
        first=scene([74,64,54],[66,64,62])
        second=scene([74,64,54],[66,64,62])
        for r in second:
            r['vehicles'][1].update(overlap=.9,lane=False)
        for r in first:
            r['vehicles'].append(dict(track=3,x=85,y=65,lane=True,overlap=0))
        with patch('shoulder_regions.calibrated_rows',side_effect=[first,second]):
            regions=[dict(config(),lane_limit=[[.7,0],[.7,1]]),config('Island','island')]
            a,b=measurements('video',dict(size=[100,100]),regions)
        for r in a:
            self.assertFalse(r['vehicles'][1]['lane'])
            self.assertFalse(r['vehicles'][2]['lane'])
        scored=summarize_regions(regions,[a,b],30,6)
        self.assertEqual(scored['state'],'shoulder_occupancy')
        self.assertEqual(scored['passes'],[])
        self.assertTrue(scored['islands'])

    def test_island_alone_cannot_clear_or_flag_a_shoulder(self):
        scored=summarize_regions([config('Exit hatch','island')],[scene([74,64,54],[66,64,62])],30,6)
        self.assertEqual(scored['state'],'insufficient_evidence')
        self.assertFalse(scored['passes'] or scored['incursions'])
        self.assertTrue(scored['islands'])

    def test_overlapping_sightings_of_one_pass(self):
        event=dict(actor=1,peer=2,first=0,last=24,evidence=24,region=0)
        group=merge_events([event,dict(event,first=6,last=30,region=1),dict(event,first=48,last=60,evidence=60)])
        self.assertEqual(len(group),2)
        self.assertEqual(group[0]['regions'],[0,1])
        self.assertEqual(group[0]['evidence'],24)

    def test_one_unmeasurable_shoulder_prevents_a_clip_wide_clear(self):
        rows=scene([74,64,54],[66,64,62],[0,0,0])
        empty=[dict(frame=r['frame'],aligned=False,vehicles=[]) for r in rows]
        scored=summarize_regions([config(),config('Exit')],[rows,empty],30,6)
        self.assertEqual(scored['state'],'insufficient_evidence')


if __name__=='__main__':unittest.main()
