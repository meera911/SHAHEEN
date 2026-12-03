import unittest

from shoulder_pass_geometry import check_calibration, summarize


def scene(actor,peer,overlap=None):
    rows=[]
    for i,(a,b) in enumerate(zip(actor,peer)):
        amount=overlap[i] if overlap else .55
        rows.append(dict(frame=i*6,aligned=True,vehicles=[
            dict(track=1,x=18,y=a,height=20,width=15,overlap=amount,lane=amount<.15),
            dict(track=2,x=40,y=b,height=20,width=15,overlap=0,lane=True)]))
    return rows


class ShoulderGeometryTests(unittest.TestCase):
    def test_same_direction_order_reversal(self):
        rows=scene([74,64,54],[66,64,62])
        result=summarize(rows,'up',30,6)
        self.assertEqual(result['state'],'pass_candidate')
        self.assertEqual((result['passes'][0]['actor'],result['passes'][0]['peer']),(1,2))
        self.assertEqual(result['passes'][0]['evidence'],12)

    def test_parallel_traffic_and_wrong_way(self):
        for a,b in [([70,68,66],[60,58,56]),([74,69,63],[60,66,72])]:
            self.assertEqual(summarize(scene(a,b),'up',30,6)['state'],'shoulder_occupancy')

    def test_missing_sample_does_not_bridge_a_pass(self):
        rows=scene([74,64,54],[66,64,62])
        rows[1].update(aligned=False,vehicles=[])
        self.assertEqual(summarize(rows,'up',30,6)['state'],'insufficient_evidence')

    def test_inside_lane_and_short_overlap(self):
        rows=scene([74,64,54,44],[66,64,62,60],[0,.5,.6,0])
        self.assertEqual(summarize(rows,'up',30,6)['state'],'no_pass_observed')

    def test_validation_of_both_boundaries(self):
        c=dict(side='right',direction='down',edge=[[.4,0],[.5,1]],outer=[[.6,0],[.8,1]])
        check_calibration(c)
        for outer in ([[.2,0],[.8,1]], [[.7,1],[.6,0]],[[float('nan'),0],[.8,1]]):
            with self.assertRaises(ValueError):check_calibration(dict(c,outer=outer))


if __name__=='__main__':unittest.main()
