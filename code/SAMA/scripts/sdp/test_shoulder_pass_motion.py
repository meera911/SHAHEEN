import unittest

from shoulder_pass_motion import additional_passes


def rows(gaps, heights=None):
    measurements = []
    for i,gap in enumerate(gaps):
        h=heights[i] if heights else 20
        peer_y=180-i*4
        actor_y=peer_y-gap
        actor=dict(track=1,x=35,y=actor_y,width=18,height=h,overlap=.6,lane=False)
        peer=dict(track=2,x=55,y=peer_y,width=20,height=h,overlap=0,lane=True)
        measurements.append(dict(frame=6*i,aligned=True,vehicles=[actor,peer]))
    return measurements


class MotionTests(unittest.TestCase):
    def test_two_clearance_frames_after_alongside(self):
        seq=rows([2,5,10,15,22,28])
        e,=additional_passes(seq,'up',30,6)
        self.assertEqual((e['actor'],e['peer'],e['first'],e['last'],e['motion_basis']),
                         (1,2,0,30,'alongside_to_clear'))
        self.assertFalse(additional_passes(seq,'up',30,6,[dict(e,first=6)]))
        self.assertFalse(additional_passes(seq,'down',30,6))

    def test_parallel_already_ahead_and_approaching(self):
        for gaps in ([3,4,5,4,3,4],[18,21,24,27,30,33],[-26,-20,-14,-8,-3,0],[1,4,10,13,17,25]):
            self.assertFalse(additional_passes(rows(gaps),'up',30,6))

    def test_camera_perspective_and_missing_evidence(self):
        # Constant separation with both vehicles approaching the camera can
        # appear to grow as the product of their apparent sizes increases.
        seq=rows([2,3.125,8,18,32,50],[8,10,16,24,32,40])
        self.assertFalse(additional_passes(seq,'up',30,6))
        for missing in ('alignment','lane','shoulder','side'):
            seq=rows([2,5,10,15,22,28])
            if missing=='alignment':seq[2]['aligned']=False
            elif missing=='lane':seq[2]['vehicles'][1]['lane']=False
            elif missing=='shoulder':seq[2]['vehicles'][0]['overlap']=0
            else:seq[2]['vehicles'][0]['x']=75
            self.assertFalse(additional_passes(seq,'up',30,6))


if __name__=='__main__':unittest.main()
