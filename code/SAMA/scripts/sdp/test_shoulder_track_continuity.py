import unittest

from shoulder_track_continuity import reconcile_tracks


def raw(tracks):
    rows=[]
    for i,items in enumerate(tracks):
        rows.append(dict(frame=i*6,vehicles=[dict(track=k,kind='car',box=[x,40,x+30,62]) for k,x in items]))
    return dict(observations=rows,stride=6)


class ContinuityTests(unittest.TestCase):
    def test_clean_handoff_and_chain_preserves_source(self):
        original=raw([[(i//3+1,50+i)] for i in range(9)])
        fixed,links=reconcile_tracks(original)
        self.assertEqual([o['vehicles'][0]['track'] for o in fixed['observations']], [1]*9)
        self.assertEqual([e['canonical'] for e in links],[1,1])
        self.assertEqual(original['observations'][-1]['vehicles'][0]['track'],3)

    def test_dense_traffic_blocks_ambiguous_handoff(self):
        first=[[(1,50),(9,52)]]*3
        last=[[(2,51),(9,52)]]*3
        self.assertEqual(reconcile_tracks(raw(first+last))[1],[])

    def test_missing_frame_and_unsupported_singletons(self):
        self.assertEqual(reconcile_tracks(raw([[(1,50)]]*3+[[]]+[[(2,50)]]*3))[1],[])
        self.assertEqual(reconcile_tracks(raw([[(1,50)]]*3+[[(2,50)]]))[1],[])

    def test_rejects_motion_or_class_discontinuity(self):
        jumping=raw([[(1,1)],[(1,26)],[(1,51)],[(2,52)],[(2,52)],[(2,52)]])
        self.assertEqual(reconcile_tracks(jumping)[1],[])
        changed=raw([[(1,50)]]*3+[[(2,50)]]*3)
        for row in changed['observations'][3:]:
            row['vehicles'][0]['kind']='bus'
        self.assertEqual(reconcile_tracks(changed)[1],[])


if __name__=='__main__':unittest.main()
