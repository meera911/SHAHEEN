"""Real source times, interval decoding, bounded fitting and collapse accounting."""
import unittest

import train_event_head_cpu as head


class EventHeadTests(unittest.TestCase):
    def test_nonuniform_timeline_bins_and_soft_targets_conserve_event_duration(self):
        edges=head.timeline_edges([0.,.2,1.1,1.8],2.)
        self.assertEqual(edges,[0.,.1,.65,1.4500000000000002,2.])
        target=head.occupancy(edges,[.3,1.7])
        self.assertAlmostEqual(sum(t*(b-a) for t,a,b in zip(target,edges,edges[1:])),1.4)
        self.assertTrue(all(0<=t<=1 for t in target))

    def test_normal_has_no_event_frame_targets(self):
        self.assertEqual(head.occupancy([0.,.5,2.],None),[0.,0.])

    def test_invalid_timestamps_are_rejected(self):
        for times,duration in [([0.,0.],2.),([0.,2.],2.),([0.,float('nan')],2.),([-1.,1.],2.)]:
            with self.assertRaises(ValueError):head.timeline_edges(times,duration)
        with self.assertRaises(ValueError):head.occupancy([0.,1.],[.1,1.1])

    def test_decoding_uses_real_bin_width_and_presence_gate(self):
        scores=[2.,-3.,2.];edges=[0.,1.,2.,4.]
        self.assertEqual(head.decode_interval(scores,edges),[2.,4.])
        self.assertIsNone(head.decode_interval(scores,edges,event_present=False))
        self.assertIsNone(head.decode_interval([-1.,-1.,-1.],edges))

    def test_linear_head_recovers_signal_with_intercept(self):
        import torch
        torch.set_num_threads(1)
        x=torch.tensor([[-2.],[-1.],[0.],[1.],[2.]])
        y=3*x[:,0]+2
        model=head.fit_ridge(x,y,torch.ones(5),alpha=0.)
        self.assertTrue(torch.allclose(head.predict_ridge(x,model),y,atol=1e-5))

    def test_no_positive_or_no_negative_supervision_fails(self):
        import torch
        for values in [torch.zeros(5),torch.ones(5)]:
            with self.assertRaises(ValueError):head.balanced_weights(values)

    def test_null_collapse_reports_event_misses(self):
        items=[]
        for event in [True]*13+[False]*2:
            items.append(dict(has_violation=event,predicted_event=False,predicted_interval=None,
                temporal_iou=0.,ungated_temporal_iou=0.,prior_temporal_iou=.5 if event else 0.,
                gated_prior_temporal_iou=0.,full_clip_temporal_iou=.5 if event else 0.))
        result=head.summarize(items)
        self.assertEqual(result['event_misses'],13);self.assertEqual(result['normal_false_alarms'],0)
        self.assertEqual(result['balanced_accuracy'],.5);self.assertEqual(result['event_mean_temporal_iou'],0.)


if __name__=='__main__':unittest.main()
