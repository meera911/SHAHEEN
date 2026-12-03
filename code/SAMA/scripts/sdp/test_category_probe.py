"""Check that video variation survives pooling and scaling is fitted on training only."""
import unittest

from probe_8b_categories import fit_preprocessing, pooled_features, transform


class CategoryProbeTests(unittest.TestCase):
    def test_temporal_variation_survives_when_means_are_identical(self):
        import torch
        still=torch.zeros(1312,4)
        moving=still.clone();moving[1280:1296]=1;moving[1296:]=-1
        a,b=pooled_features(still),pooled_features(moving)
        self.assertTrue(torch.equal(a[:12],b[:12]))
        self.assertFalse(torch.equal(a[12:],b[12:]))

    def test_validation_outliers_do_not_change_training_scaling(self):
        import torch
        training=torch.tensor([[1.,3.],[5.,7.]])
        mean,scale=fit_preprocessing(training)
        before=(mean.clone(),scale.clone())
        values=transform(torch.tensor([[1e6,-1e6]]),mean,scale)
        self.assertTrue(torch.isfinite(values).all())
        self.assertTrue(torch.equal(before[0],mean) and torch.equal(before[1],scale))
        self.assertTrue(torch.equal(mean,torch.tensor([3.,5.])))


if __name__=='__main__':unittest.main()
