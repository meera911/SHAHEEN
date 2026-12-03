"""Check that temporal features preserve information discarded by mean/std pooling."""
import unittest
from temporal_probe_8b import representations


class TemporalProbeTests(unittest.TestCase):
    def test_temporal_reversal_preserves_moments_but_changes_ordered_features(self):
        import torch
        torch.set_num_threads(2)
        visual=torch.zeros(1312,4);visual[1280:]=torch.arange(32).float().unsqueeze(1)
        other=visual.clone();other[1280:]=visual[1280:].flip(0)
        before,after=representations(visual),representations(other)
        self.assertTrue(torch.equal(before['moments'],after['moments']))
        self.assertFalse(torch.equal(before['ordered'],after['ordered']))
        self.assertFalse(torch.equal(before['deltas'],after['deltas']))
        self.assertTrue(all(torch.isfinite(vector).all() for vector in before.values()))


if __name__=='__main__':unittest.main()
