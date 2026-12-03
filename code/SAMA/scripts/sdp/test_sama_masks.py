"""Ensure small mask regions survive reduction without introducing foreground in empty masks."""
import unittest

import cv2
import numpy as np

from run_sama import resize_mask


class MaskResizeTests(unittest.TestCase):
    def test_small_object_survives_both_model_grids(self):
        mask = np.zeros((1080, 1920), np.uint8)
        mask[1077, 1917] = 255
        self.assertFalse(np.any(cv2.resize(mask, (16, 16), interpolation=cv2.INTER_NEAREST)))
        for size in (16, 112):
            reduced = resize_mask(mask, size)
            self.assertEqual(reduced[-1, -1], 1)
            self.assertTrue(set(np.unique(reduced)).issubset({0, 1}))

    def test_missing_object_stays_empty(self):
        self.assertFalse(np.any(resize_mask(np.zeros((1080, 1920), np.uint8), 16)))


if __name__ == '__main__':
    unittest.main()
