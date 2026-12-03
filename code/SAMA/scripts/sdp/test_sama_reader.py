"""Regression checks for frame identity when container seeking is unreliable."""
import unittest
from unittest.mock import patch

import numpy as np

from sama_full_masks import VideoFrames


class Capture:
    actual_frames = 136

    def __init__(self, path):
        self.position = 0

    def set(self, prop, position):
        raise AssertionError('Frame seeking must not be used for indexed decoding')

    def grab(self):
        if self.position >= self.actual_frames:
            return False
        self.position += 1
        return True

    def read(self):
        if self.position >= self.actual_frames:
            return False, None
        image = np.full((8, 8, 3), self.position, dtype=np.uint8)
        self.position += 1
        return True, image

    def release(self):
        pass


class ReaderTests(unittest.TestCase):
    def test_forward_and_reverse_access_preserve_frame_numbers(self):
        with patch('cv2.VideoCapture', Capture):
            reader = VideoFrames(dict(video='timestamp_gaps.mov', frame_count=136), block_size=16)
            for index in [135, 64, 15, 0, 112, 134]:
                self.assertTrue(np.all(np.asarray(reader.rgb(index)) == index))
            reader.close()

    def test_missing_source_frame_is_reported_without_padding(self):
        with patch('cv2.VideoCapture', Capture), patch.object(Capture, 'actual_frames', 135):
            reader = VideoFrames(dict(video='truncated.mov', frame_count=136), block_size=16)
            with self.assertRaisesRegex(RuntimeError, 'Cannot decode source frame 135'):
                reader.rgb(135)
            reader.close()


if __name__ == '__main__':
    unittest.main()
