"""Round 5 helpers (base env, no torch): zoom window geometry and temporal box helpers."""

import sys
import unittest
from pathlib import Path

V7 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V7))
import sam_refine  # noqa: E402,F401
from sam_refine.temporal import (apply_offsets, interp_box, mean_offsets, median_size_box,  # noqa: E402
                                 side_offsets, size_ratio_ok)
from sam_refine.zoom import from_window, to_window, touches_border, zoom_window  # noqa: E402


class TestTemporal(unittest.TestCase):
    def test_keyframe_offsets_round_trip(self):
        human, sam = [100, 50, 130, 70], [101, 49, 128, 69]          # SAM missed 1 px left, 2 px right, 1 px bottom
        o_abs = side_offsets(human, sam, relative=False)
        self.assertEqual(o_abs, [1.0, -1.0, 2.0, 1.0])
        o = side_offsets(human, sam)
        for a, b in zip(apply_offsets(sam, o), human):
            self.assertAlmostEqual(a, b)
        # relative offsets scale with the target: a 2x larger SAM box gets 2x the px correction
        big = apply_offsets([0, 0, 54, 40], o)
        self.assertAlmostEqual(big[2] - 54, 4.0)
        self.assertEqual(mean_offsets([[0, 0, 1, 1], [1, 0, 0, 1]]), [0.5, 0.0, 0.5, 1.0])

    def test_size_guard_median_and_interp(self):
        self.assertTrue(size_ratio_ok([0, 0, 30, 20], [0, 0, 25, 18]))
        self.assertFalse(size_ratio_ok([0, 0, 60, 20], [0, 0, 25, 18]))   # twice as wide
        self.assertFalse(size_ratio_ok([0, 0, 0, 20], [0, 0, 25, 18]))
        b = median_size_box([10, 10, 30, 20], [[10, 10, 30, 20], [0, 0, 24, 12], [5, 5, 27, 17]])
        self.assertEqual(b, [9.0, 9.0, 31.0, 21.0])                       # centre (20, 15), median 22 x 12
        self.assertEqual(interp_box([0, 0, 10, 10], [10, 20, 30, 40], 0.5), [5.0, 10.0, 20.0, 25.0])


class TestZoomWindow(unittest.TestCase):
    def test_centred_square_with_minimum_side(self):
        self.assertEqual(zoom_window([100, 100, 120, 110], 1920, 1080, k=5), [60, 55, 160, 155])   # 5 x 20 px
        self.assertEqual(zoom_window([100, 100, 106, 104], 1920, 1080, k=5, min_side=64), [71, 70, 135, 134])

    def test_window_is_shifted_not_shrunk_at_the_border(self):
        win = zoom_window([2, 1070, 22, 1079], 1920, 1080, k=5)
        self.assertEqual(win, [0, 980, 100, 1080])
        self.assertEqual(win[2] - win[0], win[3] - win[1])

    def test_capped_by_image_short_side(self):
        self.assertEqual(zoom_window([0, 0, 300, 200], 500, 281, k=5), [10, 0, 291, 281])  # centred on x=150

    def test_round_trip_and_border_flag(self):
        win = [60, 55, 160, 155]
        local = to_window([100, 100, 120, 110], win)
        self.assertEqual(local, [40.0, 45.0, 60.0, 55.0])
        self.assertEqual(from_window(local, win), [100.0, 100.0, 120.0, 110.0])
        self.assertFalse(touches_border(local, win))
        self.assertTrue(touches_border([0.0, 10.0, 30.0, 40.0], win))
        self.assertIsNone(from_window(None, win))


if __name__ == "__main__":
    unittest.main()
