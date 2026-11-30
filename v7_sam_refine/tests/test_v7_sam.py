"""v7 post-processing / guard (base env) and an optional SAM smoke test (SAM env + AQE_SAM2_CHECKPOINT)."""

import os
import sys
import unittest
from pathlib import Path

import numpy as np

V7 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V7))
import sam_refine  # noqa: E402,F401
from sam_refine.postprocess import guarded, mask_to_box  # noqa: E402

try:
    import cv2  # noqa: F401
    HAVE_CV2 = True
except ImportError:
    HAVE_CV2 = False


@unittest.skipUnless(HAVE_CV2, "OpenCV not installed")
class TestMaskToBox(unittest.TestCase):
    def test_small_specks_are_dropped(self):
        m = np.zeros((200, 300), bool)
        m[50:150, 100:220] = True          # 12000 px main object
        m[5:9, 5:9] = True                 # 16 px speck (<2%)
        box, st = mask_to_box(m)
        self.assertEqual(box, [100.0, 50.0, 220.0, 150.0])
        self.assertEqual((st["kept_components"], st["dropped_components"]), (1, 1))

    def test_large_parts_of_an_occluded_object_are_kept(self):
        m = np.zeros((200, 300), bool)
        m[40:160, 20:90] = True            # left part
        m[40:160, 120:200] = True          # right part behind an occluder
        box, st = mask_to_box(m)
        self.assertEqual(box, [20.0, 40.0, 200.0, 160.0])
        self.assertEqual(st["kept_components"], 2)

    def test_empty_mask(self):
        self.assertEqual(mask_to_box(np.zeros((10, 10), bool))[0], None)


class TestGuard(unittest.TestCase):
    def test_accept_fallback_and_agreement(self):
        prompt = [100.0, 100.0, 200.0, 200.0]
        box, acc, agree = guarded(prompt, [104.0, 102.0, 198.0, 203.0])
        self.assertTrue(acc)
        self.assertAlmostEqual(agree, 0.8959, places=4)
        box, acc, agree = guarded(prompt, [100.0, 100.0, 140.0, 140.0])   # SAM grabbed a part only
        self.assertEqual((box, acc), (prompt, False))
        self.assertLess(agree, 0.7)
        self.assertEqual(guarded(prompt, None), (prompt, False, 0.0))


@unittest.skipUnless(os.environ.get("AQE_SAM2_CHECKPOINT"), "set AQE_SAM2_CHECKPOINT and run with the SAM env python")
class TestSamSmoke(unittest.TestCase):
    def test_box_prompt_recovers_synthetic_object(self):
        from sam_refine.runner import SamBoxRefiner

        rgb = np.full((480, 640, 3), 210, np.uint8)
        rgb[150:330, 200:420] = (30, 80, 200)
        sam = SamBoxRefiner(os.environ["AQE_SAM2_CHECKPOINT"], device=os.environ.get("AQE_SAM2_DEVICE", "auto"))
        out = sam.refine_image(rgb, {"loose": [170.0, 120.0, 450.0, 360.0]})
        from aqe_pipeline import geometry as geo

        self.assertGreater(geo.box_iou(out["loose"]["sam_box"], [200, 150, 420, 330]), 0.95)


if __name__ == "__main__":
    unittest.main()
