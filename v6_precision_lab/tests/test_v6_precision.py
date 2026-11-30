"""v6 precision-lab helpers: P2 view layout/enhancement, bias shrink, snap acceptance, GrabCut, P2 import."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

V6 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V6))
import precision_lab  # noqa: E402,F401
from aqe_pipeline import geometry as geo  # noqa: E402
from precision_lab.snap import accept_snap, apply_bias, grabcut_snap  # noqa: E402
from precision_lab.views import TILE, maybe_enhance, render_precision_view  # noqa: E402


def scene(bg=(200, 200, 205), obj=(40, 90, 200), box=(220, 140, 380, 300), size=(640, 480)):
    im = Image.new("RGB", size, bg)
    ImageDraw.Draw(im).rectangle(box, fill=obj)
    return im


class TestP2View(unittest.TestCase):
    def test_layout_and_corner_marks(self):
        im = scene()
        box = [220.0, 140.0, 381.0, 301.0]
        crop = geo.compute_square_crop(box, 640, 480)
        view, enh = render_precision_view(im, crop, box, "cup")
        self.assertEqual(view.size, (1302, 908))
        self.assertEqual(enh, "")
        b100 = geo.bbox_px_to_100(box, crop)
        rx0, ry0 = 384 + 10 + 34, 34
        cx = int(round(rx0 + b100[0] / 100 * (TILE - 1))) + 3
        cy = int(round(ry0 + b100[1] / 100 * (TILE - 1)))
        r, g, b = view.getpixel((cx, cy))
        self.assertTrue(r > 200 and g > 170 and b < 80, msg=f"yellow corner expected, got {(r, g, b)}")

    def test_enhancement_only_for_dark_or_flat_crops(self):
        bright = Image.new("RGB", (64, 64), (180, 180, 180))
        ImageDraw.Draw(bright).rectangle((0, 0, 31, 63), fill=(20, 20, 20))
        self.assertEqual(maybe_enhance(bright)[1], "")
        dark = Image.new("RGB", (64, 64), (25, 22, 20))
        ImageDraw.Draw(dark).rectangle((10, 10, 40, 40), fill=(45, 40, 35))
        self.assertIn(maybe_enhance(dark)[1], ("CLAHE", "autocontrast"))


class TestSnapAndBias(unittest.TestCase):
    def test_apply_bias_shrinks_by_own_size(self):
        self.assertEqual(apply_bias([100, 100, 200, 300], {"left": 0.02, "top": 0.0, "right": 0.03, "bottom": 0.01}),
                         [102.0, 100.0, 197.0, 298.0])

    def test_accept_snap_threshold(self):
        box = [100.0, 100.0, 200.0, 200.0]
        self.assertEqual(accept_snap(box, [104, 103, 197, 205]), ([104, 103, 197, 205], True))
        self.assertEqual(accept_snap(box, [120, 100, 200, 200]), (box, False))  # left edge moved 20%
        self.assertEqual(accept_snap(box, None), (box, False))

    def test_grabcut_recovers_high_contrast_object(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV not installed")
        im = scene()
        snapped = grabcut_snap(im, [205.0, 128.0, 396.0, 312.0])
        self.assertIsNotNone(snapped)
        self.assertGreater(geo.box_iou(snapped, [220, 140, 381, 301]), 0.9)


class TestP2Import(unittest.TestCase):
    def test_import_maps_with_guardrails_and_rejects_invalid(self):
        script = V6 / "scripts" / "02_p2_queue.py"
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            r1 = [100.0, 100.0, 200.0, 180.0]
            crop = geo.compute_square_crop(r1, 640, 480)
            keymap = {"p2_q001": {"box_id": "b1", "image": "x.jpg", "label": "car", "r1_bbox": r1, "r1_action": "refine",
                                  "crop_box": crop, "width": 640, "height": 480, "enhance": "", "view": ""}}
            (out / "_keymap.json").write_text(json.dumps(keymap), encoding="utf-8")
            good = out / "good.json"
            good.write_text(json.dumps({"p2_q001": {"final_box_100": [20, 22.5, 80, 77.5], "confidence": "high"}}), encoding="utf-8")
            r = subprocess.run([sys.executable, str(script), "import", "--out", str(out), "--answers", str(good)],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, msg=r.stderr)
            res = json.loads((out / "p2_results.json").read_text(encoding="utf-8"))["b1"]
            self.assertEqual(res["guardrail"], "ok")
            self.assertEqual(res["p2_bbox"], geo.bbox_100_to_px([20, 22.5, 80, 77.5], crop, 640, 480))
            bad = out / "bad.json"
            bad.write_text(json.dumps({"p2_q001": {"final_box_100": [80, 10, 20, 50], "confidence": "high"}}), encoding="utf-8")
            r2 = subprocess.run([sys.executable, str(script), "import", "--out", str(out), "--answers", str(bad)],
                                capture_output=True, text=True)
            self.assertEqual(r2.returncode, 2)


if __name__ == "__main__":
    unittest.main()
