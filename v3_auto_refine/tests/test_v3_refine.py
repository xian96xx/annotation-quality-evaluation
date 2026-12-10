"""Unit tests for v3_auto_refine (isolated temp files, zero API calls, v1 & v2 untouched)."""

import importlib.util
import json
import sqlite3
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from PIL import Image

V3_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = V3_ROOT / "scripts"


def load_mod(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M01 = load_mod("01_prepare_refine_set.py", "v3_m01")
M02 = load_mod("02_apply_and_render.py", "v3_m02")
M03 = load_mod("03_accept_workbench.py", "v3_m03")


class TestV3CoordinatesAndGuardrails(unittest.TestCase):
    def test_square_crop_clamps_to_image_edges(self):
        crop = M01.compute_square_crop([0, 0, 40, 30], img_w=640, img_h=360, factor=1.6)
        self.assertEqual(crop[0], 0)
        self.assertEqual(crop[1], 0)
        self.assertEqual(crop[2] - crop[0], crop[3] - crop[1])

    def test_px_100_roundtrip_accuracy(self):
        crop = [700, 300, 900, 500]
        orig = [740.0, 350.0, 860.0, 450.0]
        b100 = M01.bbox_px_to_100(orig, crop)
        self.assertEqual(b100, [20.0, 25.0, 80.0, 75.0])
        back = M01.bbox_100_to_px(b100, crop, 1920, 1080)
        self.assertEqual(back, orig)

    def test_guardrails_reject_invalid_and_collapsed_boxes(self):
        crop = [100, 100, 200, 200]
        fb = [120.0, 120.0, 180.0, 180.0]
        # Valid tight box
        mapped, note = M02.validate_and_map_box([25, 25, 75, 75], crop, 1920, 1080, fb, M01)
        self.assertEqual(note, "ok")
        self.assertEqual(mapped, [125.0, 125.0, 175.0, 175.0])
        # Out of 0..100 bounds
        mapped2, note2 = M02.validate_and_map_box([-5, 20, 80, 80], crop, 1920, 1080, fb, M01)
        self.assertEqual(mapped2, fb)
        self.assertIn("out_of_ruler_range", note2)
        # Collapsed box (<6px)
        mapped3, note3 = M02.validate_and_map_box([50, 50, 52, 52], crop, 1920, 1080, fb, M01)
        self.assertEqual(mapped3, fb)
        self.assertIn("collapsed_box", note3)

    def test_parse_json_obj_handles_fences(self):
        obj, err = M02.parse_json_obj('```json\n{"action":"refine","refined_box_100":[20,20,80,80]}\n```')
        self.assertEqual(err, "")
        self.assertEqual(obj["action"], "refine")

    def test_ruler_render_dimensions(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            im = Image.new("RGB", (640, 360), (50, 120, 200))
            out = tmp / "r1.jpg"
            M01.render_side_by_side_ruler(im, [100, 100, 200, 200], [20, 20, 80, 80], out_path=out)
            with Image.open(out) as r:
                self.assertEqual(r.size, (512 + 8 + 32 + 512 + 8, 32 + 512 + 8))


class TestV3WorkbenchAPI(unittest.TestCase):
    def test_accept_roundtrip_and_exports(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = tmp / "accept.sqlite"
            out_json = tmp / "accepted.json"
            out_csv = tmp / "summary.csv"
            M01.init_v3_db(
                db,
                [
                    {
                        "case_id": "trackA_f0001",
                        "track": "track_A",
                        "frame_id": "f0001",
                        "bucket": "极小目标框过宽",
                        "image_path": str(tmp / "x.jpg"),
                        "img_width": 1920,
                        "img_height": 1080,
                        "orig_bbox": [100.0, 100.0, 140.0, 140.0],
                        "crop_box": [88, 88, 152, 152],
                    }
                ],
            )
            conn = sqlite3.connect(db)
            conn.execute(
                "UPDATE cases SET final_bbox_json=?, iou_with_orig=?, guardrail_note='ok' WHERE case_id='trackA_f0001'",
                (json.dumps([105.0, 105.0, 135.0, 135.0]), 0.5625),
            )
            conn.commit()
            conn.close()

            server = ThreadingHTTPServer(("127.0.0.1", 0), M03.make_handler(db, out_json, out_csv))
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/api/cases?filter=all", timeout=5) as r:
                    d = json.loads(r.read().decode("utf-8"))
                self.assertEqual(d["counts"]["total"], 1)
                self.assertEqual(d["counts"]["reviewed"], 0)

                req = urllib.request.Request(
                    f"{base}/api/accept",
                    data=json.dumps({"case_id": "trackA_f0001", "human_accept": "采纳", "human_note": "ok"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertTrue(json.loads(r.read().decode("utf-8"))["ok"])

                with urllib.request.urlopen(f"{base}/api/export_accepted_json", timeout=5) as r:
                    acc = json.loads(r.read().decode("utf-8"))
                self.assertEqual(acc["count"], 1)
                self.assertEqual(acc["items"][0]["accepted_bbox_xyxy"], [105.0, 105.0, 135.0, 135.0])

                with urllib.request.urlopen(f"{base}/api/export_csv", timeout=5) as r:
                    csv_txt = r.read().decode("utf-8-sig")
                self.assertIn("trackA_f0001", csv_txt)
                self.assertIn("采纳", csv_txt)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
