"""Unit tests for v4_multi_dataset_bench: defect injection, coordinate roundtrip, guardrails, triage, and workbench API."""

import importlib.util
import json
import random
import sqlite3
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from PIL import Image

V4_ROOT = Path(__file__).resolve().parent.parent


def load_mod(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, V4_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


prep = load_mod("scripts/01_prepare_multidataset.py", "v4_prep_test")
scorer = load_mod("scripts/02_apply_and_score.py", "v4_scorer_test")
wb = load_mod("scripts/03_triage_workbench.py", "v4_wb_test")


class TestV4DefectAndGeometry(unittest.TestCase):
    def test_defect_injection_respects_bounds_and_semantics(self):
        rng = random.Random(42)
        gt = [200.0, 150.0, 320.0, 230.0]
        img_w, img_h = 1280, 720

        clean = prep.inject_defect(gt, "clean_gt", img_w, img_h, rng)
        self.assertEqual(clean, gt)

        loose = prep.inject_defect(gt, "loose_box", img_w, img_h, rng)
        self.assertLess(loose[0], gt[0])
        self.assertGreater(loose[2], gt[2])
        self.assertLess(prep.box_iou(loose, gt), 0.85)

        clipped = prep.inject_defect(gt, "clipped_edge", img_w, img_h, rng)
        self.assertGreaterEqual(clipped[0], gt[0])
        self.assertLessEqual(clipped[2], gt[2])
        self.assertLess(prep.box_iou(clipped, gt), 0.92)

        drifted = prep.inject_defect(gt, "offset_drift", img_w, img_h, rng)
        self.assertLess(prep.box_iou(drifted, gt), 0.85)
        self.assertGreaterEqual(drifted[0], 0.0)
        self.assertLessEqual(drifted[2], img_w)

    def test_xywh_to_xyxy_and_px_100_roundtrip(self):
        b = prep.xywh_to_xyxy([100.0, 50.0, 80.0, 60.0], 640, 480)
        self.assertEqual(b, [100.0, 50.0, 180.0, 110.0])
        crop = prep.compute_square_crop(b, 640, 480)
        b100 = prep.bbox_px_to_100(b, crop)
        back = prep.bbox_100_to_px(b100, crop, 640, 480)
        for v1, v2 in zip(b, back):
            self.assertAlmostEqual(v1, v2, delta=0.4)

    def test_guardrails_reject_collapsed_and_extreme_boxes(self):
        fb = [100.0, 100.0, 200.0, 180.0]
        crop = prep.compute_square_crop(fb, 1280, 720)
        mapped, note = scorer.validate_and_map_box([50, 50, 51, 51], crop, 1280, 720, fb, prep)
        self.assertEqual(mapped, fb)
        self.assertIn("guardrail_fallback", note)

        mapped2, note2 = scorer.validate_and_map_box([18, 25, 82, 75], crop, 1280, 720, fb, prep)
        self.assertEqual(note2, "ok")
        self.assertNotEqual(mapped2, fb)

    def test_triage_flagging_logic(self):
        # Clean GT that stays high IoU should NOT trigger triage
        f0, _ = scorer.compute_triage_flag("track_A", "clean_gt", True, "ok(keep)", 1.0, 0.0, 1.0, None)
        self.assertEqual(f0, 0)
        # Clean GT that degrades below 0.85 MUST trigger triage
        f1, r1 = scorer.compute_triage_flag("track_A", "clean_gt", True, "ok", 0.78, -0.22, 0.78, None)
        self.assertEqual(f1, 1)
        self.assertIn("干净对照退化", r1)
        # Defective box that improves to 0.86 should NOT trigger triage
        f2, _ = scorer.compute_triage_flag("track_A", "loose_box", True, "ok", 0.86, 0.34, 0.55, None)
        self.assertEqual(f2, 0)
        # Defective box that fails to improve MUST trigger triage
        f3, r3 = scorer.compute_triage_flag("track_A", "clipped_edge", True, "ok", 0.65, -0.05, 0.70, None)
        self.assertEqual(f3, 1)
        self.assertIn("精修未提升", r3)
        # Zero-box miss MUST trigger triage
        f4, r4 = scorer.compute_triage_flag("track_B", "zero_box", True, "abstained", 0.0, None, None, 0)
        self.assertEqual(f4, 1)
        self.assertIn("零框拒答", r4)

    def test_ruler_render_dimensions(self):
        im = Image.new("RGB", (640, 480), (80, 120, 160))
        crop = prep.compute_square_crop([200, 150, 320, 230], 640, 480)
        pair = prep.render_ruler_pair(im, crop, [200, 150, 320, 230], "red_dashed", "car")
        self.assertEqual(pair.size, (1072, 552))
        zb = prep.render_fullframe_ruler(im, "airplane")
        self.assertGreaterEqual(zb.width, 360)


class TestV4WorkbenchAPI(unittest.TestCase):
    def test_triage_filter_accept_and_exports(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            db_p = td_p / "bench_log.sqlite"
            prep.init_db(db_p)
            conn = sqlite3.connect(db_p)
            conn.execute(
                """
                INSERT INTO cases (
                    case_id, track, dataset, frame_id, target_class, defect_type, size_bucket,
                    image_path, img_width, img_height, gt_bbox_json, orig_bbox_json, final_bbox_json,
                    iou_before, iou_after, delta_iou, needs_human_review, triage_reason
                ) VALUES
                ('c1', 'track_A', 'coco_val2017', 'COCO_1', 'dog', 'loose_box', '60-120px', 'x.jpg', 640, 480,
                 '[10,10,110,110]', '[0,0,130,130]', '[11,11,109,109]', 0.59, 0.96, 0.37, 0, ''),
                ('c2', 'track_A', 'visdrone_det', 'VD_1', 'car', 'clipped_edge', '<35px', 'y.jpg', 1280, 720,
                 '[10,10,40,40]', '[16,10,40,40]', '[14,10,40,40]', 0.80, 0.68, -0.12, 1, '精修未提升')
                """
            )
            conn.commit()
            conn.close()

            srv = ThreadingHTTPServer(("127.0.0.1", 0), wb.make_handler(db_p, td_p))
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/api/cases?filter=triage", timeout=5) as r:
                    triage = json.loads(r.read().decode("utf-8"))["cases"]
                self.assertEqual([c["case_id"] for c in triage], ["c2"])

                req = urllib.request.Request(
                    f"{base}/api/accept",
                    data=json.dumps({"case_id": "c2", "human_accept": "需微调", "human_note": "ok"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertTrue(json.loads(r.read().decode("utf-8"))["ok"])

                with urllib.request.urlopen(f"{base}/api/stats", timeout=5) as r:
                    st = json.loads(r.read().decode("utf-8"))
                self.assertEqual(st["triage_total"], 1)
                self.assertEqual(st["triage_reviewed"], 1)
                self.assertEqual(st["partial"], 1)

                with urllib.request.urlopen(f"{base}/api/export_csv", timeout=5) as r:
                    self.assertIn("VD_1", r.read().decode("utf-8-sig"))
                with urllib.request.urlopen(f"{base}/api/export_accepted_json", timeout=5) as r:
                    self.assertEqual(json.loads(r.read().decode("utf-8"))["count"], 0)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
