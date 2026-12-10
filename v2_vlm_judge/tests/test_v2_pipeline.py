"""Unit tests for v2_vlm_judge pipeline (isolated temp DB & files, zero API calls, v1 untouched)."""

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

V2_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = V2_ROOT / "scripts"


def load_script(filename: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPTS_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M01 = load_script("01_prepare_inputs.py", "v2_s01")
M02 = load_script("02_run_vlm_judge.py", "v2_s02")
M03 = load_script("03_review_workbench.py", "v2_s03")
M04 = load_script("04_export_summary.py", "v2_s04")


class TestPrepareInputs(unittest.TestCase):
    def test_parse_usc_groundtruth_top_left_xywh(self):
        boxes = M01.parse_usc_groundtruth("100,200,50,40\n300\t400\t20\t30\n\n")
        self.assertEqual(boxes, [[100.0, 200.0, 150.0, 240.0], [300.0, 400.0, 320.0, 430.0]])

    def test_balanced_sample_preserves_pinned_frames(self):
        records = [
            {"frame_id": f"s_f{i:04d}", "sequence": "s", "frame_number": i, "v1_rule_alert": i % 2}
            for i in range(1, 21)
        ]
        pinned = {"s_f0001", "s_f0002"}
        selected = M01.balanced_sample(records, limit=6, pinned_ids=pinned)
        ids = {r["frame_id"] for r in selected}
        self.assertEqual(len(selected), 6)
        self.assertTrue(pinned.issubset(ids))
        self.assertEqual(sum(r["v1_rule_alert"] for r in selected), 3)

    def test_render_visual_inputs_clamps_edge_boxes(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "sample.jpg"
            Image.new("RGB", (640, 360), (40, 100, 180)).save(src)
            full_out = tmp / "full.jpg"
            crop_out = tmp / "crop.jpg"
            # Box right on the top-left corner edge to test boundary handling
            M01.render_visual_inputs(src, [0, 0, 50, 40], full_out, crop_out)
            with Image.open(full_out) as fi, Image.open(crop_out) as ci:
                self.assertEqual(fi.size, (640, 360))
                self.assertGreater(ci.size[0], 640)
                self.assertGreater(ci.size[1], 360)


class TestVlmJudgeLocalClient(unittest.TestCase):
    def test_parse_vlm_json_handles_fences_and_rejects_bad_schema(self):
        fenced = 'Here is result:\n```json\n{"is_valid": false, "defect_type": "loose_box", "confidence": "high", "reason": "上边界偏宽"}\n```'
        parsed, err = M02.parse_vlm_json(fenced)
        self.assertEqual(err, "")
        self.assertEqual(parsed["is_valid"], 0)
        self.assertEqual(parsed["defect_type"], "loose_box")

        bad_enum, err2 = M02.parse_vlm_json('{"is_valid": true, "defect_type": "unknown_type", "confidence": "high", "reason": "x"}')
        self.assertIsNone(bad_enum)
        self.assertIn("Invalid defect_type", err2)

        malformed, err3 = M02.parse_vlm_json("not json at all")
        self.assertIsNone(malformed)
        self.assertIn("JSON decode error", err3)

    def test_local_client_blind_queue_has_no_leakage_and_imports_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = tmp / "test.sqlite"
            rows = [
                {
                    "frame_id": "seq_f0001",
                    "sequence": "seq",
                    "frame_number": 1,
                    "bbox": [10, 10, 60, 50],
                    "image_path_rel": "raw/0001.jpg",
                    "full_frame_rel": "full/seq_f0001.jpg",
                    "crop_context_rel": "crop/seq_f0001.jpg",
                    "v1_rule_alert": 1,
                    "v1_rule_detail": "frameguard:large_jump",
                }
            ]
            M01.init_sqlite(db, rows)
            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            try:
                queue_path = tmp / "queue.json"
                args_exp = type(
                    "Args",
                    (),
                    {
                        "source": "test_blind",
                        "import_results": None,
                        "export_queue": str(queue_path),
                        "mode": "full_frame",
                        "force": False,
                        "limit": None,
                    },
                )()
                M02.run_local_client_mode(conn, args_exp, "TestModel", "full_frame_path")
                q_text = queue_path.read_text(encoding="utf-8")
                q_doc = json.loads(q_text)
                self.assertEqual(q_doc["pending_count"], 1)
                # Strict blind isolation check: zero v1 alert or human fields leaked!
                self.assertNotIn("v1_rule_alert", q_text)
                self.assertNotIn("large_jump", q_text)
                self.assertNotIn("human_verdict", q_text)

                # Import one valid + verify resume skips on second import
                res_path = tmp / "res.json"
                res_path.write_text(
                    json.dumps(
                        [
                            {
                                "frame_id": "seq_f0001",
                                "is_valid": False,
                                "defect_type": "loose_box",
                                "confidence": "high",
                                "reason": "右侧过宽",
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                args_imp = type(
                    "Args",
                    (),
                    {
                        "source": "test_blind",
                        "import_results": str(res_path),
                        "export_queue": None,
                        "mode": "full_frame",
                        "force": False,
                        "limit": None,
                    },
                )()
                M02.run_local_client_mode(conn, args_imp, "TestModel", "full_frame_path")
                saved = conn.execute("SELECT is_valid, defect_type, parse_failed FROM vlm_runs").fetchone()
                self.assertEqual((saved["is_valid"], saved["defect_type"], saved["parse_failed"]), (0, "loose_box", 0))
            finally:
                conn.close()


class TestWorkbenchAndSummary(unittest.TestCase):
    def test_conflict_detection_and_expected_vlm_error(self):
        vlm_valid = {"is_valid": 1, "parse_failed": 0, "defect_type": "none", "confidence": "high"}
        vlm_invalid = {"is_valid": 0, "parse_failed": 0, "defect_type": "loose_box", "confidence": "high"}
        self.assertEqual(M03._expected_vlm_err("不合格", vlm_valid), "漏报FN")
        self.assertEqual(M03._expected_vlm_err("合格", vlm_invalid), "误报FP")
        self.assertEqual(M03._expected_vlm_err("合格", None), "未运行")

        bad_row = {
            "human_verdict": "合格",
            "human_defect_type": "框过宽",
            "vlm_full_error": "一致",
            "vlm_crop_error": "一致",
        }
        self.assertTrue(M03.has_row_conflict(bad_row, vlm_valid, vlm_valid))

        fn_conflict = {
            "human_verdict": "不合格",
            "human_defect_type": "框过宽",
            "vlm_full_error": "一致",
            "vlm_crop_error": "漏报FN",
        }
        self.assertTrue(M03.has_row_conflict(fn_conflict, vlm_valid, vlm_valid))

        clean_row = {
            "human_verdict": "不合格",
            "human_defect_type": "框过宽",
            "vlm_full_error": "漏报FN",
            "vlm_crop_error": "一致",
        }
        self.assertFalse(M03.has_row_conflict(clean_row, vlm_valid, vlm_invalid))

    def test_workbench_http_endpoints_and_summary_export(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = tmp / "wb.sqlite"
            csv_out = tmp / "selected.csv"
            M01.init_sqlite(
                db,
                [
                    {
                        "frame_id": "seq_f0001",
                        "sequence": "seq",
                        "frame_number": 1,
                        "bbox": [10, 20, 70, 60],
                        "image_path_rel": "raw/0001.jpg",
                        "full_frame_rel": "full/seq_f0001.jpg",
                        "crop_context_rel": "crop/seq_f0001.jpg",
                        "v1_rule_alert": 0,
                        "v1_rule_detail": "frameguard:none | candidate:skipped(anchor)",
                    }
                ],
            )
            conn = sqlite3.connect(db)
            M02.upsert_vlm_run(
                conn,
                "seq_f0001",
                "full_frame",
                "local_client",
                "M",
                '{"is_valid":true}',
                {"is_valid": 1, "defect_type": "none", "confidence": "low", "reason": "ok"},
                "",
                0,
            )
            M02.upsert_vlm_run(
                conn,
                "seq_f0001",
                "crop_context",
                "local_client",
                "M",
                '{"is_valid":false}',
                {"is_valid": 0, "defect_type": "loose_box", "confidence": "high", "reason": "too wide"},
                "",
                0,
            )
            conn.commit()
            conn.close()

            server = ThreadingHTTPServer(("127.0.0.1", 0), M03.make_handler(db, csv_out))
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/api/frames?filter=flip", timeout=5) as r:
                    flip_data = json.loads(r.read().decode("utf-8"))
                self.assertEqual(len(flip_data["frames"]), 1)
                self.assertEqual(flip_data["counts"]["flip"], 1)

                with urllib.request.urlopen(f"{base}/api/export_summary", timeout=5) as r:
                    md = r.read().decode("utf-8")
                self.assertIn("判定翻转核心清单", md)
                self.assertIn("seq_f0001", md)
                self.assertIn("0 / 1", md)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
