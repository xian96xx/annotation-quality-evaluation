"""v8 helpers: statistics, pre-registered decisions, run commands and the run-database reader.

Synthetic data only; no model is called and no real run is read.
"""

import importlib.util
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import lvlm_common as lc  # noqa: E402


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


runner = load("v8_run_sets", "01_run_sets.py")
evaluator = load("v8_eval", "02_eval.py")
bias = load("v8_coord_bias", "04_coord_bias.py")


def make_run_db(folder: Path, config: dict | None = None, boxes=(), calls=(), with_sam=True):
    """with_sam=False mimics the older v6 heldout / heldout2 schema that has no sam_json column."""
    folder.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(folder / "run.sqlite")
    conn.executescript(
        "CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);"
        "CREATE TABLE images(image_id INTEGER PRIMARY KEY, rel_path TEXT);"
        "CREATE TABLE boxes(box_id TEXT, file_stem TEXT, image_id INTEGER, mode TEXT, route TEXT, work_bbox_json TEXT,"
        " s1_bbox_json TEXT, r1_bbox_json TEXT, final_bbox_json TEXT, r1_action TEXT, r1_confidence TEXT,"
        " guardrail_note TEXT, r1_reason TEXT, s1_found INTEGER, needs_review INTEGER"
        + (", sam_json TEXT);" if with_sam else ");") +
        "CREATE TABLE vlm_calls(box_id TEXT, stage TEXT, status TEXT, latency_ms REAL);")
    if config is not None:
        conn.execute("INSERT INTO meta VALUES('config', ?)", (json.dumps(config),))
    for i, b in enumerate(boxes, 1):
        conn.execute("INSERT INTO images VALUES(?, ?)", (i, b["image"]))
        vals = (b["box_id"], b["stem"], i, b["mode"], b.get("route", "vlm"), json.dumps(b.get("input", [0, 0, 10, 10])),
                "", json.dumps(b["r1"]), json.dumps(b["e1"]), b["action"], "medium", b.get("note", "ok"),
                "reason", None, b.get("review", 0))
        if with_sam:
            vals += (json.dumps({"accepted": b.get("sam", False)}),)
        conn.execute(f"INSERT INTO boxes VALUES({','.join('?' * len(vals))})", vals)
    conn.executemany("INSERT INTO vlm_calls VALUES(?,?,?,?)", calls)
    conn.commit()
    conn.close()


class TestStatsAndDecisions(unittest.TestCase):
    def test_iou_matches_v6_definition(self):
        self.assertEqual(lc.iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertEqual(lc.iou([0, 0, 10, 10], [5, 0, 15, 10]), round(50 / 150, 4))
        self.assertEqual(lc.iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

    def test_bootstrap_is_deterministic_and_brackets_constant_shift(self):
        d = [0.02, -0.01, 0.03, 0.0, 0.01] * 6
        self.assertEqual(lc.boot_ci(d), lc.boot_ci(d))
        lo, hi = lc.boot_ci([0.05] * 20)
        self.assertEqual((lo, hi), (0.05, 0.05))

    def test_non_inferiority_margin(self):
        self.assertTrue(lc.non_inferior(-0.029))
        self.assertFalse(lc.non_inferior(-0.03))
        self.assertFalse(lc.non_inferior(-0.10))

    def test_ruler_frame_and_bias_fit(self):
        crop = [100, 200, 300, 400]  # 200 x 200 px crop
        self.assertEqual(bias.to_ruler([150, 250, 250, 350], crop), [25.0, 25.0, 75.0, 75.0])
        gt = [10, 30, 50, 70, 90]
        slope, icpt, err = bias.fit(gt, [x for x in gt])
        self.assertAlmostEqual(slope, 1.0)
        self.assertAlmostEqual(icpt, 0.0)
        self.assertAlmostEqual(err, 0.0)
        slope, icpt, _ = bias.fit(gt, [0.25 * x + 40 for x in gt])  # answers shrunk toward the middle
        self.assertAlmostEqual(slope, 0.25)
        self.assertAlmostEqual(icpt, 40.0)

    def test_decision_and_fallback_rules(self):
        self.assertTrue(lc.decision_correct("keep", "clean_gt"))
        self.assertFalse(lc.decision_correct("refine", "clean_gt"))
        self.assertTrue(lc.decision_correct("refine", "loose_box"))
        self.assertFalse(lc.decision_correct("keep", "offset_drift"))
        self.assertTrue(lc.is_fallback("parse_error(JSON decode error)"))
        self.assertTrue(lc.is_fallback("guardrail_fallback:extreme_area_ratio(9.00x)"))
        self.assertFalse(lc.is_fallback("ok"))
        self.assertFalse(lc.is_fallback("ok(keep)"))


class TestRunCommands(unittest.TestCase):
    def test_commands_reuse_the_original_config(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "drone_r1"
            make_run_db(src, {"inputs": ["D:/x/images"], "tasks_csv": "D:/x/tasks.csv", "zero_box_classes": [],
                              "route": "all", "sequence": False, "tiny_px": 35.0, "review_confidence": "low",
                              "audit_rate": 0.0, "seed": 20261130})
            orig = runner.claude_run
            runner.claude_run = lambda name: src
            try:
                c = runner.build_cmd("drone", "claude-cache", Path(td) / "w1", "S", "cpu", python="py")
                o = runner.build_cmd("drone", "ollama", Path(td) / "w2", "S", "cpu", model="m:1", python="py")
            finally:
                runner.claude_run = orig
        for cmd in (c, o):
            self.assertEqual(cmd[cmd.index("--tasks") + 1], "D:/x/tasks.csv")
            self.assertEqual(cmd[cmd.index("--seed") + 1], "20261130")
            self.assertEqual(cmd[cmd.index("--audit-rate") + 1], "0.0")
            self.assertEqual(cmd[cmd.index("--sam-env") + 1], "S")
        self.assertEqual(c[c.index("--provider") + 1], "local_client")
        self.assertEqual(Path(c[c.index("--warm-cache") + 1]), src / "run.sqlite")
        self.assertEqual(o[o.index("--provider") + 1], "ollama")
        self.assertEqual(o[o.index("--workers") + 1], "1")
        self.assertNotIn("--warm-cache", o)
        self.assertEqual(runner.tag_for("ollama", "gemma4:12b-it-q4_K_M", "off"), "gemma4-12b-it-q4_K_M_think-off_e1")
        self.assertEqual(runner.tag_for("claude-cache", None, "off"), "claude_e1")


class TestRunReader(unittest.TestCase):
    def test_load_run_reads_boxes_latency_and_errors(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            make_run_db(run, boxes=[
                {"box_id": "b1", "stem": "s1", "image": "sub/a.jpg", "mode": "refine", "r1": [1, 1, 9, 9],
                 "e1": [1, 1, 8, 8], "action": "refine", "sam": True},
                {"box_id": "b2", "stem": "s2", "image": "b.jpg", "mode": "refine", "r1": [0, 0, 10, 10],
                 "e1": [0, 0, 10, 10], "action": "keep", "review": 1, "note": "parse_error(x)"},
                {"box_id": "b3", "stem": "s3", "image": "c.jpg", "mode": "refine", "route": "protected",
                 "r1": [0, 0, 1, 1], "e1": [0, 0, 1, 1], "action": ""}],
                calls=[("b1", "R1", "done", 1500.0), ("b2", "R1", "done", 500.0), ("b2", "R2", "done", 9.0),
                       ("b1", "R1", "error", None)])
            out = evaluator.load_run(run)
        self.assertEqual(out.pop("__errors__"), {"error": 1})
        self.assertEqual(set(out), {"a.jpg", "b.jpg"}, "protected boxes are not VLM-routed")
        self.assertEqual(out["a.jpg"]["latency_ms"], [1500.0])
        self.assertTrue(out["a.jpg"]["sam_accepted"])
        self.assertEqual(out["b.jpg"]["review"], 1)
        self.assertTrue(lc.is_fallback(out["b.jpg"]["note"]))

    def test_load_run_accepts_the_older_schema_without_sam_json(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "old"
            make_run_db(run, with_sam=False, boxes=[
                {"box_id": "b1", "stem": "s1", "image": "a.jpg", "mode": "refine", "r1": [1, 1, 9, 9],
                 "e1": [1, 1, 9, 9], "action": "refine"}])
            out = evaluator.load_run(run)
        self.assertEqual(out["a.jpg"]["r1"], [1, 1, 9, 9])
        self.assertFalse(out["a.jpg"]["sam_accepted"])


if __name__ == "__main__":
    unittest.main()
