"""YOLO geometry mode (``--geometry yolo``): the rule, crop / map-back, engine + CLI with the fake worker.

The fake worker (AQE_YOLO_FAKE=1) runs through the real subprocess protocol with the current interpreter, sees the same
local crop (resized to imgsz) or full frame a real detector would see, and returns the bounding box of the coloured
block of the synthetic images, so no torch / ultralytics / weights are needed.
"""

import csv
import json
import os
import random
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from v5_test_helpers import V5_ROOT, load_module, make_image, rect_shape, write_sidecar

from aqe_pipeline import geometry as geo
from aqe_pipeline import providers as pv
from aqe_pipeline import sam3_geometry as s3
from aqe_pipeline import yolo_geometry as yg
from aqe_pipeline.engine import Pipeline, RunConfig
from aqe_pipeline.triage import REASON_TEXT, TriageConfig

OBJ = [200, 150, 300, 240]


class FakeYolo:
    def __enter__(self):
        self.old = os.environ.get("AQE_YOLO_FAKE")
        os.environ["AQE_YOLO_FAKE"] = "1"

    def __exit__(self, *exc):
        if self.old is None:
            os.environ.pop("AQE_YOLO_FAKE", None)
        else:
            os.environ["AQE_YOLO_FAKE"] = self.old


def yolo_dataset(root: Path) -> dict:
    """REPLACE (loose box), KEEP (box already right), REVIEW (nothing in its crop), zero-box (full frame)."""
    d = root / "frames"
    make_image(d / "a_loose.jpg", obj=tuple(OBJ))
    write_sidecar(d / "a_loose.jpg", [rect_shape("drone", [180, 130, 330, 265])])
    make_image(d / "k_clean.jpg", obj=tuple(OBJ))
    write_sidecar(d / "k_clean.jpg", [rect_shape("drone", [199, 149, 302, 242])])
    make_image(d / "m_missing.jpg", obj=(100, 100, 180, 180))
    write_sidecar(d / "m_missing.jpg", [rect_shape("drone", [400, 300, 470, 360])])
    make_image(d / "z_zero.jpg", obj=(260, 200, 380, 300), color=(40, 200, 60))
    tasks = root / "tasks.csv"
    tasks.write_text("image,label\nz_zero.jpg,drone\n", encoding="utf-8")
    return {"frames": d, "tasks": tasks}


class TestRule(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((yg.DEFAULT_CONF, yg.T_KEEP, yg.T_LOW, yg.AMBIG_IOU, yg.STORE_CONF, yg.DEFAULT_IMGSZ),
                         (0.25, 0.85, 0.30, 0.30, 0.05, 448))
        self.assertEqual(yg.REVIEW_REASONS, ("yolo_not_found", "yolo_low_agreement", "yolo_ambiguous"))
        for r in yg.REVIEW_REASONS:
            self.assertIn(r, REASON_TEXT)

    def test_decisions(self):
        coarse = [100, 100, 200, 200]
        self.assertEqual(yg.decide_refine([], coarse)[0], "REVIEW")
        self.assertEqual(yg.decide_refine([{"box": [101, 101, 199, 199], "score": 0.2}], coarse)[2]["review_reason"],
                         "yolo_not_found")                                          # below conf 0.25
        d, box, info = yg.decide_refine([{"box": [101, 101, 199, 199], "score": 0.2}], coarse, conf=0.1)
        self.assertEqual((d, box), ("KEEP", coarse))
        d, box, _ = yg.decide_refine([{"box": [110, 110, 230, 230], "score": 0.6}], coarse)
        self.assertEqual((d, box), ("REPLACE", [110, 110, 230, 230]))
        self.assertEqual(yg.decide_refine([{"box": [190, 190, 260, 260], "score": 0.9}], coarse)[2]["review_reason"],
                         "yolo_low_agreement")
        two = [{"box": [100, 100, 190, 200], "score": 0.9}, {"box": [110, 100, 200, 200], "score": 0.8}]
        self.assertEqual(yg.decide_refine(two, coarse)[2]["review_reason"], "yolo_ambiguous")
        self.assertEqual(yg.decide_zero_box([])[2]["review_reason"], "zero_box_not_found")
        self.assertEqual(yg.decide_zero_box([{"box": [1, 1, 9, 9], "score": 0.3}])[:2], ("FOUND", [1, 1, 9, 9]))
        self.assertEqual(yg.decide_zero_box(two)[0], "REVIEW")

    def test_same_decisions_as_the_sam3_rule_at_equal_thresholds(self):
        rng = random.Random(7)
        for _ in range(500):
            coarse = [rng.uniform(0, 300), rng.uniform(0, 300)]
            coarse += [coarse[0] + rng.uniform(20, 200), coarse[1] + rng.uniform(20, 200)]
            inst = []
            for _ in range(rng.randint(0, 4)):
                x, y = coarse[0] + rng.uniform(-80, 80), coarse[1] + rng.uniform(-80, 80)
                inst.append({"box": [x, y, x + rng.uniform(10, 220), y + rng.uniform(10, 220)], "score": round(rng.uniform(0, 1), 3)})
            dy, by, iy = yg.decide_refine(inst, coarse, conf=s3.TAU)
            ds, bs, is_ = s3.decide_refine(inst, coarse)
            self.assertEqual((dy, by), (ds, bs))
            self.assertEqual(iy.get("review_reason", "").replace("yolo", ""), is_.get("review_reason", "").replace("sam3", ""))

    def test_crop_and_map_back(self):
        im = Image.new("RGB", (640, 480))
        view, crop, sx, sy = yg.view_for(im, [180, 130, 330, 265], "local_crop", 448)
        self.assertEqual(view.size, (448, 448))
        self.assertEqual(crop, geo.compute_square_crop([180, 130, 330, 265], 640, 480))
        inner = [(v - crop[i % 2]) / (sx if i % 2 == 0 else sy) for i, v in enumerate(OBJ)]
        self.assertEqual(yg.map_back(inner, crop, sx, sy, 640, 480), [float(v) for v in OBJ])
        view, crop, sx, sy = yg.view_for(im, None, "local_crop", 448)              # zero-box: full frame
        self.assertEqual((view.size, crop, sx, sy), ((640, 480), [0, 0, 640, 480], 1.0, 1.0))
        self.assertEqual(yg.view_for(im, OBJ, "full", 448)[1], [0, 0, 640, 480])
        self.assertEqual(yg.map_back([-5, -5, 900, 900], [0, 0, 640, 480], 1, 1, 640, 480), [0.0, 0.0, 640.0, 480.0])

    def test_runner_checks(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                yg.YoloRunner.from_env_dir(td, "w.pt")                             # no interpreter
            with self.assertRaises(FileNotFoundError):
                yg.YoloRunner.from_env_dir(sys.executable, str(Path(td) / "missing.pt"))  # no weights
            w = Path(td) / "best.pt"
            w.write_bytes(b"x")
            r = yg.YoloRunner.from_env_dir(sys.executable, str(w), conf=0.3, imgsz=320, crop_mode="full")
            self.assertEqual((r.python_exe, r.conf, r.imgsz, r.crop_mode), (sys.executable, 0.3, 320, "full"))
        with self.assertRaises(ValueError):
            yg.YoloRunner(sys.executable, "w.pt", crop_mode="tiles")


class TestYoloStage(unittest.TestCase):
    def run_stage(self, crop_mode):
        with tempfile.TemporaryDirectory() as td, FakeYolo():
            ds = yolo_dataset(Path(td))
            cfg = RunConfig(workdir=Path(td) / "run", inputs=[str(ds["frames"])], tasks_csv=str(ds["tasks"]),
                            triage=TriageConfig(audit_rate=0.0), geometry="yolo", yolo_env=sys.executable,
                            yolo_weights="fake.pt", yolo_crop_mode=crop_mode)
            runner = yg.YoloRunner(sys.executable, "fake.pt", crop_mode=crop_mode)
            with Pipeline(cfg, pv.MockProvider(), log=lambda *a: None) as pipe:
                pipe.ingest()
                counts = pipe.yolo_stage(runner)
                pipe.finalize()
                rows = {r["box_id"].split("/")[-1]: dict(r) for r in pipe.conn.execute("SELECT * FROM boxes")}
        return counts, rows, runner

    def test_local_crop(self):
        counts, rows, runner = self.run_stage("local_crop")
        self.assertEqual(counts, {"REPLACE": 1, "KEEP": 1, "REVIEW": 1, "FOUND": 1})
        a, k, m, z = rows["a_loose.jpg#0"], rows["k_clean.jpg#0"], rows["m_missing.jpg#0"], rows["z_zero.jpg#zb:drone"]
        self.assertGreater(geo.box_iou(json.loads(a["final_bbox_json"]), OBJ), 0.95)     # mapped back from the crop
        self.assertEqual(json.loads(k["final_bbox_json"]), [199.0, 149.0, 302.0, 242.0])
        self.assertEqual(json.loads(m["final_bbox_json"]), [400.0, 300.0, 470.0, 360.0])
        self.assertGreater(geo.box_iou(json.loads(z["final_bbox_json"]), [260, 200, 381, 301]), 0.98)
        self.assertEqual((a["needs_review"], k["needs_review"], m["needs_review"], z["needs_review"]), (0, 0, 1, 0))
        self.assertEqual(json.loads(m["review_reasons_json"]), ["yolo_not_found"])
        info = json.loads(a["sam_json"])
        self.assertEqual((info["geometry"], info["decision"]), ("yolo", "REPLACE"))
        self.assertEqual(info["crop_box"], geo.compute_square_crop([180, 130, 330, 265], 640, 480))
        for r in (a, k, m, z):
            self.assertEqual(r["r2_action"], "skipped(yolo)")
            self.assertNotIn("sam_disagree", r["review_reasons_json"])
            self.assertNotIn("large_change", r["review_reasons_json"])
        self.assertEqual(runner.meta["crop_mode"], "local_crop")

    def test_full_frame(self):
        counts, rows, _ = self.run_stage("full")
        # in the full frame the detector sees the far object, which does not overlap the box -> still REVIEW
        self.assertEqual(counts, {"REPLACE": 1, "KEEP": 1, "REVIEW": 1, "FOUND": 1})
        self.assertEqual(json.loads(rows["a_loose.jpg#0"]["final_bbox_json"]), [200.0, 150.0, 301.0, 241.0])


class TestCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.aqe = load_module(V5_ROOT / "aqe.py", "aqe_cli_for_yolo")

    def test_run_exports_and_lists_only_the_review_box(self):
        with tempfile.TemporaryDirectory() as td, FakeYolo():
            ds = yolo_dataset(Path(td))
            wd = Path(td) / "run"
            rc = self.aqe.main(["run", "--input", str(ds["frames"]), "--tasks", str(ds["tasks"]), "--workdir", str(wd),
                                "--geometry", "yolo", "--yolo-env", sys.executable, "--yolo-weights", "best.pt",
                                "--yolo-conf", "0.3", "--audit-rate", "0"])
            with (wd / "export" / "review_queue.csv").open(encoding="utf-8-sig") as f:
                queue = list(csv.DictReader(f))
            conn = sqlite3.connect(wd / "run.sqlite")
            cfg = json.loads(conn.execute("SELECT value FROM meta WHERE key = 'config'").fetchone()[0])
            last = json.loads(conn.execute("SELECT value FROM meta WHERE key = 'last_provider'").fetchone()[0])
            conn.close()
        self.assertEqual(rc, 0)
        self.assertEqual(len(queue), 1)
        self.assertIn("m_missing", json.dumps(queue[0], ensure_ascii=False))
        self.assertEqual((cfg["geometry"], cfg["yolo_conf"], cfg["yolo_imgsz"], cfg["yolo_crop_mode"]),
                         ("yolo", 0.3, 448, "local_crop"))
        self.assertEqual(last, "yolo:best.pt:local_crop:conf=0.3")

    def test_usage_errors(self):
        with tempfile.TemporaryDirectory() as td:
            ds = yolo_dataset(Path(td))

            def run(i, *extra):
                return self.aqe.main(["run", "--input", str(ds["frames"]), "--workdir", str(Path(td) / f"w{i}"), *extra])

            self.assertEqual(run(1, "--geometry", "yolo"), 2)                                   # no env / weights
            self.assertEqual(run(2, "--geometry", "yolo", "--yolo-env", sys.executable), 2)      # no weights
            self.assertEqual(run(3, "--yolo-weights", "w.pt"), 2)                                # yolo option, vlm geometry
            self.assertEqual(run(4, "--geometry", "yolo", "--yolo-env", sys.executable, "--yolo-weights", "w.pt",
                                 "--sam-env", td), 2)
            self.assertEqual(run(5, "--geometry", "yolo", "--yolo-env", sys.executable, "--yolo-weights", "w.pt",
                                 "--yolo-conf", "1.5"), 2)
            self.assertEqual(run(6, "--geometry", "yolo", "--yolo-env", sys.executable, "--yolo-weights", "w.pt",
                                 "--protocol", "qwen_native"), 2)
            self.assertEqual(run(7, "--geometry", "yolo", "--yolo-env", sys.executable, "--yolo-weights", "w.pt",
                                 "--sam3-env", sys.executable), 2)
            # missing weights without the fake worker: the stage fails cleanly (exit 1), it does not crash
            self.assertEqual(run(8, "--geometry", "yolo", "--yolo-env", sys.executable,
                                 "--yolo-weights", str(Path(td) / "missing.pt")), 1)


if __name__ == "__main__":
    unittest.main()
