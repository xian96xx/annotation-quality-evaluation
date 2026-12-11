"""SAM 3 geometry mode (``--geometry sam3``): parity with the v10 rule, engine + CLI with a fake worker,
and the per-call commit that keeps answers when a run is interrupted.

The fake worker (AQE_SAM3_FAKE=1) runs through the real subprocess protocol with the current interpreter and
returns the bounding box of the coloured block of the synthetic images, so no torch / transformers is needed.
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

from v5_test_helpers import REPO_ROOT, V5_ROOT, build_dataset, load_module, make_image, rect_shape, stage_answer, write_sidecar

from aqe_pipeline import providers as pv
from aqe_pipeline import sam3_geometry as s3
from aqe_pipeline.engine import Pipeline, RunConfig
from aqe_pipeline.triage import TriageConfig

V10_SCRIPTS = REPO_ROOT / "v10_triage" / "scripts"
V10_RESULTS = REPO_ROOT / "v10_triage" / "results"


class FakeSam3:
    """Context manager that switches the worker to its fake mode."""

    def __enter__(self):
        self.old = os.environ.get("AQE_SAM3_FAKE")
        os.environ["AQE_SAM3_FAKE"] = "1"

    def __exit__(self, *exc):
        if self.old is None:
            os.environ.pop("AQE_SAM3_FAKE", None)
        else:
            os.environ["AQE_SAM3_FAKE"] = self.old


def sam3_dataset(root: Path) -> dict:
    """One image per decision: REPLACE (loose box), KEEP (box already right), REVIEW (nothing overlaps), zero-box."""
    d = root / "frames"
    make_image(d / "a_loose.jpg", obj=(200, 150, 300, 240))
    write_sidecar(d / "a_loose.jpg", [rect_shape("car", [180, 130, 330, 265])])
    make_image(d / "k_clean.jpg", obj=(200, 150, 300, 240))
    write_sidecar(d / "k_clean.jpg", [rect_shape("car", [199, 149, 302, 242])])
    make_image(d / "m_missing.jpg", obj=(100, 100, 180, 180))
    write_sidecar(d / "m_missing.jpg", [rect_shape("car", [400, 300, 470, 360])])
    make_image(d / "z_zero.jpg", obj=(260, 200, 380, 300), color=(40, 200, 60))
    tasks = root / "tasks.csv"
    tasks.write_text("image,label\nz_zero.jpg,truck\n", encoding="utf-8")
    return {"frames": d, "tasks": tasks}


class TestRuleParityWithV10(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v10 = load_module(V10_SCRIPTS / "triage_rule.py", "v10_triage_rule_for_v5")
        cls.cfg = {k: cls.v10.FROZEN[k] for k in ("t_keep", "t_low", "ambiguous_to_review", "tau")}

    def test_thresholds_match_the_frozen_v10_rule(self):
        self.assertEqual((s3.T_KEEP, s3.T_LOW, s3.TAU), (self.cfg["t_keep"], self.cfg["t_low"], self.cfg["tau"]))
        self.assertTrue(self.cfg["ambiguous_to_review"])

    def test_random_cases_match_v10(self):
        rng = random.Random(11)
        for _ in range(500):
            coarse = [rng.uniform(0, 300), rng.uniform(0, 300)]
            coarse += [coarse[0] + rng.uniform(20, 200), coarse[1] + rng.uniform(20, 200)]
            inst = []
            for _ in range(rng.randint(0, 4)):
                x, y = coarse[0] + rng.uniform(-80, 80), coarse[1] + rng.uniform(-80, 80)
                inst.append({"box": [x, y, x + rng.uniform(10, 220), y + rng.uniform(10, 220)], "score": round(rng.uniform(0, 1), 3)})
            d5, b5, _ = s3.decide_refine(inst, coarse)
            d10, b10 = self.v10.decide(inst, coarse, **self.cfg)
            self.assertEqual((d5, b5), (d10, b10))

    @unittest.skipUnless((V10_RESULTS / "sam3_outputs_fresh1.json").is_file(), "v10 results not present")
    def test_real_fresh1_outputs_give_the_v10_decisions(self):
        items = json.loads((V10_RESULTS / "sam3_outputs_fresh1.json").read_text(encoding="utf-8"))["items"]
        with (V10_RESULTS / "confirm_fresh1.csv").open(encoding="utf-8-sig") as f:
            want = {r["image"]: r["decision"] for r in csv.DictReader(f)}
        got = {it["image"]: s3.decide_refine(it["instances"], it["coarse"])[0] for it in items}
        self.assertEqual(len(got), 181)
        self.assertEqual(got, want)

    def test_zero_box_rule(self):
        one = [{"box": [1, 1, 50, 50], "score": 0.9}, {"box": [5, 5, 9, 9], "score": 0.2}]
        self.assertEqual(s3.decide_zero_box(one)[:2], ("FOUND", [1, 1, 50, 50]))
        two = one + [{"box": [60, 60, 90, 90], "score": 0.7}]
        d, box, info = s3.decide_zero_box(two)
        self.assertEqual((d, box, info["review_reason"]), ("REVIEW", [1, 1, 50, 50], "sam3_ambiguous"))
        self.assertEqual(s3.decide_zero_box([{"box": [1, 1, 5, 5], "score": 0.3}])[:2], ("REVIEW", None))

    def test_env_dir_or_python(self):
        self.assertEqual(s3.Sam3Runner.from_env_dir(sys.executable).python_exe, sys.executable)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                s3.Sam3Runner.from_env_dir(td)


class TestSam3Stage(unittest.TestCase):
    def test_keep_replace_review_and_zero_box_through_engine(self):
        with tempfile.TemporaryDirectory() as td, FakeSam3():
            ds = sam3_dataset(Path(td))
            cfg = RunConfig(workdir=Path(td) / "run", inputs=[str(ds["frames"])], tasks_csv=str(ds["tasks"]),
                            triage=TriageConfig(audit_rate=0.0), geometry="sam3", sam3_env=sys.executable)
            with Pipeline(cfg, pv.MockProvider(), log=lambda *a: None) as pipe:
                pipe.ingest()
                counts = pipe.sam3_stage(s3.Sam3Runner(sys.executable, "fake"))
                pipe.finalize()
                rows = {r["box_id"].split("/")[-1]: dict(r) for r in pipe.conn.execute("SELECT * FROM boxes")}
        self.assertEqual(counts, {"REPLACE": 1, "KEEP": 1, "REVIEW": 1, "FOUND": 1})
        a, k, m, z = rows["a_loose.jpg#0"], rows["k_clean.jpg#0"], rows["m_missing.jpg#0"], rows["z_zero.jpg#zb:truck"]
        self.assertEqual(json.loads(a["final_bbox_json"]), [200.0, 150.0, 301.0, 241.0])   # SAM 3 box
        self.assertEqual(json.loads(k["final_bbox_json"]), [199.0, 149.0, 302.0, 242.0])   # original kept
        self.assertEqual(json.loads(m["final_bbox_json"]), [400.0, 300.0, 470.0, 360.0])   # original, to review
        self.assertEqual(json.loads(z["final_bbox_json"]), [260.0, 200.0, 381.0, 301.0])
        self.assertEqual((a["needs_review"], k["needs_review"], m["needs_review"], z["needs_review"]), (0, 0, 1, 0))
        self.assertEqual(json.loads(m["review_reasons_json"]), ["sam3_not_found"])
        self.assertEqual(json.loads(a["sam_json"])["decision"], "REPLACE")
        for r in (a, k, m, z):
            self.assertEqual(r["r2_action"], "skipped(sam3)")
            self.assertNotIn("sam_disagree", r["review_reasons_json"])
            self.assertNotIn("large_change", r["review_reasons_json"])


class TestCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.aqe = load_module(V5_ROOT / "aqe.py", "aqe_cli_for_sam3")

    def test_run_exports_and_lists_only_the_review_box(self):
        with tempfile.TemporaryDirectory() as td, FakeSam3():
            ds = sam3_dataset(Path(td))
            wd = Path(td) / "run"
            rc = self.aqe.main(["run", "--input", str(ds["frames"]), "--tasks", str(ds["tasks"]), "--workdir", str(wd),
                                "--geometry", "sam3", "--sam3-env", sys.executable, "--audit-rate", "0"])
            self.assertEqual(rc, 0)
            exported = sorted(p.name for p in (wd / "export").rglob("*.json"))
            with (wd / "export" / "review_queue.csv").open(encoding="utf-8-sig") as f:
                queue = list(csv.DictReader(f))
            conn = sqlite3.connect(wd / "run.sqlite")
            cfg = json.loads(conn.execute("SELECT value FROM meta WHERE key = 'config'").fetchone()[0])
            conn.close()
        self.assertTrue(any(n.startswith("a_loose") for n in exported), exported)
        self.assertEqual(len(queue), 1)
        self.assertIn("m_missing", json.dumps(queue[0], ensure_ascii=False))
        self.assertEqual(cfg["geometry"], "sam3")

    def test_usage_errors(self):
        with tempfile.TemporaryDirectory() as td:
            ds = sam3_dataset(Path(td))
            base = ["run", "--input", str(ds["frames"]), "--workdir", str(Path(td) / "w1"), "--geometry", "sam3"]
            self.assertEqual(self.aqe.main(base), 2)                                     # no --sam3-env
            self.assertEqual(self.aqe.main(base[:4] + [str(Path(td) / "w2"), "--geometry", "sam3",
                                                       "--sam3-env", sys.executable, "--sam-env", td]), 2)


class Interrupt(BaseException):
    """Stands in for Ctrl+C / a killed process (not an Exception, so the engine does not swallow it)."""


class InterruptAfter(pv.BaseProvider):
    name = "interrupting"

    def __init__(self, ok_calls: int):
        super().__init__("interrupting-v1")
        self.ok_calls = ok_calls
        self.calls = 0

    def complete(self, prompt, image_bytes, stage="", mime="image/jpeg"):
        self.calls += 1
        if self.calls > self.ok_calls:
            raise Interrupt()
        return pv.ProviderResult(text=json.dumps(stage_answer(prompt)))


class TestCommitPerCall(unittest.TestCase):
    def test_answers_finished_before_an_interruption_are_kept(self):
        with tempfile.TemporaryDirectory() as td:
            ds = build_dataset(Path(td))
            cfg = RunConfig(workdir=Path(td) / "run", inputs=[str(ds["frames"])], tasks_csv=str(ds["tasks"]),
                            workers=1, triage=TriageConfig(audit_rate=0.0))
            with self.assertRaises(Interrupt):
                with Pipeline(cfg, InterruptAfter(2), log=lambda *a: None) as pipe:
                    pipe.ingest()
                    pipe.advance()
            conn = sqlite3.connect(Path(td) / "run" / "run.sqlite")
            done = conn.execute("SELECT COUNT(*) FROM vlm_calls WHERE status = 'done'").fetchone()[0]
            conn.close()
        self.assertEqual(done, 2)


if __name__ == "__main__":
    unittest.main()
