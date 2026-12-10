"""Optional SAM stage (v7 rule E1): parity with v7 post-processing, E1 routing with a fake worker, DB migration.

The fake worker (AQE_SAM_FAKE=1) runs through the real subprocess protocol with the current interpreter,
so no torch / sam2 is needed here; the real SAM path is covered by v7_sam_refine's smoke test.
"""

import json
import os
import random
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

from v5_test_helpers import REPO_ROOT, build_dataset, load_module, stage_answer

from aqe_pipeline import providers as pv
from aqe_pipeline import sam_snap, store
from aqe_pipeline.engine import Pipeline, RunConfig
from aqe_pipeline.triage import TriageConfig

try:
    import cv2  # noqa: F401
    import numpy as np
    HAVE_CV2 = True
except ImportError:
    HAVE_CV2 = False


class Scripted(pv.BaseProvider):
    name = "scripted"

    def __init__(self):
        super().__init__("scripted-v1")
        self.stages = []

    def complete(self, prompt, image_bytes, stage="", mime="image/jpeg"):
        self.stages.append(stage)
        return pv.ProviderResult(text=json.dumps(stage_answer(prompt)))


@unittest.skipUnless(HAVE_CV2, "OpenCV / numpy not installed")
class TestParityWithV7(unittest.TestCase):
    def test_mask_to_box_and_guard_match_v7(self):
        sys.path.insert(0, str(REPO_ROOT / "v7_sam_refine"))
        v7 = load_module(REPO_ROOT / "v7_sam_refine" / "sam_refine" / "postprocess.py", "v7_post_for_v5")
        rng = random.Random(3)
        for _ in range(40):
            m = np.zeros((120, 160), bool)
            for _ in range(rng.randint(1, 4)):
                x, y = rng.randint(0, 150), rng.randint(0, 110)
                m[y: y + rng.randint(1, 40), x: x + rng.randint(1, 50)] = True
            self.assertEqual(sam_snap.mask_to_box(m), v7.mask_to_box(m))
            p = [rng.uniform(0, 80), rng.uniform(0, 60), rng.uniform(81, 160), rng.uniform(61, 120)]
            s = [p[0] + rng.uniform(-15, 15), p[1] + rng.uniform(-15, 15), p[2] + rng.uniform(-15, 15), p[3] + rng.uniform(-15, 15)]
            self.assertEqual(sam_snap.guarded(p, s), v7.guarded(p, s))


class TestE1Stage(unittest.TestCase):
    def test_r1_then_sam_snaps_only_refine_boxes_and_skips_r2(self):
        with tempfile.TemporaryDirectory() as td:
            ds = build_dataset(Path(td))
            env_dir = Path(td) / "sam_env"
            env_dir.mkdir()
            (env_dir / "env_manifest.json").write_text(json.dumps({"python": sys.executable, "checkpoint": "fake"}),
                                                        encoding="utf-8")
            cfg = RunConfig(workdir=Path(td) / "run", inputs=[str(ds["frames"])], tasks_csv=str(ds["tasks"]),
                            triage=TriageConfig(audit_rate=0.0), sam_env=str(env_dir))
            prov = Scripted()
            old = os.environ.get("AQE_SAM_FAKE")
            os.environ["AQE_SAM_FAKE"] = "1"
            try:
                with Pipeline(cfg, prov, log=lambda *a: None) as pipe:
                    pipe.ingest()
                    pipe.advance()
                    stats = pipe.sam_stage(sam_snap.SamSnapper.from_env_dir(str(env_dir)))
                    pipe.finalize()
                    rows = {r["box_id"].split("/")[-1]: dict(r) for r in pipe.conn.execute("SELECT * FROM boxes")}
            finally:
                if old is None:
                    os.environ.pop("AQE_SAM_FAKE", None)
                else:
                    os.environ["AQE_SAM_FAKE"] = old
        self.assertNotIn("R2", prov.stages)                     # R2 skipped under E1
        self.assertEqual(sorted(set(prov.stages)), ["R1", "S1"])
        a = rows["a_loose.jpg#0"]
        self.assertEqual(json.loads(a["vlm_bbox_json"]), [183.0, 130.8, 327.0, 265.2])
        self.assertEqual(json.loads(a["final_bbox_json"]), [185.0, 132.8, 325.0, 263.2])  # fake SAM: 2 px inside
        sam = json.loads(a["sam_json"])
        self.assertTrue(sam["eligible"] and sam["accepted"])
        self.assertEqual(a["r2_action"], "skipped(sam)")
        self.assertNotIn("sam_disagree", a["review_reasons_json"])
        self.assertEqual(stats["snapped"], 4)                   # a, b#1, d (refine) + zero-box e
        self.assertEqual(rows["b_keyframe.jpg#0"]["sam_json"], "")  # protected keyframe never touched


class TestMigration(unittest.TestCase):
    def test_old_run_database_gets_new_columns(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "run.sqlite"
            c = sqlite3.connect(db)
            c.execute("CREATE TABLE boxes (box_id TEXT PRIMARY KEY, file_stem TEXT, image_id TEXT, label TEXT,"
                      " mode TEXT, state TEXT)")
            c.commit()
            c.close()
            conn = store.connect(db)
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(boxes)")}
            conn.close()
        self.assertTrue({"vlm_bbox_json", "sam_json"} <= cols)


if __name__ == "__main__":
    unittest.main()
