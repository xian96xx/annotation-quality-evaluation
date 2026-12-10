"""v7 round-5 rule A1 in v5: keyframe calibration of tiny snapped boxes.

The fake SAM worker (AQE_SAM_FAKE=1, shrinks every prompt by 2 px per side) runs through the real subprocess
protocol, so no torch / sam2 is needed. Parity with the v7 research helpers is checked on random boxes.
"""

import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

from v5_test_helpers import REPO_ROOT, load_module, make_image, rect_shape, write_sidecar

from aqe_pipeline import providers as pv
from aqe_pipeline import sam_snap
from aqe_pipeline.engine import Pipeline, RunConfig
from aqe_pipeline.triage import TriageConfig

# R1 answer that turns a 60 x 34 px rough box into a ~58 x 29 px (tiny) box
TINY_R1 = {"target_recognized": True, "edge_readings": "synthetic", "action": "refine",
           "refined_box_100": [20, 35, 80, 65], "confidence": "high", "reason": "synthetic tiny refine"}


class TinyScripted(pv.BaseProvider):
    name = "scripted"

    def __init__(self):
        super().__init__("scripted-tiny-v1")

    def complete(self, prompt, image_bytes, stage="", mime="image/jpeg"):
        return pv.ProviderResult(text=json.dumps(TINY_R1))


def build_sequence(root: Path) -> Path:
    """31 frames; human keyframes (aqe_skip) at frames 0 and 30, a rough drone box at frame 5."""
    d = root / "seq"
    for i in range(31):
        make_image(d / f"f{i:03d}.jpg", obj=(150, 160, 210, 190))
    write_sidecar(d / "f000.jpg", [rect_shape("drone", [150, 160, 210, 172], flags={"aqe_skip": True})])
    write_sidecar(d / "f005.jpg", [rect_shape("drone", [145, 155, 205, 189])])
    write_sidecar(d / "f030.jpg", [rect_shape("drone", [140, 150, 230, 200], flags={"aqe_skip": True})])  # 25 frames away
    return d


def run(td: Path, sequence: bool, calib: bool):
    frames = build_sequence(td)
    env_dir = td / "sam_env"
    env_dir.mkdir(exist_ok=True)
    (env_dir / "env_manifest.json").write_text(json.dumps({"python": sys.executable, "checkpoint": "fake"}), encoding="utf-8")
    cfg = RunConfig(workdir=td / f"run_{int(sequence)}{int(calib)}", inputs=[str(frames)], sequence=sequence,
                    triage=TriageConfig(audit_rate=0.0), sam_env=str(env_dir), sam_keyframe_calib=calib)
    old = os.environ.get("AQE_SAM_FAKE")
    os.environ["AQE_SAM_FAKE"] = "1"
    try:
        with Pipeline(cfg, TinyScripted(), log=lambda *a: None) as pipe:
            pipe.ingest()
            pipe.advance()
            stats = pipe.sam_stage(sam_snap.SamSnapper.from_env_dir(str(env_dir)))
            pipe.finalize()
            rows = {r["box_id"]: dict(r) for r in pipe.conn.execute("SELECT * FROM boxes")}
    finally:
        if old is None:
            os.environ.pop("AQE_SAM_FAKE", None)
        else:
            os.environ["AQE_SAM_FAKE"] = old
    return stats, rows


class TestKeyframeCalibration(unittest.TestCase):
    def test_tiny_snapped_box_takes_the_nearest_keyframe_offsets(self):
        with tempfile.TemporaryDirectory() as td:
            stats, rows = run(Path(td), sequence=True, calib=True)
        b = rows["in0/f005.jpg#0"]
        vlm = json.loads(b["vlm_bbox_json"])
        self.assertLess(min(vlm[2] - vlm[0], vlm[3] - vlm[1]), 35)            # the R1 box is tiny
        snapped = [vlm[0] + 2, vlm[1] + 2, vlm[2] - 2, vlm[3] - 2]           # fake SAM
        w, h = snapped[2] - snapped[0], snapped[3] - snapped[1]
        # keyframe f000: human 60 x 12, fake SAM 56 x 8 -> +2/56 of the width, +2/8 of the height per side
        expected = [snapped[0] - 2 / 56 * w, snapped[1] - 2 / 8 * h, snapped[2] + 2 / 56 * w, snapped[3] + 2 / 8 * h]
        final = json.loads(b["final_bbox_json"])
        for got, exp in zip(final, expected):
            self.assertAlmostEqual(got, exp, delta=0.051)                    # v5 stores boxes at 0.1 px
        self.assertGreaterEqual(min(final[2] - final[0], final[3] - final[1]), 35)  # calibrated box is no longer tiny
        sam = json.loads(b["sam_json"])
        self.assertEqual(sam["keyframe_calib"]["keyframes"], ["in0/f000.jpg#0"])  # f030 is 25 frames away
        self.assertEqual(sam["keyframe_calib"]["sam_box_before"], snapped)
        self.assertEqual(stats["keyframe_calibrated"], 1)
        self.assertIn("tiny_target", json.loads(b["review_reasons_json"]))       # calibration never lifts it out of review
        self.assertEqual(rows["in0/f000.jpg#0"]["sam_json"], "")                 # keyframes stay untouched
        self.assertEqual(json.loads(rows["in0/f000.jpg#0"]["final_bbox_json"]), [150, 160, 210, 172])

    def test_off_by_default_and_never_without_a_sequence(self):
        for sequence, calib in ((True, False), (False, True)):
            with tempfile.TemporaryDirectory() as td:
                stats, rows = run(Path(td), sequence=sequence, calib=calib)
            b = rows["in0/f005.jpg#0"]
            vlm = json.loads(b["vlm_bbox_json"])
            self.assertEqual(json.loads(b["final_bbox_json"]), [vlm[0] + 2, vlm[1] + 2, vlm[2] - 2, vlm[3] - 2])
            self.assertNotIn("keyframe_calib", json.loads(b["sam_json"]))
            self.assertEqual(stats["keyframe_calibrated"], 0)


class TestParityWithV7(unittest.TestCase):
    def test_offsets_match_v7_temporal_helpers(self):
        v7 = load_module(REPO_ROOT / "v7_sam_refine" / "sam_refine" / "temporal.py", "v7_temporal_for_v5")
        rng = random.Random(5)
        for _ in range(50):
            sam = [rng.uniform(0, 500), rng.uniform(0, 400)]
            sam += [sam[0] + rng.uniform(5, 60), sam[1] + rng.uniform(5, 40)]
            human = [v + rng.uniform(-4, 4) for v in sam]
            self.assertEqual(sam_snap.keyframe_offsets(human, sam), v7.side_offsets(human, sam))
            box = [v + rng.uniform(-30, 30) for v in sam]
            box[2], box[3] = max(box[2], box[0] + 3), max(box[3], box[1] + 3)
            o = v7.side_offsets(human, sam)
            self.assertEqual(sam_snap.apply_keyframe_offsets(box, o), v7.apply_offsets(box, o))


if __name__ == "__main__":
    unittest.main()
