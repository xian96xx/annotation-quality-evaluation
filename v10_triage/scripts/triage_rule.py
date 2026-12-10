"""Triage rule on top of the v9 SAM 3 output (pure Python, unit-tested). Uses no ground truth.

decide() returns (decision, box):
  REVIEW   send to a human: no kept candidate overlaps the coarse box; or the agreement a = IoU(selected SAM 3
           box, coarse box) is below t_low; or (optionally) two or more kept candidates overlap the coarse box.
  KEEP     auto-accept the coarse box unchanged: a >= t_keep (SAM 3 and the existing box already agree).
  REPLACE  auto-accept the SAM 3 box.
The thresholds frozen for the confirmation run are in ../PREREG.md (FROZEN below must match it).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v9_sam3_geometry" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v8_local_vlm" / "scripts"))
from lvlm_common import iou  # noqa: E402
from v9_select import AMBIG_IOU, TAU, kept, select  # noqa: E402

# Frozen 2026-12-11 after the development step on the old exam, before the confirmation set was generated.
FROZEN = {"t_keep": 0.85, "t_low": 0.30, "ambiguous_to_review": True, "tau": TAU}


def signals(instances, coarse, tau: float = TAU) -> dict:
    sel = select(instances, coarse, tau)
    return {"found": sel is not None, "box": sel["box"] if sel else None, "score": sel["score"] if sel else 0.0,
            "a": iou(sel["box"], coarse) if sel else 0.0,
            "n_overlap": sum(iou(i["box"], coarse) >= AMBIG_IOU for i in kept(instances, tau))}


def decide(instances, coarse, t_keep: float, t_low: float, ambiguous_to_review: bool, tau: float = TAU):
    s = signals(instances, coarse, tau)
    if not s["found"] or s["a"] < t_low or (ambiguous_to_review and s["n_overlap"] >= 2):
        return "REVIEW", list(coarse)
    if s["a"] >= t_keep:
        return "KEEP", list(coarse)
    return "REPLACE", s["box"]
