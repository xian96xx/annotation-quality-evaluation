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


# Round 2, frozen 2026-12-11 after development on the old exam + fresh1, before fresh2 was generated:
# a REPLACE becomes REVIEW when SAM 2.1, prompted with the SAM 3 box grown 25 % per side, disagrees with it.
FROZEN_R2 = {**FROZEN, "cross": "box125", "t_cross": 0.55}


def cross_agreement(cross_rec, name: str = "box125"):
    """IoU between the SAM 2.1 box (03_sam2_crosscheck.py record) and the SAM 3 box; None if unavailable."""
    if not cross_rec or cross_rec.get("sam3_box") is None:
        return None
    r = cross_rec.get("results", {}).get(name)
    if not r or not r.get("sam_box"):
        return None
    return iou(r["sam_box"], cross_rec["sam3_box"])


def decide_r2(instances, coarse, cross_rec, cfg: dict = None):
    """Round-1 decision, then a REPLACE goes to REVIEW when the SAM 2.1 cross-check is missing or below t_cross."""
    cfg = cfg or FROZEN_R2
    d, box = decide(instances, coarse, t_keep=cfg["t_keep"], t_low=cfg["t_low"],
                    ambiguous_to_review=cfg["ambiguous_to_review"], tau=cfg["tau"])
    if d == "REPLACE":
        c = cross_agreement(cross_rec, cfg["cross"])
        if c is None or c < cfg["t_cross"]:
            return "REVIEW", list(coarse)
    return d, box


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
