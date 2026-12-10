"""Pre-registered selection rule for v9 (see ../PREREG.md); pure Python so it can be unit-tested."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v8_local_vlm" / "scripts"))
from lvlm_common import iou  # noqa: E402

TAU = 0.5          # PREREG: keep SAM 3 instances with score >= 0.5
AMBIG_IOU = 0.3    # descriptive: an item is "ambiguous" when >= 2 kept instances overlap the coarse box this much


def kept(instances, tau: float = TAU):
    return [i for i in instances if i["score"] >= tau]


def select(instances, coarse, tau: float = TAU):
    """Refine item (coarse box given): the kept instance with the highest IoU with the coarse box; None when no kept
    instance overlaps it at all (the caller then keeps the coarse box). Zero-box item (coarse None): the kept
    instance with the highest score, or None when nothing is kept (target not found)."""
    cands = kept(instances, tau)
    if not cands:
        return None
    if coarse is None:
        return max(cands, key=lambda i: i["score"])
    best = max(cands, key=lambda i: (iou(i["box"], coarse), i["score"]))
    return best if iou(best["box"], coarse) > 0 else None


def final_box(instances, coarse, tau: float = TAU):
    """Box the v9 method outputs: the selected instance, else the coarse box (refine) / None (zero-box)."""
    s = select(instances, coarse, tau)
    return s["box"] if s else (list(coarse) if coarse is not None else None)


def ambiguous(instances, coarse, tau: float = TAU) -> bool:
    if coarse is None:
        return len(kept(instances, tau)) >= 2
    return sum(iou(i["box"], coarse) >= AMBIG_IOU for i in kept(instances, tau)) >= 2
