"""Round 5 (tiny targets in video): GT-free temporal helpers, pure python (no torch, no numpy needed).

Boxes are [x1, y1, x2, y2] in pixels. "Keyframe" = a frame of the same track whose box a human drew (in the
experiment: the DUT GT of another frame, never the evaluated frame).
"""

from __future__ import annotations

from statistics import median


def wh(b):
    return float(b[2]) - float(b[0]), float(b[3]) - float(b[1])


def side_offsets(human, sam, relative: bool = True) -> list[float]:
    """Per-side offsets [left, top, right, bottom] that move ``sam`` onto ``human`` (positive = outward).

    relative=True expresses them as fractions of the SAM box width/height so they transfer across a small
    change of target size between the keyframe and the evaluated frame.
    """
    o = [float(sam[0]) - float(human[0]), float(sam[1]) - float(human[1]),
         float(human[2]) - float(sam[2]), float(human[3]) - float(sam[3])]
    if not relative:
        return o
    w, h = wh(sam)
    if w <= 0 or h <= 0:
        raise ValueError("degenerate SAM box")
    return [o[0] / w, o[1] / h, o[2] / w, o[3] / h]


def apply_offsets(box, offs, relative: bool = True) -> list[float]:
    w, h = wh(box) if relative else (1.0, 1.0)
    return [float(box[0]) - offs[0] * w, float(box[1]) - offs[1] * h,
            float(box[2]) + offs[2] * w, float(box[3]) + offs[3] * h]


def mean_offsets(offsets: list[list[float]]) -> list[float]:
    return [sum(o[i] for o in offsets) / len(offsets) for i in range(4)]


def size_ratio_ok(box, ref, lo: float = 2 / 3, hi: float = 1.5) -> bool:
    """Width and height of ``box`` both within [lo, hi] x those of ``ref``."""
    (w, h), (rw, rh) = wh(box), wh(ref)
    if min(w, h, rw, rh) <= 0:
        return False
    return lo <= w / rw <= hi and lo <= h / rh <= hi


def median_size_box(center_box, boxes) -> list[float]:
    """Keep the centre of ``center_box``; width/height = median over ``boxes`` (which should include it)."""
    cx, cy = (center_box[0] + center_box[2]) / 2.0, (center_box[1] + center_box[3]) / 2.0
    w = median(wh(b)[0] for b in boxes)
    h = median(wh(b)[1] for b in boxes)
    return [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]


def interp_box(b0, b1, frac: float) -> list[float]:
    """Linear interpolation between two keyframe boxes (frac 0 -> b0, 1 -> b1)."""
    return [float(a) + (float(b) - float(a)) * frac for a, b in zip(b0, b1)]
