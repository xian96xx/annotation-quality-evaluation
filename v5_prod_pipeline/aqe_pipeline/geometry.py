"""Box geometry and 0~100 ruler coordinate protocol.

The crop / mapping / guardrail functions intentionally mirror
`v4_multi_dataset_bench/scripts/01_prepare_multidataset.py` and `02_apply_and_score.py`
so that production runs use exactly the protocol that v3/v4 evaluated.
`tests/test_v5_parity.py` asserts this parity against the v4 code (read-only import).
"""

from __future__ import annotations

import math

EXPAND_FACTOR = 1.6
TINY_SHORT_SIDE_PX = 35.0  # v3/v4 measured lower bound for reliable refinement


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = aa + ab - inter
    return round(inter / denom, 4) if denom > 0 else 0.0


def center(b) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def center_distance(a, b) -> float:
    (ax, ay), (bx, by) = center(a), center(b)
    return round(math.hypot(ax - bx, ay - by), 2)


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def short_side(b) -> float:
    return min(b[2] - b[0], b[3] - b[1])


def point_in_box(pt, b) -> bool:
    return b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]


def is_finite_box(b) -> bool:
    return (
        isinstance(b, (list, tuple))
        and len(b) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in b)
    )


def clamp_xyxy(b, img_w: int, img_h: int) -> list[float]:
    x1 = max(0.0, min(float(img_w - 1), float(b[0])))
    y1 = max(0.0, min(float(img_h - 1), float(b[1])))
    x2 = max(x1 + 1.0, min(float(img_w), float(b[2])))
    y2 = max(y1 + 1.0, min(float(img_h), float(b[3])))
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def size_bucket(b) -> str:
    s = short_side(b)
    if s < 35:
        return "<35px"
    if s < 60:
        return "35-60px"
    if s < 120:
        return "60-120px"
    return ">=120px"


def compute_square_crop(bbox, img_w: int, img_h: int, factor: float = EXPAND_FACTOR) -> list[int]:
    """Square 1.6x crop around the box center, clamped inside the image (v4 protocol)."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = min(float(min(img_w, img_h)), max(bw, bh) * factor)
    side = max(side, min(32.0, float(min(img_w, img_h))))
    left = max(0.0, min(cx - side / 2.0, img_w - side))
    top = max(0.0, min(cy - side / 2.0, img_h - side))
    ix1, iy1 = int(round(left)), int(round(top))
    ix2 = min(img_w, ix1 + int(round(side)))
    iy2 = min(img_h, iy1 + int(round(side)))
    return [ix1, iy1, ix2, iy2]


def bbox_px_to_100(bbox, crop_box) -> list[float]:
    cx1, cy1, cx2, cy2 = [float(v) for v in crop_box]
    cw, ch = max(1.0, cx2 - cx1), max(1.0, cy2 - cy1)
    return [
        round((bbox[0] - cx1) / cw * 100.0, 2),
        round((bbox[1] - cy1) / ch * 100.0, 2),
        round((bbox[2] - cx1) / cw * 100.0, 2),
        round((bbox[3] - cy1) / ch * 100.0, 2),
    ]


def bbox_100_to_px(box_100, crop_box, img_w: int, img_h: int) -> list[float]:
    cx1, cy1, cx2, cy2 = [float(v) for v in crop_box]
    cw, ch = max(1.0, cx2 - cx1), max(1.0, cy2 - cy1)
    x1 = max(0.0, min(float(img_w), cx1 + float(box_100[0]) / 100.0 * cw))
    y1 = max(0.0, min(float(img_h), cy1 + float(box_100[1]) / 100.0 * ch))
    x2 = max(0.0, min(float(img_w), cx1 + float(box_100[2]) / 100.0 * cw))
    y2 = max(0.0, min(float(img_h), cy1 + float(box_100[3]) / 100.0 * ch))
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def validate_ruler_box(vals) -> list[float] | None:
    """Return the four ruler values as floats when they form a legal 0~100 box, else None."""
    if not (isinstance(vals, (list, tuple)) and len(vals) == 4):
        return None
    try:
        out = [float(v) for v in vals]
    except (TypeError, ValueError):
        return None
    if any(isinstance(v, bool) for v in vals) or not all(math.isfinite(v) for v in out):
        return None
    if not (0.0 <= out[0] < out[2] <= 100.0 and 0.0 <= out[1] < out[3] <= 100.0):
        return None
    return out


def validate_and_map_box(box_100, crop_box, img_w: int, img_h: int, fallback_bbox, min_px: float = 6.0):
    """Validate 0..100 coordinates and back-project to pixels with v3/v4 safety guardrails.

    Returns (bbox_px, note). On any violation the fallback box is returned and the note starts
    with ``guardrail_fallback:`` so triage can route the case to a human.
    """
    if not (isinstance(box_100, (list, tuple)) and len(box_100) == 4):
        return list(fallback_bbox), "guardrail_fallback:invalid_box_format"
    try:
        vals = [float(v) for v in box_100]
    except (TypeError, ValueError):
        return list(fallback_bbox), "guardrail_fallback:non_numeric"
    if not all(math.isfinite(v) for v in vals):
        return list(fallback_bbox), "guardrail_fallback:non_finite"
    x1, y1, x2, y2 = vals
    if not (0.0 <= x1 < x2 <= 100.0 and 0.0 <= y1 < y2 <= 100.0):
        return list(fallback_bbox), f"guardrail_fallback:out_of_ruler_range({vals})"

    mapped = bbox_100_to_px(vals, crop_box, img_w, img_h)
    bw, bh = mapped[2] - mapped[0], mapped[3] - mapped[1]
    if bw < min_px or bh < min_px:
        return list(fallback_bbox), f"guardrail_fallback:collapsed_box({bw:.1f}x{bh:.1f}px)"

    fb_area = max(1.0, (fallback_bbox[2] - fallback_bbox[0]) * (fallback_bbox[3] - fallback_bbox[1]))
    ratio = (bw * bh) / fb_area
    if ratio < 0.12 or ratio > 5.0:
        return list(fallback_bbox), f"guardrail_fallback:extreme_area_ratio({ratio:.2f}x)"
    return mapped, "ok"


def validate_box_1000(vals) -> list[float] | None:
    """Qwen native ``bbox_2d`` [x1, y1, x2, y2] on 0..1000 -> the same box on the 0..100 ruler scale (/ 10), or None.

    The result feeds ``validate_and_map_box`` / ``bbox_100_to_px`` unchanged, so the native protocol keeps the
    v3/v4 back-projection and guardrails; only the coordinate scale the model answers in differs (v8 Track D).
    """
    if not (isinstance(vals, (list, tuple)) and len(vals) == 4):
        return None
    if any(isinstance(v, bool) for v in vals):
        return None
    try:
        raw = [float(v) for v in vals]
    except (TypeError, ValueError):
        return None
    return validate_ruler_box([v / 10.0 for v in raw])
