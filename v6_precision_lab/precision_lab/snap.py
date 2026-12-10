"""Deterministic CV helpers: GrabCut snapping and per-edge bias calibration (no model, no API)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from aqe_pipeline import geometry as geo


def grabcut_snap(orig_rgb: Image.Image, box, margin: float = 0.10, iters: int = 5, max_side: int = 420):
    """GrabCut initialised with the box expanded by ``margin``; returns the bbox of the largest
    foreground component (pixels) or None. Works on a local window, downscaled for speed."""
    import cv2

    W, H = orig_rgb.size
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    rx1, ry1 = max(0.0, x1 - margin * bw), max(0.0, y1 - margin * bh)
    rx2, ry2 = min(float(W), x2 + margin * bw), min(float(H), y2 + margin * bh)
    wx1, wy1 = int(max(0, rx1 - 0.5 * bw)), int(max(0, ry1 - 0.5 * bh))
    wx2, wy2 = int(min(W, rx2 + 0.5 * bw)), int(min(H, ry2 + 0.5 * bh))
    sub = np.asarray(orig_rgb.crop((wx1, wy1, wx2, wy2)))
    s = min(1.0, max_side / max(sub.shape[:2]))
    if s < 1.0:
        sub = cv2.resize(sub, (max(8, int(sub.shape[1] * s)), max(8, int(sub.shape[0] * s))), interpolation=cv2.INTER_AREA)
    rect = (int((rx1 - wx1) * s), int((ry1 - wy1) * s), max(2, int((rx2 - rx1) * s)), max(2, int((ry2 - ry1) * s)))
    if rect[0] + rect[2] >= sub.shape[1] or rect[1] + rect[3] >= sub.shape[0]:
        rect = (rect[0], rect[1], min(rect[2], sub.shape[1] - rect[0] - 1), min(rect[3], sub.shape[0] - rect[1] - 1))
    if rect[2] < 2 or rect[3] < 2:
        return None
    mask = np.zeros(sub.shape[:2], np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(sub, cv2.COLOR_RGB2BGR), mask, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[k, 0], stats[k, 1], stats[k, 2], stats[k, 3]
    return [round(wx1 + x / s, 1), round(wy1 + y / s, 1), round(wx1 + (x + w) / s, 1), round(wy1 + (y + h) / s, 1)]


def accept_snap(box, snapped, max_move: float = 0.08, min_iou: float = 0.80):
    """Accept the CV box only when every edge moves <= max_move of the box size (pre-registered 8%)."""
    if not snapped:
        return list(box), False
    bw, bh = box[2] - box[0], box[3] - box[1]
    moves = [abs(snapped[0] - box[0]) / bw, abs(snapped[2] - box[2]) / bw,
             abs(snapped[1] - box[1]) / bh, abs(snapped[3] - box[3]) / bh]
    if max(moves) <= max_move and geo.box_iou(box, snapped) >= min_iou:
        return list(snapped), True
    return list(box), False


def apply_bias(box, bias: dict):
    """Shrink (positive values) each edge by bias * own box size; bias measured as 'AI too loose'."""
    w, h = box[2] - box[0], box[3] - box[1]
    return [round(box[0] + bias["left"] * w, 1), round(box[1] + bias["top"] * h, 1),
            round(box[2] - bias["right"] * w, 1), round(box[3] - bias["bottom"] * h, 1)]
