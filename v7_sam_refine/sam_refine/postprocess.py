"""Pre-registered mask -> box post-processing and the geometric guard (numpy + OpenCV, no torch).

Kept separate from the SAM runner so it can be unit-tested in the base environment.
"""

from __future__ import annotations

import numpy as np

from aqe_pipeline import geometry as geo

MIN_COMPONENT_FRAC = 0.02   # drop connected components smaller than 2% of the mask area
GUARD_MIN_IOU = 0.70        # accept the SAM box only if IoU(SAM box, prompt box) >= 0.70
AUTO_ACCEPT_AGREEMENT = 0.85


def mask_to_box(mask: np.ndarray, min_frac: float = MIN_COMPONENT_FRAC):
    """Bounding box [x1, y1, x2, y2] (x2/y2 exclusive) of the mask after dropping small components.

    Returns (box or None, stats) where stats = {area, kept_components, dropped_components}.
    """
    m = np.asarray(mask).astype(np.uint8)
    total = int(m.sum())
    if total == 0:
        return None, {"area": 0, "kept_components": 0, "dropped_components": 0}
    import cv2

    n, labels, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= min_frac * total]
    if not keep:
        keep = [1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))]
    x1 = min(int(st[k, cv2.CC_STAT_LEFT]) for k in keep)
    y1 = min(int(st[k, cv2.CC_STAT_TOP]) for k in keep)
    x2 = max(int(st[k, cv2.CC_STAT_LEFT] + st[k, cv2.CC_STAT_WIDTH]) for k in keep)
    y2 = max(int(st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT]) for k in keep)
    kept_area = int(sum(st[k, cv2.CC_STAT_AREA] for k in keep))
    return [float(x1), float(y1), float(x2), float(y2)], {
        "area": kept_area, "kept_components": len(keep), "dropped_components": n - 1 - len(keep)}


def guarded(prompt_box, sam_box, min_iou: float = GUARD_MIN_IOU):
    """Return (final_box, accepted, agreement) where agreement = IoU(SAM box, prompt box)."""
    if not sam_box:
        return list(prompt_box), False, 0.0
    agreement = geo.box_iou(sam_box, prompt_box)
    if agreement >= min_iou:
        return list(sam_box), True, agreement
    return list(prompt_box), False, agreement
