"""Round 5 (tiny targets): local zoom window for SAM, pure numpy (testable without torch).

SAM 2.1 resizes every input to 1024 x 1024, so on a 1920 x 1080 frame a 20 px drone becomes ~10 px and the
256 x 256 low-res mask covers ~7.5 original pixels per cell. Cropping a square window around the prompt box
lets SAM see the target 5-15x larger. The window is shifted (never shrunk) to stay inside the image.
"""

from __future__ import annotations


def zoom_window(box, img_w: int, img_h: int, k: float = 5.0, min_side: int = 64) -> list[int]:
    """Square window [x0, y0, x1, y1] (integer px, x1/y1 exclusive) centred on ``box``.

    side = max(k * long side of the box, min_side), capped by the image's short side.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    side = max(k * max(x2 - x1, y2 - y1), float(min_side))
    side = int(round(min(side, img_w, img_h)))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    left = int(round(cx - side / 2.0))
    top = int(round(cy - side / 2.0))
    left = min(max(0, left), img_w - side)
    top = min(max(0, top), img_h - side)
    return [left, top, left + side, top + side]


def to_window(box, window) -> list[float]:
    """Full-image box -> window coordinates, clipped to the window."""
    x0, y0, x1, y1 = window
    w, h = x1 - x0, y1 - y0
    return [min(max(float(box[0]) - x0, 0.0), w), min(max(float(box[1]) - y0, 0.0), h),
            min(max(float(box[2]) - x0, 0.0), w), min(max(float(box[3]) - y0, 0.0), h)]


def from_window(box, window) -> list[float] | None:
    if not box:
        return None
    x0, y0 = window[0], window[1]
    return [float(box[0]) + x0, float(box[1]) + y0, float(box[2]) + x0, float(box[3]) + y0]


def touches_border(box_in_window, window, margin: float = 1.0) -> bool:
    """True when the mask box reaches the window edge (the object may continue outside the crop)."""
    if not box_in_window:
        return False
    w, h = window[2] - window[0], window[3] - window[1]
    return (box_in_window[0] <= margin or box_in_window[1] <= margin
            or box_in_window[2] >= w - margin or box_in_window[3] >= h - margin)
