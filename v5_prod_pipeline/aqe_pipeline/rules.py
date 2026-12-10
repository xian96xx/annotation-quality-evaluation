"""L1 deterministic rule screening (v1 semantics, no VLM).

* ``invalid_geometry`` / ``out_of_bounds`` follow `frameguard-case/demo.py::inspect` and
  `frameguard-case/public_geometry.py::geometry`.
* ``large_jump`` follows the same consecutive-center rule; the default threshold is expressed as
  a fraction of image width (0.1875 == the v1 demo's 120 px on a 640 px frame).
* ``tiny_target`` is the v3/v4 measured boundary (short side < 35 px), used as a risk tag.

v2 showed that "no rule alert" does not mean "box is accurate" (rules missed 12/25 defects), so the
pipeline default still sends every valid box to VLM refinement; rules only add tags / P0 routing.
"""

from __future__ import annotations

import math

from .geometry import TINY_SHORT_SIDE_PX, short_side

V1_JUMP_FRACTION = 120.0 / 640.0


def l1_box_flags(box, img_w: int, img_h: int, tiny_px: float = TINY_SHORT_SIDE_PX) -> list[str]:
    """Per-box deterministic checks. ``invalid_geometry`` short-circuits the others."""
    if not (isinstance(box, (list, tuple)) and len(box) == 4):
        return ["invalid_geometry"]
    try:
        x1, y1, x2, y2 = [float(v) for v in box]
    except (TypeError, ValueError):
        return ["invalid_geometry"]
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x1 >= x2 or y1 >= y2:
        return ["invalid_geometry"]
    flags = []
    if x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h:
        flags.append("out_of_bounds")
    if short_side([x1, y1, x2, y2]) < tiny_px:
        flags.append("tiny_target")
    return flags


def inspect_sequence(boxes, width: float, height: float, jump_threshold: float):
    """Exact port of the v1 FrameGuard teaching rule: returns [(frame_index, issue_type), ...]."""
    issues = []
    previous = None
    for frame, box in enumerate(boxes):
        if box is None:
            previous = None
            continue
        x1, y1, x2, y2 = box
        if x1 >= x2 or y1 >= y2:
            issues.append((frame, "invalid_geometry"))
            previous = None
            continue
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
            issues.append((frame, "out_of_bounds"))
            previous = None
            continue
        c = ((x1 + x2) / 2, (y1 + y2) / 2)
        if previous is not None:
            distance = ((c[0] - previous[0]) ** 2 + (c[1] - previous[1]) ** 2) ** 0.5
            if distance > jump_threshold:
                issues.append((frame, "large_jump"))
        previous = c
    return issues


def temporal_jump_flags(track_items, jump_fraction: float = V1_JUMP_FRACTION) -> dict[str, list[str]]:
    """Run the v1 jump rule over one ordered track.

    ``track_items``: list of (item_id, frame_index, box_or_None, img_w, img_h) sorted by frame.
    Returns {item_id: ["large_jump"]} for flagged items only.
    """
    if len(track_items) < 2:
        return {}
    width = float(track_items[0][3])
    height = float(track_items[0][4])
    boxes = [it[2] for it in track_items]
    issues = inspect_sequence(boxes, width, height, jump_threshold=jump_fraction * width)
    out: dict[str, list[str]] = {}
    for frame, kind in issues:
        if kind == "large_jump":
            out.setdefault(track_items[frame][0], []).append("large_jump")
    return out
