"""GTS-inspired circular-ERP kinematics and L1 suspicion flags (kept out of blind VLM prompts)."""

from __future__ import annotations

import math
from typing import Any

from .dataset import FrameAnnotation, index_sequence
from .erp_geometry import ErpBox, erp_center_angles


def circular_dx(x_prev: float, x_curr: float, width: int) -> float:
    """Shortest signed horizontal displacement on the ``[-W/2, W/2]`` ERP circle."""
    w = float(width)
    return ((float(x_curr) - float(x_prev) + w / 2.0) % w) - w / 2.0


def _pick_target_box(frame: FrameAnnotation, track_id: Any = None) -> ErpBox | None:
    if frame.is_empty:
        return None
    if track_id is not None:
        for t in frame.targets:
            if t.get("track_id") == track_id:
                return t["box"]
    return frame.targets[0]["box"]


def compute_track_kinematics(
    frames: list[FrameAnnotation],
    target_idx: int,
    history_offsets: tuple[int, ...] = (-8, -6, -4, -2),
) -> dict[str, Any]:
    """Compute circular-ERP trajectory kinematics and L1 rule suspicion flags for ``target_idx``."""
    by_idx = index_sequence(frames)
    curr = by_idx.get(target_idx)
    if curr is None:
        raise KeyError(f"Frame {target_idx} not found in sequence")

    curr_target = curr.primary_target
    track_id = curr_target.get("track_id") if curr_target else None
    curr_box = curr_target["box"] if curr_target else None

    sample_indices = [target_idx + off for off in sorted(history_offsets)] + [target_idx]
    points: list[dict[str, Any]] = []
    for idx in sample_indices:
        fr = by_idx.get(idx)
        box = _pick_target_box(fr, track_id) if fr is not None else None
        if box is not None and fr is not None:
            points.append(
                {
                    "frame_index": idx,
                    "cx": box.cx,
                    "cy": box.cy,
                    "w": box.w,
                    "h": box.h,
                    "area": box.area,
                    "width": box.width,
                    "height": box.height,
                    "wrapped": box.wrapped,
                }
            )

    steps: list[dict[str, Any]] = []
    speeds: list[float] = []
    cos_sims: list[float] = []
    for i in range(1, len(points)):
        p0, p1 = points[i - 1], points[i]
        dt = max(1, p1["frame_index"] - p0["frame_index"])
        dx = circular_dx(p0["cx"], p1["cx"], p1["width"])
        dy = p1["cy"] - p0["cy"]
        dist = math.hypot(dx, dy)
        speed = dist / float(dt)
        vx, vy = dx / float(dt), dy / float(dt)
        steps.append(
            {
                "from_frame": p0["frame_index"],
                "to_frame": p1["frame_index"],
                "dx": round(dx, 2),
                "dy": round(dy, 2),
                "speed_px_per_frame": round(speed, 3),
                "vx": vx,
                "vy": vy,
            }
        )
        speeds.append(speed)
        if len(steps) >= 2:
            prev_s = steps[-2]
            n1 = math.hypot(prev_s["vx"], prev_s["vy"])
            n2 = math.hypot(vx, vy)
            if n1 > 0.25 and n2 > 0.25:
                cos_sim = (prev_s["vx"] * vx + prev_s["vy"] * vy) / (n1 * n2)
                cos_sims.append(cos_sim)

    area_ratio: float | None = None
    if len(points) >= 2 and points[-2]["area"] > 0:
        area_ratio = points[-1]["area"] / points[-2]["area"]

    anchor_dist: float | None = None
    if curr_box is not None and curr.manual_anchor_frame is not None:
        anc = by_idx.get(curr.manual_anchor_frame)
        anc_box = _pick_target_box(anc, track_id) if anc is not None else None
        if anc_box is not None:
            adx = circular_dx(anc_box.cx, curr_box.cx, curr_box.width)
            ady = curr_box.cy - anc_box.cy
            anchor_dist = math.hypot(adx, ady)

    flags: list[str] = []
    score = curr.tracker_score
    if not curr.is_manual and score is not None and score < 0.5:
        flags.append("low_tracker_score")

    if len(speeds) >= 2:
        prev_med = sorted(speeds[:-1])[len(speeds[:-1]) // 2]
        if speeds[-1] > max(15.0, prev_med * 3.5):
            flags.append("sudden_jump")

    if cos_sims and min(cos_sims) < -0.35:
        flags.append("direction_reversal")

    if area_ratio is not None and (area_ratio < 0.4 or area_ratio > 2.5):
        flags.append("area_collapse")

    if curr.is_empty:
        had_prior = any(
            (by_idx.get(target_idx - d) is not None and not by_idx[target_idx - d].is_empty)
            for d in range(1, 6)
        )
        if had_prior:
            flags.append("empty_after_present")

    elevation_deg: float | None = None
    seam_crossing = False
    if curr_box is not None:
        _, elevation_deg = erp_center_angles(curr_box)
        if abs(elevation_deg) >= 30.0:
            flags.append("high_elevation")
        seam_crossing = curr_box.wrapped or curr_box.x1 <= 16.0 or curr_box.x2 >= curr_box.width - 16.0
        if seam_crossing:
            flags.append("seam_crossing")

    return {
        "frame_index": target_idx,
        "points_count": len(points),
        "steps": [{k: v for k, v in s.items() if k not in ("vx", "vy")} for s in steps],
        "max_speed_px_per_frame": round(max(speeds), 3) if speeds else 0.0,
        "min_direction_cosine": round(min(cos_sims), 3) if cos_sims else None,
        "area_ratio_prev": round(area_ratio, 3) if area_ratio is not None else None,
        "distance_from_anchor_px": round(anchor_dist, 2) if anchor_dist is not None else None,
        "elevation_deg": round(elevation_deg, 2) if elevation_deg is not None else None,
        "seam_crossing": seam_crossing,
        "flags": flags,
    }
