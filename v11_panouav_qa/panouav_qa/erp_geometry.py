"""Equirectangular panorama (ERP) geometry, wraparound cropping, and perspective reprojection."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ErpBox:
    """Bounding box in ERP pixel coordinates.

    Convention: ``0 <= x1 < width`` and ``x1 < x2 <= x1 + width``.
    When ``x2 > width`` (``wrapped=True``), the box crosses the ±180° ERP seam.
    """

    x1: float
    y1: float
    x2: float
    y2: float
    width: int
    height: int
    wrapped: bool = False

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def cx_unwrapped(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cx(self) -> float:
        return ((self.x1 + self.x2) / 2.0) % float(self.width)

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


def _points_to_xyxy(points: list[list[float]], width: int, height: int) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    x1 = max(0.0, min(float(width), min(xs)))
    x2 = max(0.0, min(float(width), max(xs)))
    y1 = max(0.0, min(float(height), min(ys)))
    y2 = max(0.0, min(float(height), max(ys)))
    return x1, y1, x2, y2


def merge_labelme_shapes(
    shapes: list[dict[str, Any]],
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """Parse LabelMe rectangle shapes and merge split ``bbox_wraparound`` segments."""
    parsed: list[dict[str, Any]] = []
    wrap_groups: dict[tuple[str, Any], list[dict[str, Any]]] = {}

    for idx, shape in enumerate(shapes):
        points = shape.get("points") or []
        if len(points) < 2:
            continue
        x1, y1, x2, y2 = _points_to_xyxy(points, width, height)
        if x2 <= x1 or y2 <= y1:
            continue
        attrs = shape.get("attributes") or {}
        track_id = attrs.get("track_id", shape.get("group_id"))
        wrap_flag = bool(attrs.get("bbox_wraparound", False))
        item = {
            "label": str(shape.get("label", "drone")),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "score": shape.get("score"),
            "track_id": track_id,
            "group_id": shape.get("group_id"),
            "manual_anchor_frame": attrs.get("manual_anchor_frame"),
            "review_recommended": bool(attrs.get("review_recommended", False)),
            "bbox_wraparound": wrap_flag,
            "order": idx,
        }
        if wrap_flag:
            key = (item["label"], track_id if track_id is not None else "__default__")
            wrap_groups.setdefault(key, []).append(item)
        else:
            parsed.append(item)

    results: list[dict[str, Any]] = []
    for item in parsed:
        box = ErpBox(
            x1=item["x1"],
            y1=item["y1"],
            x2=item["x2"],
            y2=item["y2"],
            width=width,
            height=height,
            wrapped=False,
        )
        results.append({**item, "box": box})

    for _, group in wrap_groups.items():
        if len(group) == 2:
            left_edge = [g for g in group if g["x1"] <= 2.0]
            right_edge = [g for g in group if g["x2"] >= width - 2.0]
            if len(left_edge) == 1 and len(right_edge) == 1:
                r_seg, l_seg = right_edge[0], left_edge[0]
                merged_x1 = r_seg["x1"]
                merged_x2 = float(width) + l_seg["x2"]
                merged_y1 = min(r_seg["y1"], l_seg["y1"])
                merged_y2 = max(r_seg["y2"], l_seg["y2"])
                score = r_seg["score"] if r_seg["score"] is not None else l_seg["score"]
                box = ErpBox(
                    x1=merged_x1,
                    y1=merged_y1,
                    x2=merged_x2,
                    y2=merged_y2,
                    width=width,
                    height=height,
                    wrapped=True,
                )
                results.append(
                    {
                        **r_seg,
                        "x1": merged_x1,
                        "y1": merged_y1,
                        "x2": merged_x2,
                        "y2": merged_y2,
                        "score": score,
                        "review_recommended": r_seg["review_recommended"] or l_seg["review_recommended"],
                        "box": box,
                    }
                )
                continue

        for item in group:
            box = ErpBox(
                x1=item["x1"],
                y1=item["y1"],
                x2=item["x2"],
                y2=item["y2"],
                width=width,
                height=height,
                wrapped=False,
            )
            results.append({**item, "box": box})

    results.sort(key=lambda d: d["order"])
    return results


def erp_center_angles(box: ErpBox) -> tuple[float, float]:
    """Return ``(azimuth_deg, elevation_deg)`` of the box center."""
    azimuth_rad = 2.0 * math.pi * (box.cx / float(box.width)) - math.pi
    elevation_rad = math.pi / 2.0 - math.pi * (box.cy / float(box.height))
    return math.degrees(azimuth_rad), math.degrees(elevation_rad)


def crop_erp_wraparound(
    image: Image.Image,
    box: ErpBox,
    context_scale: float = 2.5,
    min_crop_px: int = 160,
    out_size: int | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Crop a local square window around ``box`` with horizontal ±180° circular wraparound."""
    if not math.isfinite(context_scale) or context_scale < 1.0:
        raise ValueError("context_scale must be finite and >= 1.0")
    rgb = image.convert("RGB")
    width, height = rgb.size

    side = max(int(min_crop_px), int(math.ceil(max(box.w, box.h) * context_scale)))
    crop_w = min(width, side)
    crop_h = min(height, side)

    cx = box.cx
    cy = box.cy
    left = int(math.floor(cx - crop_w / 2.0))
    req_top = int(math.floor(cy - crop_h / 2.0))
    top = max(0, min(req_top, height - crop_h))
    bottom = top + crop_h

    crop_img = Image.new("RGB", (crop_w, crop_h))
    dst_x = 0
    cursor = left
    while dst_x < crop_w:
        src_x = cursor % width
        chunk_w = min(crop_w - dst_x, width - src_x)
        strip = rgb.crop((src_x, top, src_x + chunk_w, bottom))
        crop_img.paste(strip, (dst_x, 0))
        dst_x += chunk_w
        cursor += chunk_w

    crop_cx = left + crop_w / 2.0
    dcx = ((box.cx - crop_cx + width / 2.0) % width) - width / 2.0
    box_cx_in_crop = crop_w / 2.0 + dcx
    bx1 = box_cx_in_crop - box.w / 2.0
    bx2 = box_cx_in_crop + box.w / 2.0
    by1 = box.y1 - float(top)
    by2 = box.y2 - float(top)

    if out_size is not None and (crop_w != out_size or crop_h != out_size):
        scale_x = float(out_size) / float(crop_w)
        scale_y = float(out_size) / float(crop_h)
        out_img = crop_img.resize((out_size, out_size), Image.Resampling.BICUBIC)
        bx1 *= scale_x
        bx2 *= scale_x
        by1 *= scale_y
        by2 *= scale_y
        out_w, out_h = out_size, out_size
    else:
        scale_x = 1.0
        scale_y = 1.0
        out_img = crop_img
        out_w, out_h = crop_w, crop_h

    meta = {
        "mode": "erp_wraparound",
        "left": left,
        "top": top,
        "crop_w": crop_w,
        "crop_h": crop_h,
        "out_w": out_w,
        "out_h": out_h,
        "scale_x": scale_x,
        "scale_y": scale_y,
        "width": width,
        "height": height,
        "box_in_view": (bx1, by1, bx2, by2),
    }
    return out_img, meta


def _tangent_basis(
    center_x: float,
    center_y: float,
    width: int,
    height: int,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    az0 = 2.0 * math.pi * ((center_x % width) + 0.5) / float(width) - math.pi
    el0_raw = math.pi / 2.0 - math.pi * (center_y + 0.5) / float(height)
    max_el = math.radians(88.0)
    el0 = max(-max_el, min(max_el, el0_raw))

    cos_el = math.cos(el0)
    sin_el = math.sin(el0)
    cos_az = math.cos(az0)
    sin_az = math.sin(az0)

    forward = np.array([cos_el * cos_az, cos_el * sin_az, sin_el], dtype=np.float64)
    right = np.array([-sin_az, cos_az, 0.0], dtype=np.float64)
    down = np.array([sin_el * cos_az, sin_el * sin_az, -cos_el], dtype=np.float64)
    return az0, el0, forward, right, down


def reproject_erp_to_perspective(
    image: Image.Image,
    center_x: float,
    center_y: float,
    fov_deg: float,
    out_size: int = 448,
) -> tuple[Image.Image, dict[str, Any]]:
    """Reproject a local ERP region onto a pinhole tangent plane using NumPy bilinear sampling."""
    if not (1.0 <= fov_deg <= 140.0):
        raise ValueError(f"fov_deg out of supported range [1, 140]: {fov_deg}")
    rgb = image.convert("RGB")
    width, height = rgb.size
    arr = np.asarray(rgb, dtype=np.float32)

    az0, el0, forward, right, down = _tangent_basis(center_x, center_y, width, height)
    f_px = float(out_size) / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    half = (float(out_size) - 1.0) / 2.0

    grid = np.arange(out_size, dtype=np.float64)
    px, py = np.meshgrid(grid, grid)
    dx_cam = (px - half) / f_px
    dy_cam = (py - half) / f_px

    rays = (
        forward[None, None, :]
        + dx_cam[..., None] * right[None, None, :]
        + dy_cam[..., None] * down[None, None, :]
    )
    norms = np.linalg.norm(rays, axis=-1, keepdims=True)
    rays = rays / np.maximum(norms, 1e-12)

    az = np.arctan2(rays[..., 1], rays[..., 0])
    el = np.arcsin(np.clip(rays[..., 2], -1.0, 1.0))

    u = ((az + math.pi) / (2.0 * math.pi) * float(width) - 0.5) % float(width)
    v = np.clip((math.pi / 2.0 - el) / math.pi * float(height) - 0.5, 0.0, float(height - 1))

    u0 = np.floor(u).astype(np.int32) % width
    v0 = np.floor(v).astype(np.int32)
    u1 = (u0 + 1) % width
    v1 = np.minimum(v0 + 1, height - 1)

    wu = (u - np.floor(u)).astype(np.float32)[..., None]
    wv = (v - v0.astype(np.float64)).astype(np.float32)[..., None]

    sampled = (
        (1.0 - wu) * (1.0 - wv) * arr[v0, u0]
        + wu * (1.0 - wv) * arr[v0, u1]
        + (1.0 - wu) * wv * arr[v1, u0]
        + wu * wv * arr[v1, u1]
    )
    out_img = Image.fromarray(np.clip(np.rint(sampled), 0, 255).astype(np.uint8), mode="RGB")

    meta = {
        "mode": "perspective",
        "center_x": center_x,
        "center_y": center_y,
        "az0_rad": az0,
        "el0_rad": el0,
        "az0_deg": math.degrees(az0),
        "el0_deg": math.degrees(el0),
        "fov_deg": float(fov_deg),
        "f_px": f_px,
        "half": half,
        "out_size": out_size,
        "out_w": out_size,
        "out_h": out_size,
        "width": width,
        "height": height,
        "forward": forward.tolist(),
        "right": right.tolist(),
        "down": down.tolist(),
    }
    return out_img, meta


def erp_point_to_perspective(
    u: float,
    v: float,
    width: int,
    height: int,
    meta: dict[str, Any],
) -> tuple[float, float] | None:
    """Project an ERP pixel coordinate ``(u, v)`` into perspective crop coordinates."""
    az = 2.0 * math.pi * ((u % float(width)) + 0.5) / float(width) - math.pi
    el = math.pi / 2.0 - math.pi * (v + 0.5) / float(height)
    ray = np.array(
        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
        dtype=np.float64,
    )
    forward = np.asarray(meta["forward"], dtype=np.float64)
    denom = float(np.dot(ray, forward))
    if denom <= 1e-6:
        return None
    right = np.asarray(meta["right"], dtype=np.float64)
    down = np.asarray(meta["down"], dtype=np.float64)
    f_px = float(meta["f_px"])
    half = float(meta["half"])
    px = half + f_px * float(np.dot(ray, right)) / denom
    py = half + f_px * float(np.dot(ray, down)) / denom
    return (px, py)


def perspective_point_to_erp(
    px: float,
    py: float,
    width: int,
    height: int,
    meta: dict[str, Any],
) -> tuple[float, float]:
    """Invert perspective pixel ``(px, py)`` back to ERP pixel coordinate ``(u, v)``."""
    forward = np.asarray(meta["forward"], dtype=np.float64)
    right = np.asarray(meta["right"], dtype=np.float64)
    down = np.asarray(meta["down"], dtype=np.float64)
    f_px = float(meta["f_px"])
    half = float(meta["half"])
    ray = forward + ((px - half) / f_px) * right + ((py - half) / f_px) * down
    ray = ray / max(float(np.linalg.norm(ray)), 1e-12)
    az = math.atan2(float(ray[1]), float(ray[0]))
    el = math.asin(max(-1.0, min(1.0, float(ray[2]))))
    u = ((az + math.pi) / (2.0 * math.pi) * float(width) - 0.5) % float(width)
    v = max(0.0, min(float(height - 1), (math.pi / 2.0 - el) / math.pi * float(height) - 0.5))
    return (u, v)


def project_erp_box_to_perspective(
    box: ErpBox,
    meta: dict[str, Any],
    samples_per_edge: int = 5,
) -> tuple[float, float, float, float]:
    """Project an ERP box into tight bounds in perspective coordinates."""
    pts: list[tuple[float, float]] = []
    for i in range(samples_per_edge):
        t = i / float(max(1, samples_per_edge - 1))
        ux = box.x1 + t * box.w
        vy = box.y1 + t * box.h
        for u, v in ((ux, box.y1), (ux, box.y2), (box.x1, vy), (box.x2, vy)):
            p = erp_point_to_perspective(u, v, box.width, box.height, meta)
            if p is not None:
                pts.append(p)
    if not pts:
        half = float(meta["half"])
        return (half, half, half, half)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def auto_perspective_fov_deg(
    box: ErpBox,
    context_scale: float = 2.5,
    min_fov: float = 12.0,
    max_fov: float = 90.0,
) -> float:
    """Compute a perspective FoV scaled to the target's true spherical angular extent."""
    _, el_deg = erp_center_angles(box)
    cos_el = max(abs(math.cos(math.radians(el_deg))), 0.12)
    ang_w = (box.w / float(box.width)) * (2.0 * math.pi) * cos_el
    ang_h = (box.h / float(box.height)) * math.pi
    fov_deg = math.degrees(max(ang_w, ang_h) * context_scale)
    return max(min_fov, min(max_fov, fov_deg))


def extract_target_view(
    image: Image.Image,
    box: ErpBox,
    *,
    projection: str = "auto",
    elevation_threshold_deg: float = 30.0,
    context_scale: float = 2.5,
    out_size: int = 448,
) -> tuple[Image.Image, tuple[float, float, float, float], dict[str, Any]]:
    """Extract a distortion-aware local view around ``box`` (ERP wraparound or perspective)."""
    _, el_deg = erp_center_angles(box)
    use_persp = projection == "perspective" or (
        projection == "auto" and abs(el_deg) >= elevation_threshold_deg
    )
    if use_persp:
        fov_deg = auto_perspective_fov_deg(box, context_scale=context_scale)
        view_img, meta = reproject_erp_to_perspective(
            image,
            center_x=box.cx,
            center_y=box.cy,
            fov_deg=fov_deg,
            out_size=out_size,
        )
        proj_box = project_erp_box_to_perspective(box, meta)
        meta["box_in_view"] = proj_box
        return view_img, proj_box, meta

    view_img, meta = crop_erp_wraparound(
        image,
        box,
        context_scale=context_scale,
        out_size=out_size,
    )
    return view_img, meta["box_in_view"], meta
