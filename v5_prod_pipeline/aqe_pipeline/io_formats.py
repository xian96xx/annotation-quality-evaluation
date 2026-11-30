"""Input discovery (image dirs / videos / tasks CSV) and X-AnyLabeling (LabelMe-style) JSON I/O.

Safety rules baked in:
* Original images and sidecar JSONs are only ever read; exports go to a separate directory and
  `assert_export_dir_safe` refuses any directory that holds input images.
* Rectangles are written in the 4-point form [[x1,y1],[x2,y1],[x2,y2],[x1,y2]].
* A shape is *protected* (never refined or rewritten) when ``flags.aqe_skip`` is truthy or its
  description contains ``aqe:skip`` -- use this for human keyframes.
"""

from __future__ import annotations

import copy
import csv
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
XANY_VERSION_FALLBACK = "2.4.4"


def natural_key(text: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def discover(paths: list[Path]) -> tuple[list[tuple[Path, Path]], list[Path]]:
    """Return ([(image_path, input_root)], [video_path]) in natural order. Skips the run's own dirs."""
    images: list[tuple[Path, Path]] = []
    videos: list[Path] = []
    for p in paths:
        p = Path(p).resolve()
        if p.is_file():
            ext = p.suffix.lower()
            if ext in IMAGE_EXTS:
                images.append((p, p.parent))
            elif ext in VIDEO_EXTS:
                videos.append(p)
            continue
        if not p.is_dir():
            raise FileNotFoundError(f"input not found: {p}")
        for f in sorted(p.rglob("*"), key=lambda q: natural_key(q.relative_to(p).as_posix())):
            if not f.is_file():
                continue
            ext = f.suffix.lower()
            if ext in IMAGE_EXTS:
                images.append((f, p))
            elif ext in VIDEO_EXTS:
                videos.append(f)
    return images, videos


def extract_video_frames(video: Path, out_dir: Path, every: int | None = None, fps: float | None = None,
                         max_frames: int | None = None) -> list[tuple[Path, int]]:
    """Sample frames from a video into out_dir. Uses OpenCV if importable, else the ffmpeg CLI.

    Sampling: ``every`` = keep one frame every N source frames (default 15); ``fps`` = target rate.
    Returns [(frame_path, source_frame_index)]. Existing extracted frames are reused.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("f*.jpg"), key=lambda q: natural_key(q.name))
    if existing:
        return [(q, int(q.stem[1:])) for q in existing]
    try:
        import cv2  # optional dependency
    except ImportError:
        cv2 = None

    results: list[tuple[Path, int]] = []
    if cv2 is not None:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV cannot open video: {video}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        step = max(1, int(every)) if every else (max(1, int(round(src_fps / fps))) if (fps and src_fps > 0) else 15)
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % step == 0:
                    out_p = out_dir / f"f{idx:06d}.jpg"
                    if not cv2.imwrite(str(out_p), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                        raise RuntimeError(f"failed to write frame {out_p}")
                    results.append((out_p, idx))
                    if max_frames and len(results) >= max_frames:
                        break
                idx += 1
        finally:
            cap.release()
        return results

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("video input needs OpenCV (pip install opencv-python) or ffmpeg on PATH")
    step = max(1, int(every)) if every else 15
    vf = f"fps={fps}" if fps else f"select=not(mod(n\\,{step}))"
    tmp_pattern = out_dir / "tmp_%06d.jpg"
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(video), "-vf", vf, "-vsync", "vfr", "-q:v", "2"]
    if max_frames:
        cmd += ["-frames:v", str(max_frames)]
    cmd.append(str(tmp_pattern))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr[-400:]}")
    for i, q in enumerate(sorted(out_dir.glob("tmp_*.jpg"), key=lambda q: natural_key(q.name))):
        src_idx = i * step if not fps else i  # with fps sampling the source index is approximate
        target = out_dir / f"f{src_idx:06d}.jpg"
        q.replace(target)
        results.append((target, src_idx))
    return results


def sidecar_json_path(image_path: Path) -> Path:
    return image_path.with_suffix(".json")


def load_labelme_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(doc, dict) or not isinstance(doc.get("shapes", []), list):
        raise ValueError(f"not a LabelMe/X-AnyLabeling JSON: {path}")
    return doc


def rect_from_shape(shape: dict) -> list[float] | None:
    """Axis-aligned [x1,y1,x2,y2] for rectangle shapes (2-point or 4-point), else None.

    Degenerate rectangles are returned as-is (e.g. x1 == x2) so L1 can flag invalid geometry.
    """
    if str(shape.get("shape_type", "rectangle")).lower() != "rectangle":
        return None
    pts = shape.get("points") or []
    try:
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
    except (TypeError, ValueError, IndexError):
        return [0.0, 0.0, 0.0, 0.0]
    if len(xs) < 2:
        return [0.0, 0.0, 0.0, 0.0]
    return [min(xs), min(ys), max(xs), max(ys)]


def shape_is_protected(shape: dict) -> bool:
    flags = shape.get("flags") or {}
    if isinstance(flags, dict) and flags.get("aqe_skip"):
        return True
    return "aqe:skip" in str(shape.get("description") or "")


def read_tasks_csv(path: Path) -> list[dict]:
    """CSV columns: image,label[,x1,y1,x2,y2][,track_id]. Rows without coordinates = zero-box tasks."""
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f), 2):
            img = (r.get("image") or "").strip()
            label = (r.get("label") or "").strip()
            if not img or not label:
                raise ValueError(f"{path}:{i}: 'image' and 'label' are required")
            coords = [(r.get(k) or "").strip() for k in ("x1", "y1", "x2", "y2")]
            bbox = [float(v) for v in coords] if all(coords) else None
            rows.append({"image": img, "label": label, "bbox": bbox, "track_id": (r.get("track_id") or "").strip()})
    return rows


def rect_points(b) -> list[list[float]]:
    x1, y1, x2, y2 = [round(float(v), 2) for v in b]
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def new_rect_shape(label: str, bbox, description: str = "", group_id=None) -> dict:
    return {
        "label": label,
        "score": None,
        "points": rect_points(bbox),
        "group_id": group_id,
        "description": description,
        "difficult": False,
        "shape_type": "rectangle",
        "flags": {},
        "attributes": {},
    }


def tagged_description(original: str, tag: str) -> str:
    original = (original or "").strip()
    return f"{original} [{tag}]".strip() if original else f"[{tag}]"


def build_export_doc(base_doc: dict | None, image_path: Path, json_out: Path, width: int, height: int,
                     replacements: dict[int, dict], additions: list[dict]) -> dict:
    """Copy the source document, replace refined rectangle shapes by index and append new shapes."""
    doc = copy.deepcopy(base_doc) if base_doc else {"version": XANY_VERSION_FALLBACK, "flags": {}, "shapes": []}
    shapes = []
    for idx, shp in enumerate(doc.get("shapes", [])):
        shapes.append(replacements.get(idx, shp))
    shapes.extend(additions)
    doc["shapes"] = shapes
    try:
        rel = os.path.relpath(image_path, json_out.parent)
    except ValueError:  # different drive on Windows
        rel = str(image_path)
    doc["imagePath"] = Path(rel).as_posix()
    doc["imageData"] = None
    doc["imageHeight"] = int(height)
    doc["imageWidth"] = int(width)
    return doc


def assert_export_dir_safe(export_dir: Path, image_dirs: set[Path]):
    """Refuse exporting into a folder that holds input images (would shadow/overwrite sidecar JSONs)."""
    ed = export_dir.resolve()
    for d in image_dirs:
        if ed == d.resolve():
            raise ValueError(f"export dir must not be an input image folder: {ed}")
