"""Prepare v4_multi_dataset_bench: 60 Track A frames + 20 Track B zero-box frames across 4 public datasets.

Datasets (all strictly isolated in v4_multi_dataset_bench/, zero edits to v1/v2/v3):
  1. USC MCL Drone Expanded (15 Track A + 5 Track B): 15 unused frames from v2_vlm_judge (real boxes, no synthetic GT)
  2. DUT Anti-UAV (15 Track A + 5 Track B): HF aegean-ai/dut-anti-uav (detection/validation, xyxy human GT)
  3. VisDrone2019-DET val (15 Track A + 5 Track B): GitHub VisDrone2019-DET-val.zip via HTTP Range (xywh human GT)
  4. COCO 2017 val (8 Track A + 3 Track B) + BDD100K val (7 Track A + 2 Track B): general multi-class + autonomous driving (xywh human GT)

For all 45 GT-backed Track A cases, deterministically injects realistic annotation defects:
  loose_box (5/15), clipped_edge (4/15), offset_drift (3/15), clean_gt control (3/15).
"""

import argparse
import io
import json
import math
import random
import sqlite3
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

V4_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = V4_ROOT.parent
V2_ROOT = REPO_ROOT / "v2_vlm_judge"
V2_DB = V2_ROOT / "results" / "review_log.sqlite"
V3_DB = REPO_ROOT / "v3_auto_refine" / "results" / "accept_log.sqlite"

DATASET_DIR = V4_ROOT / "dataset"
RAW_CACHE = DATASET_DIR / "raw_cache"
R1_DIR = DATASET_DIR / "trackA_r1"
BLIND_R1_DIR = DATASET_DIR / "blind_r1"
ZB_DIR = DATASET_DIR / "trackB_stage1"
BLIND_ZB_DIR = DATASET_DIR / "blind_zerobox"
BLIND_KEY_PATH = DATASET_DIR / "blind_key.json"
V4_DB = V4_ROOT / "results" / "bench_log.sqlite"

EXPAND_FACTOR = 1.6
TILE_SIZE = 512
AXIS_PAD = 32
RIGHT_PAD = 8

VISDRONE_ZIP_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip"
COCO_MINI500_ANN_URL = (
    "https://huggingface.co/datasets/LibreYOLO/coco-val2017-mini500/resolve/main/annotations/instances_val2017_mini500.json"
)
VISDRONE_CATS = {
    1: "pedestrian",
    2: "person",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motorcycle",
}

DEFECT_SCHEDULE_15 = (
    ["loose_box"] * 5
    + ["clipped_edge"] * 4
    + ["offset_drift"] * 3
    + ["clean_gt"] * 3
)


def http_get_bytes(url: str, timeout: int = 25, retries: int = 3) -> bytes:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                import time
                time.sleep(1.0 * (attempt + 1))
    raise last_err


def http_get_json(url: str, timeout: int = 20) -> dict:
    return json.loads(http_get_bytes(url, timeout=timeout).decode("utf-8"))


class RangeReader(io.RawIOBase):
    """Selective HTTP Range reader for remote ZIP archives (reads only requested entries)."""

    def __init__(self, url: str, size: int):
        self.url = url
        self.size = size
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def read(self, n=-1):
        if n == 0 or self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def load_font(size: int):
    for cand in (
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(cand, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = aa + ab - inter
    return round(inter / denom, 4) if denom > 0 else 0.0


def xywh_to_xyxy(b: list[float], img_w: int, img_h: int) -> list[float]:
    x1 = max(0.0, min(float(img_w - 1), float(b[0])))
    y1 = max(0.0, min(float(img_h - 1), float(b[1])))
    x2 = max(x1 + 1.0, min(float(img_w), float(b[0]) + float(b[2])))
    y2 = max(y1 + 1.0, min(float(img_h), float(b[1]) + float(b[3])))
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def clamp_xyxy(b: list[float], img_w: int, img_h: int) -> list[float]:
    x1 = max(0.0, min(float(img_w - 1), float(b[0])))
    y1 = max(0.0, min(float(img_h - 1), float(b[1])))
    x2 = max(x1 + 1.0, min(float(img_w), float(b[2])))
    y2 = max(y1 + 1.0, min(float(img_h), float(b[3])))
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def size_bucket(bbox: list[float]) -> str:
    short_side = min(bbox[2] - bbox[0], bbox[3] - bbox[1])
    if short_side < 35:
        return "<35px"
    if short_side < 60:
        return "35-60px"
    if short_side < 120:
        return "60-120px"
    return ">=120px"


def inject_defect(
    gt_bbox: list[float],
    defect_type: str,
    img_w: int,
    img_h: int,
    rng: random.Random,
) -> list[float]:
    """Deterministically perturb a GT box to simulate realistic coarse-box annotation defects."""
    x1, y1, x2, y2 = [float(v) for v in gt_bbox]
    bw, bh = max(4.0, x2 - x1), max(4.0, y2 - y1)

    if defect_type == "clean_gt":
        return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]

    if defect_type == "loose_box":
        # Expand asymmetrically on all 4 sides (+16%..+38%) so red box has noticeable background padding
        pl = bw * rng.uniform(0.14, 0.34)
        pr = bw * rng.uniform(0.14, 0.34)
        pt = bh * rng.uniform(0.14, 0.36)
        pb = bh * rng.uniform(0.14, 0.34)
        return clamp_xyxy([x1 - pl, y1 - pt, x2 + pr, y2 + pb], img_w, img_h)

    if defect_type == "clipped_edge":
        # Cut 1 or 2 edges inward (18%..28%) so real object parts protrude outside the red box
        nx1, ny1, nx2, ny2 = x1, y1, x2, y2
        sides = rng.sample(["l", "t", "r", "b"], k=rng.choice([1, 2]))
        if "l" in sides:
            nx1 += bw * rng.uniform(0.18, 0.27)
        if "r" in sides:
            nx2 -= bw * rng.uniform(0.18, 0.27)
        if "t" in sides:
            ny1 += bh * rng.uniform(0.18, 0.27)
        if "b" in sides:
            ny2 -= bh * rng.uniform(0.18, 0.27)
        if nx2 - nx1 < 10.0:
            mid = (x1 + x2) / 2.0
            nx1, nx2 = mid - 5.0, mid + 5.0
        if ny2 - ny1 < 10.0:
            mid = (y1 + y2) / 2.0
            ny1, ny2 = mid - 5.0, mid + 5.0
        return clamp_xyxy([nx1, ny1, nx2, ny2], img_w, img_h)

    if defect_type == "offset_drift":
        # Shift box diagonally/laterally by 14%..24% while keeping same approximate size
        sx = rng.choice([-1.0, 1.0]) * bw * rng.uniform(0.14, 0.24)
        sy = rng.choice([-1.0, 1.0]) * bh * rng.uniform(0.12, 0.22)
        nx1, ny1, nx2, ny2 = x1 + sx, y1 + sy, x2 + sx, y2 + sy
        if nx1 < 0:
            nx2 -= nx1
            nx1 = 0.0
        if ny1 < 0:
            ny2 -= ny1
            ny1 = 0.0
        if nx2 > img_w:
            nx1 -= nx2 - img_w
            nx2 = float(img_w)
        if ny2 > img_h:
            ny1 -= ny2 - img_h
            ny2 = float(img_h)
        return clamp_xyxy([nx1, ny1, nx2, ny2], img_w, img_h)

    raise ValueError(f"Unknown defect_type: {defect_type}")


def compute_square_crop(bbox: list[float], img_w: int, img_h: int, factor: float = EXPAND_FACTOR) -> list[int]:
    """Square 1.6x crop around bbox center, clamped cleanly inside image bounds."""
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


def bbox_px_to_100(bbox: list[float], crop_box: list[int]) -> list[float]:
    cx1, cy1, cx2, cy2 = [float(v) for v in crop_box]
    cw, ch = max(1.0, cx2 - cx1), max(1.0, cy2 - cy1)
    return [
        round((bbox[0] - cx1) / cw * 100.0, 2),
        round((bbox[1] - cy1) / ch * 100.0, 2),
        round((bbox[2] - cx1) / cw * 100.0, 2),
        round((bbox[3] - cy1) / ch * 100.0, 2),
    ]


def bbox_100_to_px(box_100: list[float], crop_box: list[int], img_w: int, img_h: int) -> list[float]:
    cx1, cy1, cx2, cy2 = [float(v) for v in crop_box]
    cw, ch = max(1.0, cx2 - cx1), max(1.0, cy2 - cy1)
    x1 = max(0.0, min(float(img_w), cx1 + float(box_100[0]) / 100.0 * cw))
    y1 = max(0.0, min(float(img_h), cy1 + float(box_100[1]) / 100.0 * ch))
    x2 = max(0.0, min(float(img_w), cx1 + float(box_100[2]) / 100.0 * cw))
    y2 = max(0.0, min(float(img_h), cy1 + float(box_100[3]) / 100.0 * ch))
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def draw_dashed_rect(draw: ImageDraw.ImageDraw, rect: tuple[float, float, float, float], color, dash=6, gap=4):
    x1, y1, x2, y2 = [int(round(v)) for v in rect]
    for x in range(x1, x2, dash + gap):
        draw.line([(x, y1), (min(x + dash, x2), y1)], fill=color, width=1)
        draw.line([(x, y2), (min(x + dash, x2), y2)], fill=color, width=1)
    for y in range(y1, y2, dash + gap):
        draw.line([(x1, y), (x1, min(y + dash, y2))], fill=color, width=1)
        draw.line([(x2, y), (x2, min(y + dash, y2))], fill=color, width=1)


def render_ruler_pair(
    orig_rgb: Image.Image,
    crop_box: list[int],
    box_px: list[float],
    box_style: str,
    target_class: str,
    left_label: str = "Left: Clean 1.6x",
) -> Image.Image:
    """Render 1072x552 side-by-side image: clean left | 0~100 ruler + 10x10 grid + 1px box right."""
    cropped = orig_rgb.crop(tuple(crop_box)).resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BICUBIC)
    panel_w = AXIS_PAD + TILE_SIZE + RIGHT_PAD
    panel_h = AXIS_PAD + TILE_SIZE + RIGHT_PAD
    total_w = TILE_SIZE + RIGHT_PAD + panel_w

    canvas = Image.new("RGB", (total_w, panel_h), (24, 28, 34))
    font_sm = load_font(12)
    font_hdr = load_font(13)

    canvas.paste(cropped, (0, AXIS_PAD))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 9), f"{left_label} | Target: [{target_class}]", fill=(245, 248, 255), font=font_hdr)

    rx0 = TILE_SIZE + RIGHT_PAD + AXIS_PAD
    ry0 = AXIS_PAD

    tile_rgba = cropped.convert("RGBA")
    grid_overlay = Image.new("RGBA", (TILE_SIZE, TILE_SIZE), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grid_overlay)
    for step in range(10, 100, 10):
        px = int(round(step / 100.0 * TILE_SIZE))
        col = (255, 255, 190, 95) if step == 50 else (255, 255, 255, 68)
        gdraw.line([(px, 0), (px, TILE_SIZE)], fill=col, width=1)
        gdraw.line([(0, px), (TILE_SIZE, px)], fill=col, width=1)
    tile_with_grid = Image.alpha_composite(tile_rgba, grid_overlay).convert("RGB")
    canvas.paste(tile_with_grid, (rx0, ry0))

    draw = ImageDraw.Draw(canvas)
    draw.text((TILE_SIZE + RIGHT_PAD + 4, 7), "y\\x", fill=(165, 178, 195), font=font_sm)
    for tick in range(0, 101, 5):
        offset = int(round(tick / 100.0 * (TILE_SIZE - 1)))
        x_pos = rx0 + offset
        y_pos = ry0 + offset
        if tick % 10 == 0:
            draw.line([(x_pos, ry0 - 6), (x_pos, ry0)], fill=(235, 240, 245), width=1)
            lbl = str(tick)
            lx = x_pos - (11 if tick == 100 else (7 if tick >= 10 else 3))
            draw.text((lx, 7), lbl, fill=(240, 244, 248), font=font_sm)
            draw.line([(rx0 - 6, y_pos), (rx0, y_pos)], fill=(235, 240, 245), width=1)
            draw.text((TILE_SIZE + RIGHT_PAD + 3, max(AXIS_PAD - 2, y_pos - 6)), lbl, fill=(240, 244, 248), font=font_sm)
        else:
            draw.line([(x_pos, ry0 - 3), (x_pos, ry0)], fill=(150, 160, 175), width=1)
            draw.line([(rx0 - 3, y_pos), (rx0, y_pos)], fill=(150, 160, 175), width=1)

    b100 = bbox_px_to_100(box_px, crop_box)
    bx1 = rx0 + b100[0] / 100.0 * (TILE_SIZE - 1)
    by1 = ry0 + b100[1] / 100.0 * (TILE_SIZE - 1)
    bx2 = rx0 + b100[2] / 100.0 * (TILE_SIZE - 1)
    by2 = ry0 + b100[3] / 100.0 * (TILE_SIZE - 1)
    if box_style == "red_dashed":
        draw_dashed_rect(draw, (bx1, by1, bx2, by2), color=(255, 72, 72))
    else:
        draw.rectangle([int(round(bx1)), int(round(by1)), int(round(bx2)), int(round(by2))], outline=(40, 255, 120), width=1)

    return canvas


def render_fullframe_ruler(orig_rgb: Image.Image, target_class: str, max_w: int = 1280, max_h: int = 720) -> Image.Image:
    """Render full-frame with 0~100 X/Y outer rulers + faint 10x10 grid and target class header."""
    scale = min(max_w / orig_rgb.width, max_h / orig_rgb.height)
    out_w = max(320, int(round(orig_rgb.width * scale)))
    out_h = max(240, int(round(orig_rgb.height * scale)))
    resized = orig_rgb.resize((out_w, out_h), Image.Resampling.BICUBIC)

    top_bar = 22
    pad = AXIS_PAD
    canvas = Image.new("RGB", (pad + out_w + RIGHT_PAD, top_bar + pad + out_h + RIGHT_PAD), (24, 28, 34))
    font_sm = load_font(12)
    font_hdr = load_font(13)

    tile_rgba = resized.convert("RGBA")
    grid = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grid)
    for step in range(10, 100, 10):
        px = int(round(step / 100.0 * out_w))
        py = int(round(step / 100.0 * out_h))
        col = (255, 255, 190, 95) if step == 50 else (255, 255, 255, 65)
        gdraw.line([(px, 0), (px, out_h)], fill=col, width=1)
        gdraw.line([(0, py), (out_w, py)], fill=col, width=1)
    composed = Image.alpha_composite(tile_rgba, grid).convert("RGB")
    canvas.paste(composed, (pad, top_bar + pad))

    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), f"Zero-Box Stage 1 | Target Class to Locate: [{target_class}]", fill=(245, 248, 255), font=font_hdr)
    draw.text((4, top_bar + 6), "y\\x", fill=(165, 178, 195), font=font_sm)
    for tick in range(0, 101, 5):
        xp = pad + int(round(tick / 100.0 * (out_w - 1)))
        yp = top_bar + pad + int(round(tick / 100.0 * (out_h - 1)))
        if tick % 10 == 0:
            draw.line([(xp, top_bar + pad - 6), (xp, top_bar + pad)], fill=(235, 240, 245), width=1)
            lbl = str(tick)
            lx = xp - (11 if tick == 100 else (7 if tick >= 10 else 3))
            draw.text((lx, top_bar + 6), lbl, fill=(240, 244, 248), font=font_sm)
            draw.line([(pad - 6, yp), (pad, yp)], fill=(235, 240, 245), width=1)
            draw.text((3, max(top_bar + pad - 2, yp - 6)), lbl, fill=(240, 244, 248), font=font_sm)
        else:
            draw.line([(xp, top_bar + pad - 3), (xp, top_bar + pad)], fill=(150, 160, 175), width=1)
            draw.line([(pad - 3, yp), (pad, yp)], fill=(150, 160, 175), width=1)
    return canvas


def collect_usc_expanded() -> tuple[list[dict], list[dict]]:
    """Collect the 15 USC MCL Drone frames NOT used in v3_auto_refine Track A (real boxes, no synthetic GT)."""
    v2c = sqlite3.connect(V2_DB)
    v2c.row_factory = sqlite3.Row
    v3c = sqlite3.connect(V3_DB)
    used_v3 = {r[0] for r in v3c.execute("SELECT frame_id FROM cases WHERE track='track_A'").fetchall()}
    rows = [r for r in v2c.execute("SELECT * FROM frames ORDER BY frame_id").fetchall() if r["frame_id"] not in used_v3]
    v2c.close()
    v3c.close()

    track_a = []
    for r in rows[:15]:
        item = json.loads(r["boxes_json"])[0]
        orig_box = [round(float(v), 1) for v in (item["bbox"] if isinstance(item, dict) else item)]
        img_path = (V2_ROOT / r["image_path"]).resolve()
        with Image.open(img_path) as im:
            iw, ih = im.size
        track_a.append({
            "dataset": "usc_expanded",
            "frame_id": r["frame_id"],
            "image_path": str(img_path),
            "img_width": iw,
            "img_height": ih,
            "target_class": "drone",
            "scene_meta": "USC MCL Drone (real tracker box)",
            "defect_type": "real_dataset_box",
            "gt_bbox": None,
            "orig_bbox": orig_box,
        })

    # Pick 5 spanning tiny -> small -> medium -> large for Track B Zero-Box
    sorted_by_size = sorted(track_a, key=lambda x: min(x["orig_bbox"][2] - x["orig_bbox"][0], x["orig_bbox"][3] - x["orig_bbox"][1]))
    picks = [sorted_by_size[0], sorted_by_size[3], sorted_by_size[7], sorted_by_size[11], sorted_by_size[-1]]
    track_b = [dict(p, defect_type="zero_box") for p in picks]
    return track_a, track_b


def collect_dut_anti_uav(rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Sample 15 diverse DUT Anti-UAV validation images (xyxy GT) via HuggingFace datasets-server."""
    cache_dir = RAW_CACHE / "dut"
    cache_dir.mkdir(parents=True, exist_ok=True)

    candidates = []
    for offset in (0, 80):
        url = (
            "https://datasets-server.huggingface.co/rows?"
            f"dataset=aegean-ai%2Fdut-anti-uav&config=detection&split=validation&offset={offset}&length=80"
        )
        data = http_get_json(url, timeout=25)
        for row_wrap in data.get("rows", []):
            rw = row_wrap["row"]
            iw, ih = int(rw["width"]), int(rw["height"])
            bboxes = rw.get("objects", {}).get("bbox", [])
            if not bboxes or iw < 300 or ih < 200:
                continue
            # Prefer clean single-drone or clearly separated primary drone
            valid = []
            for b in bboxes:
                bb = clamp_xyxy(b, iw, ih)
                bw, bh = bb[2] - bb[0], bb[3] - bb[1]
                if min(bw, bh) >= 22 and max(bw, bh) <= 0.60 * min(iw, ih):
                    valid.append(bb)
            if not valid:
                continue
            candidates.append({
                "image_id": str(rw["image_id"]),
                "img_url": rw["image"]["src"],
                "iw": iw,
                "ih": ih,
                "gt_bbox": valid[0],
                "num_drones": len(bboxes),
                "short_side": min(valid[0][2] - valid[0][0], valid[0][3] - valid[0][1]),
            })

    # Stratify across size buckets: <35 (3), 35-60 (4), 60-120 (5), >=120 (3)
    buckets = {"<35px": [], "35-60px": [], "60-120px": [], ">=120px": []}
    for c in candidates:
        buckets[size_bucket(c["gt_bbox"])].append(c)
    for b in buckets.values():
        rng.shuffle(b)

    targets = [("<35px", 3), ("35-60px", 4), ("60-120px", 5), (">=120px", 3)]
    chosen = []
    chosen_ids = set()
    for bk, want in targets:
        # Prefer single-drone images first so Track B zero-box is clean
        pool = sorted(buckets[bk], key=lambda x: (x["num_drones"] != 1, x["image_id"]))
        for c in pool:
            if len([x for x in chosen if size_bucket(x["gt_bbox"]) == bk]) >= want:
                break
            if c["image_id"] not in chosen_ids:
                chosen.append(c)
                chosen_ids.add(c["image_id"])
    # Backfill if any bucket was short
    for c in candidates:
        if len(chosen) >= 15:
            break
        if c["image_id"] not in chosen_ids:
            chosen.append(c)
            chosen_ids.add(c["image_id"])

    chosen = chosen[:15]
    defects = list(DEFECT_SCHEDULE_15)
    rng.shuffle(defects)

    track_a = []
    for c, d_type in zip(chosen, defects):
        local_img = cache_dir / f"dut_{c['image_id']}.jpg"
        if not local_img.exists():
            raw = http_get_bytes(c["img_url"], timeout=25)
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            im.save(local_img, quality=95)
            iw, ih = im.size
        else:
            with Image.open(local_img) as im:
                iw, ih = im.size
        gt = clamp_xyxy(c["gt_bbox"], iw, ih)
        orig = inject_defect(gt, d_type, iw, ih, rng)
        track_a.append({
            "dataset": "dut_anti_uav",
            "frame_id": f"DUT_{c['image_id']}",
            "image_path": str(local_img.resolve()),
            "img_width": iw,
            "img_height": ih,
            "target_class": "drone",
            "scene_meta": f"DUT Anti-UAV val (drones={c['num_drones']})",
            "defect_type": d_type,
            "gt_bbox": gt,
            "orig_bbox": orig,
            "_single": c["num_drones"] == 1,
        })

    singles = sorted([x for x in track_a if x["_single"]], key=lambda x: min(x["gt_bbox"][2] - x["gt_bbox"][0], x["gt_bbox"][3] - x["gt_bbox"][1]))
    pool_b = singles if len(singles) >= 5 else sorted(track_a, key=lambda x: min(x["gt_bbox"][2] - x["gt_bbox"][0], x["gt_bbox"][3] - x["gt_bbox"][1]))
    idxs = [0, len(pool_b) // 4, len(pool_b) // 2, (3 * len(pool_b)) // 4, len(pool_b) - 1]
    seen_b = set()
    track_b = []
    for idx in idxs:
        p = pool_b[idx]
        if p["frame_id"] not in seen_b:
            seen_b.add(p["frame_id"])
            cp = {k: v for k, v in p.items() if not k.startswith("_")}
            cp["defect_type"] = "zero_box"
            cp["orig_bbox"] = cp["gt_bbox"]
            track_b.append(cp)
    for p in track_a:
        p.pop("_single", None)
    return track_a, track_b


def collect_visdrone(rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Fetch VisDrone2019-DET-val.zip once into gitignored raw_cache and sample 15 diverse images."""
    cache_dir = RAW_CACHE / "visdrone"
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_cache = cache_dir / "VisDrone2019-DET-val.zip"
    if not zip_cache.exists():
        print("  Downloading VisDrone2019-DET-val.zip (~78 MB) into gitignored cache...", flush=True)
        req = urllib.request.Request(VISDRONE_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
        tmp_p = zip_cache.with_suffix(".zip.part")
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp_p, "wb") as f:
            while True:
                chunk = r.read(1024 * 512)
                if not chunk:
                    break
                f.write(chunk)
        tmp_p.replace(zip_cache)

    candidates = []
    with zipfile.ZipFile(zip_cache) as zf:
        anns = sorted([n for n in zf.namelist() if n.endswith(".txt")])
        # Sample 75 evenly spaced annotation txt files (only ~150KB total via Range!)
        stride = max(1, len(anns) // 75)
        sampled_anns = anns[::stride][:75]
        for ann_name in sampled_anns:
            stem = Path(ann_name).stem
            img_name = f"VisDrone2019-DET-val/images/{stem}.jpg"
            if img_name not in zf.namelist():
                continue
            lines = zf.read(ann_name).decode("utf-8", errors="ignore").splitlines()
            parsed = []
            cat_counts: dict[str, int] = {}
            for ln in lines:
                parts = ln.strip().split(",")
                if len(parts) < 8:
                    continue
                x, y, w, h, score, cat_id, trunc, occ = [int(float(v)) for v in parts[:8]]
                if score == 0 or cat_id not in VISDRONE_CATS or w < 10 or h < 10:
                    continue
                cname = VISDRONE_CATS[cat_id]
                cat_counts[cname] = cat_counts.get(cname, 0) + 1
                parsed.append((x, y, w, h, cname, trunc, occ))

            # Pick cleanest non-truncated isolated object per image; prefer unique-class objects for Track B
            best = None
            for idx, (x, y, w, h, cname, trunc, occ) in enumerate(parsed):
                if trunc != 0 or occ == 2 or min(w, h) < 26 or max(w, h) > 360:
                    continue
                box = [float(x), float(y), float(x + w), float(y + h)]
                # Avoid heavy overlap with same-class neighbor so target identity is unambiguous
                max_ov = 0.0
                for j, (ox, oy, ow, oh, ocname, _, _) in enumerate(parsed):
                    if j == idx:
                        continue
                    ov = box_iou(box, [float(ox), float(oy), float(ox + ow), float(oy + oh)])
                    if ov > max_ov:
                        max_ov = ov
                if max_ov > 0.12:
                    continue
                is_unique = cat_counts.get(cname, 0) == 1
                # Score prioritizes unique-class (for zero-box), diverse non-car categories, clear size
                rank = (1 if is_unique and min(w, h) >= 36 else 0, 1 if cname != "car" else 0, min(w, h))
                if best is None or rank > best[0]:
                    best = (rank, box, cname, is_unique, occ)
            if best:
                _, box, cname, is_unique, occ = best
                candidates.append({
                    "stem": stem,
                    "img_name": img_name,
                    "gt_bbox": box,
                    "target_class": cname,
                    "is_unique": is_unique,
                    "occ": occ,
                })

        # Select 5 unique-class candidates (distinct classes/images) + 10 diverse class/scale candidates = 15
        uniques = [c for c in candidates if c["is_unique"] and min(c["gt_bbox"][2] - c["gt_bbox"][0], c["gt_bbox"][3] - c["gt_bbox"][1]) >= 34]
        rng.shuffle(uniques)
        chosen = []
        chosen_stems = set()
        used_u_cats: dict[str, int] = {}
        for c in uniques:
            if len(chosen) >= 5:
                break
            if used_u_cats.get(c["target_class"], 0) < 2:
                chosen.append(c)
                chosen_stems.add(c["stem"])
                used_u_cats[c["target_class"]] = used_u_cats.get(c["target_class"], 0) + 1
        # Fill remaining to 15 balancing categories and small/medium/large sizes
        rest = [c for c in candidates if c["stem"] not in chosen_stems]
        rng.shuffle(rest)
        cat_cap: dict[str, int] = {}
        for c in chosen:
            cat_cap[c["target_class"]] = cat_cap.get(c["target_class"], 0) + 1
        for c in rest:
            if len(chosen) >= 15:
                break
            if cat_cap.get(c["target_class"], 0) < 4:
                chosen.append(c)
                chosen_stems.add(c["stem"])
                cat_cap[c["target_class"]] = cat_cap.get(c["target_class"], 0) + 1
        for c in rest:
            if len(chosen) >= 15:
                break
            if c["stem"] not in chosen_stems:
                chosen.append(c)
                chosen_stems.add(c["stem"])

        # Download ONLY the 15 chosen images via RangeReader
        defects = list(DEFECT_SCHEDULE_15)
        rng.shuffle(defects)
        track_a = []
        for c, d_type in zip(chosen[:15], defects):
            local_img = cache_dir / f"vd_{c['stem']}.jpg"
            if not local_img.exists():
                raw = zf.read(c["img_name"])
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                im.save(local_img, quality=95)
                iw, ih = im.size
            else:
                with Image.open(local_img) as im:
                    iw, ih = im.size
            gt = clamp_xyxy(c["gt_bbox"], iw, ih)
            orig = inject_defect(gt, d_type, iw, ih, rng)
            track_a.append({
                "dataset": "visdrone_det",
                "frame_id": f"VD_{c['stem']}",
                "image_path": str(local_img.resolve()),
                "img_width": iw,
                "img_height": ih,
                "target_class": c["target_class"],
                "scene_meta": f"VisDrone2019-DET val (unique={c['is_unique']}, occ={c['occ']})",
                "defect_type": d_type,
                "gt_bbox": gt,
                "orig_bbox": orig,
                "_unique": c["is_unique"],
            })

    zb_pool = [x for x in track_a if x["_unique"]]
    if len(zb_pool) < 5:
        zb_pool = zb_pool + [x for x in track_a if not x["_unique"]]
    track_b = []
    for p in zb_pool[:5]:
        cp = {k: v for k, v in p.items() if not k.startswith("_")}
        cp["defect_type"] = "zero_box"
        cp["orig_bbox"] = cp["gt_bbox"]
        track_b.append(cp)
    for p in track_a:
        p.pop("_unique", None)
    return track_a, track_b


def collect_coco_and_bdd(rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Collect 8 COCO 2017 val (multi-class) + 7 BDD100K val (driving/weather/occlusion) = 15 frames."""
    coco_cache = RAW_CACHE / "coco"
    bdd_cache = RAW_CACHE / "bdd"
    coco_cache.mkdir(parents=True, exist_ok=True)
    bdd_cache.mkdir(parents=True, exist_ok=True)

    # --- Part 1: COCO 2017 val (8 frames, 8 distinct general categories, >=3 unique-instance for Track B) ---
    ann_cache = coco_cache / "instances_val2017_mini500.json"
    if not ann_cache.exists():
        ann_cache.write_bytes(http_get_bytes(COCO_MINI500_ANN_URL, timeout=30))
    coco = json.loads(ann_cache.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    imgs_by_id = {im["id"]: im for im in coco["images"]}
    anns_by_img: dict[int, list[dict]] = {}
    for a in coco["annotations"]:
        if a.get("iscrowd", 0):
            continue
        anns_by_img.setdefault(a["image_id"], []).append(a)

    preferred_cats = ["airplane", "dog", "horse", "bicycle", "motorcycle", "bus", "boat", "bird", "person", "giraffe", "cat", "zebra"]
    coco_cands = []
    for img_id, anns in anns_by_img.items():
        im_meta = imgs_by_id.get(img_id)
        if not im_meta:
            continue
        iw, ih = int(im_meta["width"]), int(im_meta["height"])
        ccounts: dict[str, int] = {}
        for a in anns:
            cn = cats.get(a["category_id"], "")
            ccounts[cn] = ccounts.get(cn, 0) + 1
        for a in anns:
            cn = cats.get(a["category_id"], "")
            if cn not in preferred_cats:
                continue
            bb = xywh_to_xyxy(a["bbox"], iw, ih)
            bw, bh = bb[2] - bb[0], bb[3] - bb[1]
            if min(bw, bh) < 34 or max(bw, bh) > 0.62 * min(iw, ih):
                continue
            is_unique = ccounts.get(cn, 0) == 1
            coco_cands.append({
                "img_id": img_id,
                "file_name": im_meta["file_name"],
                "coco_url": im_meta["coco_url"],
                "iw": iw,
                "ih": ih,
                "gt_bbox": bb,
                "target_class": cn,
                "is_unique": is_unique,
            })

    rng.shuffle(coco_cands)
    coco_cands.sort(key=lambda x: (not x["is_unique"], preferred_cats.index(x["target_class"])))
    chosen_coco = []
    used_coco_imgs = set()
    used_coco_cats = set()
    for c in coco_cands:
        if len(chosen_coco) >= 8:
            break
        if c["img_id"] not in used_coco_imgs and c["target_class"] not in used_coco_cats:
            chosen_coco.append(c)
            used_coco_imgs.add(c["img_id"])
            used_coco_cats.add(c["target_class"])

    # --- Part 2: BDD100K val (7 frames spanning daytime/overcast/night/occluded road objects, >=2 unique for Track B) ---
    bdd_cands = []
    for offset in (0, 60):
        u = f"https://datasets-server.huggingface.co/rows?dataset=dronefreak%2FBDD100K&config=default&split=validation&offset={offset}&length=60"
        data = http_get_json(u, timeout=25)
        for rw_wrap in data.get("rows", []):
            ridx = rw_wrap["row_idx"]
            rw = rw_wrap["row"]
            iw, ih = int(rw["image"]["width"]), int(rw["image"]["height"])
            objs = rw.get("objects", {})
            bboxes = objs.get("bbox", [])
            ocats = objs.get("category", [])
            occs = objs.get("occluded", [False] * len(bboxes))
            truncs = objs.get("truncated", [False] * len(bboxes))
            ccounts: dict[str, int] = {}
            for cn in ocats:
                ccounts[cn] = ccounts.get(cn, 0) + 1
            best = None
            for i, (b, cn, occ, trunc) in enumerate(zip(bboxes, ocats, occs, truncs)):
                if trunc or cn not in ("car", "truck", "bus", "person", "rider", "motorcycle", "bicycle"):
                    continue
                bb = xywh_to_xyxy(b, iw, ih)
                bw, bh = bb[2] - bb[0], bb[3] - bb[1]
                if min(bw, bh) < 30 or max(bw, bh) > 0.55 * min(iw, ih):
                    continue
                max_ov = 0.0
                for j, ob in enumerate(bboxes):
                    if j == i:
                        continue
                    ov = box_iou(bb, xywh_to_xyxy(ob, iw, ih))
                    if ov > max_ov:
                        max_ov = ov
                if max_ov > 0.20:
                    continue
                is_unique = ccounts.get(cn, 0) == 1
                rank = (1 if is_unique and min(bw, bh) >= 38 else 0, 1 if rw.get("timeofday") == "night" else 0, 1 if cn != "car" else 0, min(bw, bh))
                if best is None or rank > best[0]:
                    best = (rank, bb, cn, is_unique, bool(occ))
            if best:
                _, bb, cn, is_unique, occ = best
                bdd_cands.append({
                    "row_idx": ridx,
                    "img_url": rw["image"]["src"],
                    "iw": iw,
                    "ih": ih,
                    "gt_bbox": bb,
                    "target_class": cn,
                    "is_unique": is_unique,
                    "occ": occ,
                    "weather": rw.get("weather", ""),
                    "timeofday": rw.get("timeofday", ""),
                })

    rng.shuffle(bdd_cands)
    bdd_cands.sort(key=lambda x: (not x["is_unique"], x["timeofday"] != "night", x["target_class"] == "car"))
    chosen_bdd = []
    used_bdd_idx = set()
    bdd_cat_cap: dict[str, int] = {}
    for c in bdd_cands:
        if len(chosen_bdd) >= 7:
            break
        if c["row_idx"] not in used_bdd_idx and bdd_cat_cap.get(c["target_class"], 0) < 2:
            chosen_bdd.append(c)
            used_bdd_idx.add(c["row_idx"])
            bdd_cat_cap[c["target_class"]] = bdd_cat_cap.get(c["target_class"], 0) + 1
    for c in bdd_cands:
        if len(chosen_bdd) >= 7:
            break
        if c["row_idx"] not in used_bdd_idx:
            chosen_bdd.append(c)
            used_bdd_idx.add(c["row_idx"])

    defects = list(DEFECT_SCHEDULE_15)
    rng.shuffle(defects)

    track_a = []
    # Download & build COCO (8)
    for c, d_type in zip(chosen_coco, defects[:8]):
        local_img = coco_cache / c["file_name"]
        if not local_img.exists():
            raw = http_get_bytes(c["coco_url"], timeout=25)
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            im.save(local_img, quality=95)
            iw, ih = im.size
        else:
            with Image.open(local_img) as im:
                iw, ih = im.size
        gt = clamp_xyxy(c["gt_bbox"], iw, ih)
        orig = inject_defect(gt, d_type, iw, ih, rng)
        track_a.append({
            "dataset": "coco_val2017",
            "frame_id": f"COCO_{c['img_id']:012d}",
            "image_path": str(local_img.resolve()),
            "img_width": iw,
            "img_height": ih,
            "target_class": c["target_class"],
            "scene_meta": f"COCO 2017 val (unique={c['is_unique']})",
            "defect_type": d_type,
            "gt_bbox": gt,
            "orig_bbox": orig,
            "_unique": c["is_unique"],
        })

    # Download & build BDD100K (7)
    for c, d_type in zip(chosen_bdd, defects[8:15]):
        local_img = bdd_cache / f"bdd_{c['row_idx']:05d}.jpg"
        if not local_img.exists():
            raw = http_get_bytes(c["img_url"], timeout=25)
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            im.save(local_img, quality=95)
            iw, ih = im.size
        else:
            with Image.open(local_img) as im:
                iw, ih = im.size
        gt = clamp_xyxy(c["gt_bbox"], iw, ih)
        orig = inject_defect(gt, d_type, iw, ih, rng)
        track_a.append({
            "dataset": "bdd100k",
            "frame_id": f"BDD_{c['row_idx']:05d}",
            "image_path": str(local_img.resolve()),
            "img_width": iw,
            "img_height": ih,
            "target_class": c["target_class"],
            "scene_meta": f"BDD100K ({c['timeofday']}, {c['weather']}, occ={c['occ']})",
            "defect_type": d_type,
            "gt_bbox": gt,
            "orig_bbox": orig,
            "_unique": c["is_unique"],
        })

    # Track B: 3 unique COCO + 2 unique BDD100K = 5 frames
    coco_b = [x for x in track_a if x["dataset"] == "coco_val2017" and x["_unique"]][:3]
    bdd_b = [x for x in track_a if x["dataset"] == "bdd100k" and x["_unique"]][:2]
    if len(bdd_b) < 2:
        bdd_b = [x for x in track_a if x["dataset"] == "bdd100k"][:2]
    track_b = []
    for p in coco_b + bdd_b:
        cp = {k: v for k, v in p.items() if not k.startswith("_")}
        cp["defect_type"] = "zero_box"
        cp["orig_bbox"] = cp["gt_bbox"]
        track_b.append(cp)
    for p in track_a:
        p.pop("_unique", None)
    return track_a, track_b


def init_db(db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE cases (
            case_id TEXT PRIMARY KEY,
            track TEXT NOT NULL,
            dataset TEXT NOT NULL,
            frame_id TEXT NOT NULL,
            target_class TEXT NOT NULL,
            defect_type TEXT NOT NULL,
            size_bucket TEXT NOT NULL,
            scene_meta TEXT DEFAULT '',
            image_path TEXT NOT NULL,
            img_width INTEGER NOT NULL,
            img_height INTEGER NOT NULL,
            gt_bbox_json TEXT DEFAULT '',
            orig_bbox_json TEXT NOT NULL,
            crop_box_json TEXT DEFAULT '',
            iou_before REAL,
            center_err_before REAL,

            -- Track B Stage 1
            zb_found INTEGER,
            zb_stage1_bbox_json TEXT DEFAULT '',
            zb_stage1_iou REAL,
            zb_stage1_desc TEXT DEFAULT '',
            zb_stage1_raw TEXT DEFAULT '',

            -- Round 1 & Round 2
            r1_action TEXT DEFAULT '',
            r1_bbox_json TEXT DEFAULT '',
            r1_iou_gt REAL,
            r1_confidence TEXT DEFAULT '',
            r1_reason TEXT DEFAULT '',
            r1_raw TEXT DEFAULT '',

            r2_action TEXT DEFAULT '',
            r2_edges_json TEXT DEFAULT '',
            r2_reason TEXT DEFAULT '',
            r2_raw TEXT DEFAULT '',

            -- Final geometry & GT scoring
            final_bbox_json TEXT DEFAULT '',
            guardrail_note TEXT DEFAULT '',
            iou_after REAL,
            delta_iou REAL,
            center_err_after REAL,
            area_ratio REAL,
            iou_with_orig REAL,
            center_shift_px REAL,
            delta_l REAL,
            delta_t REAL,
            delta_r REAL,
            delta_b REAL,

            -- Smart triage & rendered visuals
            needs_human_review INTEGER DEFAULT 0,
            triage_reason TEXT DEFAULT '',
            compare_path TEXT DEFAULT '',
            overlay_path TEXT DEFAULT '',
            context_path TEXT DEFAULT '',

            -- Human spot-check (strictly empty until user reviews)
            human_accept TEXT DEFAULT '',
            human_note TEXT DEFAULT '',
            updated_at TEXT DEFAULT ''
        )
        """
    )
    conn.commit()
    conn.close()


def main():
    ap = argparse.ArgumentParser(description="Prepare v4 multi-dataset 60 Track A + 20 Track B benchmark.")
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    for d in (RAW_CACHE, R1_DIR, BLIND_R1_DIR, ZB_DIR, BLIND_ZB_DIR):
        d.mkdir(parents=True, exist_ok=True)
    # Clean stale blind images
    for d in (BLIND_R1_DIR, BLIND_ZB_DIR):
        for old in d.glob("*.jpg"):
            old.unlink()

    print("[1/4] Collecting USC MCL Drone Expanded (15 Track A + 5 Track B)...", flush=True)
    usc_a, usc_b = collect_usc_expanded()
    print("[2/4] Collecting DUT Anti-UAV (15 Track A + 5 Track B)...", flush=True)
    dut_a, dut_b = collect_dut_anti_uav(rng)
    print("[3/4] Collecting VisDrone2019-DET val via HTTP Range (15 Track A + 5 Track B)...", flush=True)
    vd_a, vd_b = collect_visdrone(rng)
    print("[4/4] Collecting COCO 2017 val (8) + BDD100K val (7)...", flush=True)
    cb_a, cb_b = collect_coco_and_bdd(rng)

    all_a = usc_a + dut_a + vd_a + cb_a
    all_b = usc_b + dut_b + vd_b + cb_b

    init_db(V4_DB)
    conn = sqlite3.connect(V4_DB)

    track_a_entries = []
    for item in all_a:
        cid = f"trackA_{item['dataset']}_{item['frame_id']}"
        orig_img = Image.open(item["image_path"]).convert("RGB")
        crop_box = compute_square_crop(item["orig_bbox"], item["img_width"], item["img_height"])
        rendered = render_ruler_pair(
            orig_img, crop_box, item["orig_bbox"], "red_dashed", item["target_class"], "Left: Clean 1.6x"
        )
        out_p = R1_DIR / f"{cid}.jpg"
        rendered.save(out_p, quality=92)

        gt = item["gt_bbox"]
        ref_for_size = gt if gt is not None else item["orig_bbox"]
        iou_b = box_iou(item["orig_bbox"], gt) if gt is not None else None
        cerr_b = (
            round(
                math.hypot(
                    (item["orig_bbox"][0] + item["orig_bbox"][2]) / 2.0 - (gt[0] + gt[2]) / 2.0,
                    (item["orig_bbox"][1] + item["orig_bbox"][3]) / 2.0 - (gt[1] + gt[3]) / 2.0,
                ),
                2,
            )
            if gt is not None
            else None
        )
        conn.execute(
            """
            INSERT INTO cases (
                case_id, track, dataset, frame_id, target_class, defect_type, size_bucket,
                scene_meta, image_path, img_width, img_height, gt_bbox_json, orig_bbox_json,
                crop_box_json, iou_before, center_err_before
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cid,
                "track_A",
                item["dataset"],
                item["frame_id"],
                item["target_class"],
                item["defect_type"],
                size_bucket(ref_for_size),
                item["scene_meta"],
                item["image_path"],
                item["img_width"],
                item["img_height"],
                json.dumps(gt) if gt is not None else "",
                json.dumps(item["orig_bbox"]),
                json.dumps(crop_box),
                iou_b,
                cerr_b,
            ),
        )
        track_a_entries.append((cid, out_p, item["target_class"]))

    track_b_entries = []
    for item in all_b:
        cid = f"trackB_{item['dataset']}_{item['frame_id']}"
        orig_img = Image.open(item["image_path"]).convert("RGB")
        rendered = render_fullframe_ruler(orig_img, item["target_class"])
        out_p = ZB_DIR / f"{cid}.jpg"
        rendered.save(out_p, quality=92)

        gt = item["gt_bbox"]
        ref_for_size = gt if gt is not None else item["orig_bbox"]
        conn.execute(
            """
            INSERT INTO cases (
                case_id, track, dataset, frame_id, target_class, defect_type, size_bucket,
                scene_meta, image_path, img_width, img_height, gt_bbox_json, orig_bbox_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cid,
                "track_B",
                item["dataset"],
                item["frame_id"],
                item["target_class"],
                "zero_box",
                size_bucket(ref_for_size),
                item["scene_meta"],
                item["image_path"],
                item["img_width"],
                item["img_height"],
                json.dumps(gt) if gt is not None else "",
                json.dumps(item["orig_bbox"]),
            ),
        )
        track_b_entries.append((cid, out_p, item["target_class"]))

    conn.commit()
    conn.close()

    # Independently shuffle blind folders + generate zero-leakage blind manifests
    rng_a = random.Random(args.seed + 101)
    rng_a.shuffle(track_a_entries)
    blind_r1_key = {}
    blind_r1_manifest = {}
    for i, (cid, src_p, tcls) in enumerate(track_a_entries, 1):
        alias = f"sample_{i:02d}"
        (BLIND_R1_DIR / f"{alias}.jpg").write_bytes(src_p.read_bytes())
        blind_r1_key[alias] = cid
        blind_r1_manifest[alias] = {"target_class": tcls}
    (BLIND_R1_DIR / "blind_manifest.json").write_text(
        json.dumps(blind_r1_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rng_b = random.Random(args.seed + 202)
    rng_b.shuffle(track_b_entries)
    blind_zb_key = {}
    blind_zb_manifest = {}
    for i, (cid, src_p, tcls) in enumerate(track_b_entries, 1):
        alias = f"zb_{i:02d}"
        (BLIND_ZB_DIR / f"{alias}.jpg").write_bytes(src_p.read_bytes())
        blind_zb_key[alias] = cid
        blind_zb_manifest[alias] = {"target_class": tcls}
    (BLIND_ZB_DIR / "blind_manifest.json").write_text(
        json.dumps(blind_zb_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    BLIND_KEY_PATH.write_text(
        json.dumps({"blind_r1": blind_r1_key, "blind_zerobox": blind_zb_key}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Prepared Track A: {len(track_a_entries)} frames -> {BLIND_R1_DIR}")
    print(f"Prepared Track B: {len(track_b_entries)} zero-box frames -> {BLIND_ZB_DIR}")
    print(f"Initialized SQLite: {V4_DB}")


if __name__ == "__main__":
    main()
