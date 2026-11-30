"""Prepare v2 visual inputs (full_frame & crop_context), selected_frames.csv, and review_log.sqlite.

Adapts v1's rule checks (frameguard-case/demo.py & tracking-case/review_candidates.py) read-only,
and supports either local datasets (--data-dir) or on-demand HTTP Range fetching from the official
USC MCL Drone Dataset archive referenced in v1 (tracking-case/fetch_public_reference.py).
"""

import argparse
import csv
import importlib.util
import io
import json
import sqlite3
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

V2_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = V2_ROOT.parent
DEFAULT_RAW_USC = V2_ROOT / "dataset" / "raw_usc"
CSV_PATH = V2_ROOT / "dataset" / "selected_frames.csv"
DB_PATH = V2_ROOT / "results" / "review_log.sqlite"
FULL_DIR = V2_ROOT / "dataset" / "visual_inputs" / "full_frame"
CROP_DIR = V2_ROOT / "dataset" / "visual_inputs" / "crop_context"

# Official USC MCL Drone Dataset archive URL & size (exact same source as v1 fetch_public_reference.py)
USC_ZIP_URL = "https://huggingface.co/datasets/uscmcl/MCL_drone_dataset/resolve/main/usc%20drone-001.zip"
USC_ZIP_SIZE = 3947630639
# Visually verified top-left (x, y, w, h) 1920x1080 sequences without privacy-flagged people frames
DEFAULT_USC_SEQUENCES = ("Drone_frames", "Drone_garden", "Drone_test")
USC_STRIDE = 15

CSV_FIELDS = [
    "frame_id",
    "image_path",
    "full_frame_path",
    "crop_context_path",
    "v1_rule_alert",
    "v1_rule_detail",
    "scene_type",
    "human_verdict",
    "human_defect_type",
    "vlm_full_error",
    "vlm_crop_error",
    "human_note",
]


def load_v1_module(rel_path: str, name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load v1 module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RangeReader(io.RawIOBase):
    """HTTP Range reader adapted from v1 tracking-case/fetch_public_reference.py."""

    def __init__(self, url: str = USC_ZIP_URL, size: int = USC_ZIP_SIZE):
        self.url = url
        self.size = size
        self.pos = 0
        self.start = -1
        self.cache = b""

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
        if n < 0:
            n = self.size - self.pos
        if n == 0:
            return b""
        if self.start <= self.pos and self.pos + n <= self.start + len(self.cache):
            i = self.pos - self.start
            self.pos += n
            return self.cache[i : i + n]
        start = self.pos
        end = min(self.size - 1, start + max(n, 524288) - 1)
        last_err = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    self.url,
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "User-Agent": "v2-vlm-judge/1.0",
                    },
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    if resp.status != 206:
                        raise ValueError(f"Expected HTTP 206, got {resp.status}")
                    data = resp.read()
                if len(data) != end - start + 1:
                    raise ValueError("HTTP Range size mismatch")
                self.start = start
                self.cache = data
                self.pos += n
                return data[:n]
            except (OSError, ValueError) as exc:
                last_err = exc
                time.sleep(attempt + 1)
        raise RuntimeError(
            "Unable to pull USC MCL archive via HTTP Range. "
            f"Please place local frames under {DEFAULT_RAW_USC} or pass --data-dir."
        ) from last_err


def parse_usc_groundtruth(text: str) -> list[list[float]]:
    boxes = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [float(v) for v in line.replace("\t", ",").split(",")]
        if len(parts) != 4:
            continue
        x, y, w, h = parts
        boxes.append([x, y, x + w, y + h])
    return boxes


def eval_v1_rules(
    boxes_xyxy: list[list[float] | None],
    anchors: dict[int, list[float]],
    width: int,
    height: int,
    occluded_list: list[bool | None] | None = None,
    external_rules: dict[int, dict] | None = None,
) -> list[tuple[int, str]]:
    """Run v1 frameguard-case/demo.py and tracking-case/review_candidates.py rules."""
    fg_demo = load_v1_module("frameguard-case/demo.py", "v1_frameguard_demo")
    rc_mod = load_v1_module("tracking-case/review_candidates.py", "v1_review_candidates")

    # 1. FrameGuard demo.py rules (invalid_geometry, out_of_bounds, large_jump > 120px)
    fg_issues: dict[int, list[str]] = {}
    valid_seq_boxes = []
    valid_seq_map = []
    for idx, box in enumerate(boxes_xyxy):
        if box is None:
            fg_issues.setdefault(idx, []).append("missing_box")
        else:
            valid_seq_boxes.append(box)
            valid_seq_map.append(idx)

    for seq_i, issue_type, status in fg_demo.inspect(valid_seq_boxes, width=width, height=height):
        orig_idx = valid_seq_map[seq_i]
        fg_issues.setdefault(orig_idx, []).append(f"{issue_type}({status})")

    # 2. tracking-case/review_candidates.py height-shrinkage candidate rule
    rc_map: dict[int, dict] = {}
    if external_rules is not None:
        rc_map = external_rules
    elif len(anchors) >= 2:
        frames_payload = []
        for idx, box in enumerate(boxes_xyxy):
            occ = occluded_list[idx] if occluded_list is not None else None
            frames_payload.append({"index": idx, "bbox": box, "occluded": occ})
        for row in rc_mod.candidates(frames_payload, anchors, width, height):
            rc_map[row["index"]] = row

    results = []
    for idx in range(len(boxes_xyxy)):
        fg_list = fg_issues.get(idx, [])
        rc = rc_map.get(idx)
        rc_alert = rc is not None and rc.get("status") == "review"
        alert = 1 if (fg_list or rc_alert) else 0

        fg_str = ",".join(fg_list) if fg_list else "none"
        if rc is None:
            rc_str = "n/a"
        else:
            ratio_part = f",ratio={rc['height_ratio']}" if rc.get("height_ratio") not in (None, "") else ""
            rc_str = f"{rc.get('status', '')}({rc.get('reason', '')}{ratio_part})"
        results.append((alert, f"frameguard:{fg_str} | candidate:{rc_str}"))
    return results


def load_v1_rules_csv(path: Path) -> dict[int, dict]:
    out = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out[int(row["index"])] = {
                "status": row.get("status", ""),
                "reason": row.get("reason", ""),
                "height_ratio": row.get("height_ratio", ""),
            }
    return out


def find_frame_image(img_dir: Path, frame_one_based: int) -> Path | None:
    zero_based = frame_one_based - 1
    candidates = [
        f"{frame_one_based:04d}.jpg",
        f"{frame_one_based:04d}.png",
        f"{frame_one_based:05d}.jpg",
        f"{frame_one_based:06d}.jpg",
        f"frame_{frame_one_based:04d}.jpg",
        f"frame_{frame_one_based:04d}.png",
        f"{zero_based:04d}.jpg",
        f"{zero_based:04d}.png",
        f"frame_{zero_based:04d}.jpg",
    ]
    for name in candidates:
        p = img_dir / name
        if p.exists():
            return p
    return None


def collect_from_v1_json(json_path: Path, data_dir: Path, external_rules: dict[int, dict] | None) -> list[dict]:
    data = json.loads(json_path.read_text(encoding="utf-8-sig"))
    width = int(data["width"])
    height = int(data["height"])
    anchors = {int(k): v for k, v in data["anchors"].items()}
    frames = data["frames"]
    boxes = [f.get("bbox") for f in frames]
    occs = [f.get("occluded") for f in frames]

    # Map original frame indices into contiguous sequence for v1 rule evaluation
    fg_demo = load_v1_module("frameguard-case/demo.py", "v1_frameguard_demo")
    rc_mod = load_v1_module("tracking-case/review_candidates.py", "v1_review_candidates")
    rc_map = external_rules if external_rules is not None else {
        r["index"]: r for r in rc_mod.candidates(frames, anchors, width, height)
    }

    fg_issues: dict[int, list[str]] = {}
    valid_boxes, valid_idx = [], []
    for f in frames:
        i = f["index"]
        b = f.get("bbox")
        if b is None:
            fg_issues.setdefault(i, []).append("missing_box")
        else:
            valid_boxes.append(b)
            valid_idx.append(i)
    for seq_i, issue_type, status in fg_demo.inspect(valid_boxes, width=width, height=height):
        fg_issues.setdefault(valid_idx[seq_i], []).append(f"{issue_type}({status})")

    seq_name = json_path.stem
    records = []
    for f, box, _occ in zip(frames, boxes, occs):
        idx = int(f["index"])
        frame_one_based = idx + 1
        img_path = find_frame_image(data_dir, frame_one_based)
        if img_path is None and (data_dir / "img").is_dir():
            img_path = find_frame_image(data_dir / "img", frame_one_based)
        if img_path is None:
            continue
        fg_list = fg_issues.get(idx, [])
        rc = rc_map.get(idx)
        alert = 1 if (fg_list or (rc and rc.get("status") == "review")) else 0
        fg_str = ",".join(fg_list) if fg_list else "none"
        rc_str = (
            f"{rc['status']}({rc['reason']}" + (f",ratio={rc['height_ratio']})" if rc.get("height_ratio") not in (None, "") else ")")
            if rc
            else "n/a"
        )
        records.append(
            {
                "frame_id": f"{seq_name}_f{frame_one_based:04d}",
                "sequence": seq_name,
                "frame_number": frame_one_based,
                "bbox": box,
                "image_path": img_path,
                "zip_member": None,
                "v1_rule_alert": alert,
                "v1_rule_detail": f"frameguard:{fg_str} | candidate:{rc_str}",
            }
        )
    return records


def collect_from_local_usc(data_dir: Path, external_rules: dict[int, dict] | None) -> list[dict]:
    gt_files = []
    if (data_dir / "groundtruth_rect.txt").exists():
        gt_files.append(data_dir / "groundtruth_rect.txt")
    else:
        gt_files.extend(sorted(data_dir.glob("*/img/groundtruth_rect.txt")))
        gt_files.extend(sorted(data_dir.glob("*/groundtruth_rect.txt")))

    records = []
    seen = set()
    for gt_path in gt_files:
        gt_path = gt_path.resolve()
        if gt_path in seen:
            continue
        seen.add(gt_path)
        img_dir = gt_path.parent
        seq_name = img_dir.parent.name if img_dir.name == "img" else img_dir.name
        boxes = parse_usc_groundtruth(gt_path.read_text(encoding="utf-8-sig"))
        if not boxes:
            continue
        # Inspect first available image for real width/height
        width, height = 1920, 1080
        for idx in range(len(boxes)):
            p = find_frame_image(img_dir, 1 + idx * USC_STRIDE)
            if p is not None:
                with Image.open(p) as im:
                    width, height = im.size
                break

        # Mirror v1 three-anchor cadence: every even sparse index (frames 1, 31, 61, ...) as anchors
        anchors = {i: boxes[i] for i in range(0, len(boxes), 2) if boxes[i][2] > boxes[i][0] and boxes[i][3] > boxes[i][1]}
        rule_out = eval_v1_rules(boxes, anchors, width, height, external_rules=external_rules)

        for idx, (box, (alert, detail)) in enumerate(zip(boxes, rule_out)):
            frame_one_based = 1 + idx * USC_STRIDE
            img_path = find_frame_image(img_dir, frame_one_based)
            if img_path is None:
                continue
            records.append(
                {
                    "frame_id": f"{seq_name}_f{frame_one_based:04d}",
                    "sequence": seq_name,
                    "frame_number": frame_one_based,
                    "bbox": box,
                    "image_path": img_path,
                    "zip_member": None,
                    "v1_rule_alert": alert,
                    "v1_rule_detail": detail,
                }
            )
    return records


def collect_from_remote_usc(
    cache_dir: Path,
    sequences: list[str],
    allow_fetch: bool,
) -> tuple[list[dict], zipfile.ZipFile | None]:
    """Read sparse groundtruth_rect.txt (from local cache or HTTP Range) and evaluate v1 rules."""
    zf = None
    records = []

    for seq in sequences:
        gt_local = cache_dir / seq / "img" / "groundtruth_rect.txt"
        if gt_local.exists():
            gt_text = gt_local.read_text(encoding="utf-8-sig")
        elif allow_fetch:
            if zf is None:
                print(f"[USC] Connecting to official archive via HTTP Range: {USC_ZIP_URL}")
                zf = zipfile.ZipFile(RangeReader())
            member = f"{seq}/img/groundtruth_rect.txt"
            data = zf.read(member)
            gt_local.parent.mkdir(parents=True, exist_ok=True)
            gt_local.write_bytes(data)
            gt_text = data.decode("utf-8-sig")
        else:
            continue

        boxes = parse_usc_groundtruth(gt_text)
        if not boxes:
            continue
        anchors = {i: boxes[i] for i in range(0, len(boxes), 2) if boxes[i][2] > boxes[i][0] and boxes[i][3] > boxes[i][1]}
        rule_out = eval_v1_rules(boxes, anchors, width=1920, height=1080)

        for idx, (box, (alert, detail)) in enumerate(zip(boxes, rule_out)):
            frame_one_based = 1 + idx * USC_STRIDE
            img_name = f"{frame_one_based:04d}.jpg"
            img_local = cache_dir / seq / "img" / img_name
            records.append(
                {
                    "frame_id": f"{seq}_f{frame_one_based:04d}",
                    "sequence": seq,
                    "frame_number": frame_one_based,
                    "bbox": box,
                    "image_path": img_local,
                    "zip_member": f"{seq}/img/{img_name}",
                    "v1_rule_alert": alert,
                    "v1_rule_detail": detail,
                }
            )
    return records, zf


def pick_evenly(items: list[dict], k: int) -> list[dict]:
    if k <= 0 or not items:
        return []
    if k >= len(items):
        return list(items)
    if k == 1:
        return [items[0]]
    step = (len(items) - 1) / (k - 1)
    chosen = []
    used = set()
    for i in range(k):
        idx = round(i * step)
        while idx in used and idx + 1 < len(items):
            idx += 1
        used.add(idx)
        chosen.append(items[idx])
    return chosen


def load_pinned_frame_ids(db_path: Path) -> set[str]:
    """Preserve frames that already have VLM runs or human reviews when expanding sample size."""
    if not db_path.exists():
        return set()
    conn = sqlite3.connect(db_path)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "frames" not in tables:
            return set()
        pinned = {
            r[0]
            for r in conn.execute(
                "SELECT frame_id FROM frames WHERE human_verdict != '' OR human_note != '' OR scene_type != ''"
            ).fetchall()
        }
        if "vlm_runs" in tables:
            pinned.update(r[0] for r in conn.execute("SELECT DISTINCT frame_id FROM vlm_runs").fetchall())
        return pinned
    finally:
        conn.close()


def balanced_sample(records: list[dict], limit: int, pinned_ids: set[str] | None = None) -> list[dict]:
    pinned_ids = pinned_ids or set()
    pinned = [r for r in records if r["frame_id"] in pinned_ids]
    pinned_alert = [r for r in pinned if r["v1_rule_alert"] == 1]
    pinned_clean = [r for r in pinned if r["v1_rule_alert"] == 0]

    rem_alerted = [r for r in records if r["v1_rule_alert"] == 1 and r["frame_id"] not in pinned_ids]
    rem_clean = [r for r in records if r["v1_rule_alert"] == 0 and r["frame_id"] not in pinned_ids]

    target_total = max(limit, len(pinned))
    target_alert = max(len(pinned_alert), min(len(pinned_alert) + len(rem_alerted), (target_total + 1) // 2))
    target_clean = max(len(pinned_clean), min(len(pinned_clean) + len(rem_clean), target_total - target_alert))

    if target_alert + target_clean < target_total:
        extra_alert = min(len(pinned_alert) + len(rem_alerted) - target_alert, target_total - (target_alert + target_clean))
        target_alert += extra_alert
    if target_alert + target_clean < target_total:
        extra_clean = min(len(pinned_clean) + len(rem_clean) - target_clean, target_total - (target_alert + target_clean))
        target_clean += extra_clean

    selected = (
        pinned_alert
        + pick_evenly(rem_alerted, target_alert - len(pinned_alert))
        + pinned_clean
        + pick_evenly(rem_clean, target_clean - len(pinned_clean))
    )
    selected.sort(key=lambda r: (r["sequence"], r["frame_number"]))
    return selected


def load_font(size: int):
    for candidate in (
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_box_with_label(
    draw: ImageDraw.ImageDraw,
    bbox: list[float],
    label: str,
    img_w: int,
    img_h: int,
    line_width: int,
    font,
    color=(255, 42, 42),
):
    x1, y1, x2, y2 = [float(v) for v in bbox]
    # Clamp coordinates safely for rendering (even if box is out-of-bounds or invalid)
    cx1 = max(0, min(img_w - 1, round(x1)))
    cy1 = max(0, min(img_h - 1, round(y1)))
    cx2 = max(cx1 + 1, min(img_w - 1, round(x2)))
    cy2 = max(cy1 + 1, min(img_h - 1, round(y2)))

    draw.rectangle([cx1, cy1, cx2, cy2], outline=color, width=line_width)

    tb = draw.textbbox((0, 0), label, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_x, pad_y = 5, 2
    tag_w, tag_h = tw + pad_x * 2, th + pad_y * 2

    tag_x = max(0, min(img_w - tag_w, cx1))
    tag_y = cy1 - tag_h - 2
    if tag_y < 0:
        tag_y = min(img_h - tag_h, cy2 + 2)
    draw.rectangle([tag_x, tag_y, tag_x + tag_w, tag_y + tag_h], fill=color)
    draw.text((tag_x + pad_x, tag_y + pad_y), label, fill=(255, 255, 255), font=font)


def render_visual_inputs(img_path: Path, bbox: list[float] | None, full_out: Path, crop_out: Path):
    with Image.open(img_path) as raw:
        orig = raw.convert("RGB")
    w, h = orig.size

    # Group A: full_frame
    full_img = orig.copy()
    full_draw = ImageDraw.Draw(full_img)
    lw = max(2, round(min(w, h) / 360))
    font_full = load_font(max(14, round(min(w, h) / 55)))
    if bbox is not None:
        draw_box_with_label(full_draw, bbox, "box_1", w, h, lw, font_full)
    full_out.parent.mkdir(parents=True, exist_ok=True)
    full_img.save(full_out, quality=92)

    # Group B: crop_context (2.5x expanded crop zoomed + full-frame context thumbnail side-by-side)
    panel_h = 540
    header_h = 32
    pad = 12

    if bbox is not None and bbox[2] > bbox[0] and bbox[3] > bbox[1]:
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        crop_w = min(float(w), max(bw * 2.5, 160.0))
        crop_h = min(float(h), max(bh * 2.5, 160.0))

        left = cx - crop_w / 2.0
        top = cy - crop_h / 2.0
        if left < 0:
            left = 0.0
        if top < 0:
            top = 0.0
        if left + crop_w > w:
            left = max(0.0, w - crop_w)
        if top + crop_h > h:
            top = max(0.0, h - crop_h)
        right = min(float(w), left + crop_w)
        bottom = min(float(h), top + crop_h)

        crop_box = (int(round(left)), int(round(top)), int(round(right)), int(round(bottom)))
        cropped = orig.crop(crop_box)
        cw, ch = cropped.size
        scale = min(panel_h / ch, 840 / cw)
        new_cw, new_ch = max(1, round(cw * scale)), max(1, round(ch * scale))
        crop_zoomed = cropped.resize((new_cw, new_ch), Image.Resampling.LANCZOS)
        crop_draw = ImageDraw.Draw(crop_zoomed)
        local_bbox = [
            (x1 - crop_box[0]) * (new_cw / cw),
            (y1 - crop_box[1]) * (new_ch / ch),
            (x2 - crop_box[0]) * (new_cw / cw),
            (y2 - crop_box[1]) * (new_ch / ch),
        ]
        draw_box_with_label(crop_draw, local_bbox, "box_1", new_cw, new_ch, 2, load_font(15))
    else:
        scale = panel_h / h
        crop_zoomed = orig.resize((round(w * scale), panel_h), Image.Resampling.LANCZOS)

    # Right panel: full-frame thumbnail with bright red locator box
    thumb_w = 640
    thumb_scale = thumb_w / w
    thumb_h = max(1, round(h * thumb_scale))
    thumb = orig.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
    if bbox is not None:
        t_draw = ImageDraw.Draw(thumb)
        tb = [v * thumb_scale for v in bbox]
        tx1 = max(0, min(thumb_w - 1, round(tb[0])))
        ty1 = max(0, min(thumb_h - 1, round(tb[1])))
        tx2 = max(tx1 + 2, min(thumb_w - 1, round(tb[2])))
        ty2 = max(ty1 + 2, min(thumb_h - 1, round(tb[3])))
        t_draw.rectangle([tx1, ty1, tx2, ty2], outline=(255, 42, 42), width=3)

    body_h = max(crop_zoomed.height, thumb.height)
    canvas_w = pad + crop_zoomed.width + pad + thumb.width + pad
    canvas_h = header_h + body_h + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 26, 31))
    c_draw = ImageDraw.Draw(canvas)
    hdr_font = load_font(15)

    left_x = pad
    left_y = header_h + (body_h - crop_zoomed.height) // 2
    right_x = pad + crop_zoomed.width + pad
    right_y = header_h + (body_h - thumb.height) // 2

    canvas.paste(crop_zoomed, (left_x, left_y))
    canvas.paste(thumb, (right_x, right_y))

    c_draw.text((left_x, 7), "Left: 2.5x Expanded Crop (box_1)", fill=(235, 240, 248), font=hdr_font)
    c_draw.text((right_x, 7), "Right: Full-Frame Context", fill=(235, 240, 248), font=hdr_font)
    divider_x = pad + crop_zoomed.width + pad // 2
    c_draw.line([(divider_x, header_h), (divider_x, canvas_h - pad)], fill=(70, 78, 92), width=2)

    crop_out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(crop_out, quality=92)


def init_sqlite(db_path: Path, rows: list[dict]):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS frames (
                frame_id TEXT PRIMARY KEY,
                sequence TEXT DEFAULT '',
                frame_number INTEGER DEFAULT 0,
                boxes_json TEXT DEFAULT '[]',
                image_path TEXT NOT NULL,
                full_frame_path TEXT NOT NULL,
                crop_context_path TEXT NOT NULL,
                v1_rule_alert INTEGER NOT NULL,
                v1_rule_detail TEXT NOT NULL,
                scene_type TEXT DEFAULT '',
                human_verdict TEXT DEFAULT '',
                human_defect_type TEXT DEFAULT '',
                vlm_full_error TEXT DEFAULT '',
                vlm_crop_error TEXT DEFAULT '',
                human_note TEXT DEFAULT '',
                updated_at TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS vlm_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id TEXT NOT NULL REFERENCES frames(frame_id),
                mode TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                raw_response TEXT DEFAULT '',
                is_valid INTEGER,
                defect_type TEXT DEFAULT '',
                confidence TEXT DEFAULT '',
                reason TEXT DEFAULT '',
                parse_failed INTEGER NOT NULL DEFAULT 0,
                error_message TEXT DEFAULT '',
                latency_ms INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE(frame_id, mode, model)
            );
            """
        )

        # Keep table aligned with current batch while never deleting rows that already have reviews or VLM logs
        selected_ids = {r["frame_id"] for r in rows}
        existing_ids = {r[0] for r in conn.execute("SELECT frame_id FROM frames").fetchall()}
        stale = existing_ids - selected_ids
        for fid in stale:
            has_vlm = conn.execute("SELECT 1 FROM vlm_runs WHERE frame_id = ? LIMIT 1", (fid,)).fetchone()
            has_human = conn.execute(
                "SELECT 1 FROM frames WHERE frame_id = ? AND (human_verdict != '' OR human_note != '')",
                (fid,),
            ).fetchone()
            if not has_vlm and not has_human:
                conn.execute("DELETE FROM frames WHERE frame_id = ?", (fid,))

        for r in rows:
            boxes_json = json.dumps(
                [{"box_id": "box_1", "bbox": [round(float(v), 2) for v in r["bbox"]]}]
                if r["bbox"] is not None
                else [],
                ensure_ascii=False,
            )
            conn.execute(
                """
                INSERT INTO frames (
                    frame_id, sequence, frame_number, boxes_json,
                    image_path, full_frame_path, crop_context_path,
                    v1_rule_alert, v1_rule_detail,
                    scene_type, human_verdict, human_defect_type,
                    vlm_full_error, vlm_crop_error, human_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '', '', '', '', '', '')
                ON CONFLICT(frame_id) DO UPDATE SET
                    sequence = excluded.sequence,
                    frame_number = excluded.frame_number,
                    boxes_json = excluded.boxes_json,
                    image_path = excluded.image_path,
                    full_frame_path = excluded.full_frame_path,
                    crop_context_path = excluded.crop_context_path,
                    v1_rule_alert = excluded.v1_rule_alert,
                    v1_rule_detail = excluded.v1_rule_detail
                """,
                (
                    r["frame_id"],
                    r["sequence"],
                    r["frame_number"],
                    boxes_json,
                    r["image_path_rel"],
                    r["full_frame_rel"],
                    r["crop_context_rel"],
                    r["v1_rule_alert"],
                    r["v1_rule_detail"],
                ),
            )
        conn.commit()
    finally:
        conn.close()


def sync_csv_from_sqlite(db_path: Path, csv_path: Path):
    """Export selected_frames.csv directly from SQLite so existing human reviews are never overwritten."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM frames ORDER BY frame_id").fetchall()
    finally:
        conn.close()
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in CSV_FIELDS})


def rel_or_posix(path: Path) -> str:
    try:
        return path.resolve().relative_to(V2_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def main():
    ap = argparse.ArgumentParser(
        description="Sample frames, generate full_frame & crop_context images, and initialize CSV + SQLite."
    )
    ap.add_argument("--limit", type=int, default=60, help="Number of frames to sample (default: 60)")
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Local directory with frames & annotations (USC groundtruth_rect.txt or v1 review_candidates JSON).",
    )
    ap.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="Optional explicit annotation file (.json for v1 review_candidates format or groundtruth_rect.txt).",
    )
    ap.add_argument(
        "--v1-rules-csv",
        type=Path,
        default=None,
        help="Optional CSV output from tracking-case/review_candidates.py.",
    )
    ap.add_argument(
        "--sequences",
        type=str,
        default=",".join(DEFAULT_USC_SEQUENCES),
        help="Comma-separated USC sequences when pulling from official archive (default: Drone_frames,Drone_garden,Drone_test).",
    )
    ap.add_argument(
        "--no-fetch",
        action="store_true",
        help="Disable remote HTTP Range fetching from USC Hugging Face archive.",
    )
    args = ap.parse_args()

    if args.limit <= 0:
        ap.error("--limit must be a positive integer")

    external_rules = load_v1_rules_csv(args.v1_rules_csv) if args.v1_rules_csv else None
    zf = None
    records: list[dict] = []

    try:
        if args.data_dir is not None or args.annotations is not None:
            data_dir = args.data_dir if args.data_dir is not None else args.annotations.parent
            if not data_dir.exists():
                sys.exit(f"Error: --data-dir does not exist: {data_dir}")

            json_file = None
            if args.annotations and args.annotations.suffix.lower() == ".json":
                json_file = args.annotations
            elif args.annotations is None:
                for cand in sorted(data_dir.glob("*.json")):
                    try:
                        obj = json.loads(cand.read_text(encoding="utf-8-sig"))
                        if isinstance(obj, dict) and "frames" in obj and "anchors" in obj:
                            json_file = cand
                            break
                    except (OSError, ValueError):
                        continue

            if json_file is not None:
                records = collect_from_v1_json(json_file, data_dir, external_rules)
            else:
                records = collect_from_local_usc(data_dir, external_rules)

            if not records:
                sys.exit(
                    f"Error: No valid frames + annotations found in {data_dir}.\n"
                    "Expected either:\n"
                    "  1) USC sequence folder with groundtruth_rect.txt + 0001.jpg / 0016.jpg ...\n"
                    "  2) v1 review_candidates JSON (anchors + frames) + frame images."
                )
        else:
            seqs = [s.strip() for s in args.sequences.split(",") if s.strip()]
            records, zf = collect_from_remote_usc(DEFAULT_RAW_USC, seqs, allow_fetch=not args.no_fetch)
            if not records:
                sys.exit(
                    f"Error: No local USC data found in {DEFAULT_RAW_USC} and remote fetch disabled/failed.\n"
                    f"Place USC sequence folders under {DEFAULT_RAW_USC}/<Sequence>/img/ or run without --no-fetch."
                )

        pinned_ids = load_pinned_frame_ids(DB_PATH)
        selected = balanced_sample(records, args.limit, pinned_ids=pinned_ids)
        n_alert = sum(r["v1_rule_alert"] for r in selected)
        print(
            f"Candidate pool: {len(records)} frames | Selected: {len(selected)} "
            f"(v1_alert={n_alert}, v1_no_alert={len(selected) - n_alert}, pinned_existing={len(pinned_ids)})"
        )

        # Fetch only the selected JPEG frames on-demand if not yet cached locally
        for idx, r in enumerate(selected, 1):
            img_path: Path = r["image_path"]
            if not img_path.exists():
                if r["zip_member"] and not args.no_fetch:
                    if zf is None:
                        zf = zipfile.ZipFile(RangeReader())
                    img_path.parent.mkdir(parents=True, exist_ok=True)
                    img_path.write_bytes(zf.read(r["zip_member"]))
                else:
                    sys.exit(f"Error: Missing frame image: {img_path}")

            full_out = FULL_DIR / f"{r['frame_id']}.jpg"
            crop_out = CROP_DIR / f"{r['frame_id']}.jpg"
            if not (full_out.exists() and crop_out.exists()):
                render_visual_inputs(img_path, r["bbox"], full_out, crop_out)

            r["image_path_rel"] = rel_or_posix(img_path)
            r["full_frame_rel"] = rel_or_posix(full_out)
            r["crop_context_rel"] = rel_or_posix(crop_out)
            print(
                f"  [{idx}/{len(selected)}] {r['frame_id']} | v1_alert={r['v1_rule_alert']} | "
                f"{r['v1_rule_detail']}"
            )

        init_sqlite(DB_PATH, selected)
        sync_csv_from_sqlite(DB_PATH, CSV_PATH)
        print(f"\nDone!\n  CSV   : {CSV_PATH}\n  SQLite: {DB_PATH}\n  Images: {FULL_DIR.parent}")
    finally:
        if zf is not None:
            zf.close()


if __name__ == "__main__":
    main()
