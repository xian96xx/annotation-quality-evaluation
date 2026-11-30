"""Prepare Track A (15-frame auto-refine) and Track B (5-frame zero-box) sets for v3_auto_refine.

Reads v2_vlm_judge/results/review_log.sqlite strictly read-only (never touches v1 or v2 files).
Generates:
  - Track A (15 frames): 1.6x square Bicubic crops (512x512 clean | 552x552 0~100 ruler + 10x10 grid + 1px red dashed original box)
  - Track B (5 frames) : 1280x720 full-frame with 0~100 outer X/Y rulers + faint 10x10 grid (zero initial box)
  - Independently shuffled double-blind folders (blind_r1/ and blind_zerobox/) with secret key stored in blind_key.json
  - Initialized SQLite database v3_auto_refine/results/accept_log.sqlite (all human acceptance columns empty)
"""

import argparse
import json
import random
import sqlite3
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

V3_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = V3_ROOT.parent
V2_ROOT = REPO_ROOT / "v2_vlm_judge"
V2_DB = V2_ROOT / "results" / "review_log.sqlite"

DATASET_DIR = V3_ROOT / "dataset"
R1_DIR = DATASET_DIR / "trackA_r1"
BLIND_R1_DIR = DATASET_DIR / "blind_r1"
ZB_DIR = DATASET_DIR / "trackB_stage1"
BLIND_ZB_DIR = DATASET_DIR / "blind_zerobox"
BLIND_KEY_PATH = DATASET_DIR / "blind_key.json"
V3_DB = V3_ROOT / "results" / "accept_log.sqlite"

EXPAND_FACTOR = 1.6
TILE_SIZE = 512
AXIS_PAD = 32
RIGHT_PAD = 8

# Representative 15-frame Track A selection spanning 4 explicit buckets
TRACK_A_PLAN = [
    # 极小目标框过宽 (<80px, 5 frames)
    ("Drone_garden_f1756", "极小目标框过宽"),
    ("Drone_garden_f1591", "极小目标框过宽"),
    ("Drone_garden_f1246", "极小目标框过宽"),
    ("Drone_garden_f1261", "极小目标框过宽"),
    ("Drone_garden_f1396", "极小目标框过宽"),
    # 细部漏包/切边 (4 frames)
    ("Drone_garden_f0796", "细部漏包/切边"),
    ("Drone_garden_f0976", "细部漏包/切边"),
    ("Drone_test_f0871", "细部漏包/切边"),
    ("Drone_test_f1156", "细部漏包/切边"),
    # 复杂背景/遮挡/漂移 (2 frames)
    ("Drone_frames_f0136", "复杂背景/遮挡/漂移"),
    ("Drone_test_f0571", "复杂背景/遮挡/漂移"),
    # 原本合格正常对照帧 (4 frames)
    ("Drone_garden_f0136", "正常对照"),
    ("Drone_test_f0106", "正常对照"),
    ("Drone_garden_f0166", "正常对照"),
    ("Drone_frames_f0271", "正常对照"),
]

# Representative 5-frame Track B selection spanning regular -> medium -> small -> tiny (zero initial box)
TRACK_B_PLAN = [
    ("Drone_frames_f0271", "零框-常规目标"),
    ("Drone_garden_f0796", "零框-逆光中大目标"),
    ("Drone_test_f0106", "零框-暗树冠中目标"),
    ("Drone_garden_f0136", "零框-蓝天小目标"),
    ("Drone_garden_f1261", "零框-逆光极小目标"),
]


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


def compute_square_crop(bbox: list[float], img_w: int, img_h: int, factor: float = EXPAND_FACTOR) -> list[int]:
    """Square 1.6x crop around bbox center, preserving 1:1 aspect ratio and image boundaries."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = min(float(min(img_w, img_h)), max(bw, bh) * factor)
    # Ensure minimum 32px crop so ultra-tiny boxes still have clean context
    side = max(side, min(32.0, float(min(img_w, img_h))))

    left = cx - side / 2.0
    top = cy - side / 2.0
    if left < 0:
        left = 0.0
    if top < 0:
        top = 0.0
    if left + side > img_w:
        left = max(0.0, img_w - side)
    if top + side > img_h:
        top = max(0.0, img_h - side)
    right = min(float(img_w), left + side)
    bottom = min(float(img_h), top + side)
    return [int(round(left)), int(round(top)), int(round(right)), int(round(bottom))]


def bbox_px_to_100(bbox_px: list[float], crop_box: list[int]) -> list[float]:
    cx1, cy1, cx2, cy2 = crop_box
    cw = max(1.0, cx2 - cx1)
    ch = max(1.0, cy2 - cy1)
    return [
        round((bbox_px[0] - cx1) / cw * 100.0, 2),
        round((bbox_px[1] - cy1) / ch * 100.0, 2),
        round((bbox_px[2] - cx1) / cw * 100.0, 2),
        round((bbox_px[3] - cy1) / ch * 100.0, 2),
    ]


def bbox_100_to_px(box_100: list[float], crop_box: list[int], img_w: int, img_h: int) -> list[float]:
    cx1, cy1, cx2, cy2 = crop_box
    cw = max(1.0, cx2 - cx1)
    ch = max(1.0, cy2 - cy1)
    x1 = max(0.0, min(float(img_w), cx1 + (box_100[0] / 100.0) * cw))
    y1 = max(0.0, min(float(img_h), cy1 + (box_100[1] / 100.0) * ch))
    x2 = max(0.0, min(float(img_w), cx1 + (box_100[2] / 100.0) * cw))
    y2 = max(0.0, min(float(img_h), cy1 + (box_100[3] / 100.0) * ch))
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def draw_dashed_rect(draw: ImageDraw.ImageDraw, rect: tuple[int, int, int, int], color, dash: int = 6, gap: int = 4):
    x1, y1, x2, y2 = rect
    step = dash + gap
    for x in range(x1, x2 + 1, step):
        ex = min(x2, x + dash - 1)
        draw.line([(x, y1), (ex, y1)], fill=color, width=1)
        draw.line([(x, y2), (ex, y2)], fill=color, width=1)
    for y in range(y1, y2 + 1, step):
        ey = min(y2, y + dash - 1)
        draw.line([(x1, y), (x1, ey)], fill=color, width=1)
        draw.line([(x2, y), (x2, ey)], fill=color, width=1)


def render_ruler_panel(
    tile_rgb: Image.Image,
    box_100: list[float] | None = None,
    box_color=(255, 52, 48, 240),
    dashed: bool = True,
    second_box_100: list[float] | None = None,
    second_color=(0, 230, 118, 245),
) -> Image.Image:
    """Wrap any RGB tile with 0..100 outer X/Y numeric rulers and a faint 10x10 interior grid."""
    tw, th = tile_rgb.size
    base = tile_rgb.convert("RGBA")
    overlay = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    # Interior translucent 10x10 grid (highlight 50 centerline slightly)
    for k in range(1, 10):
        px = round(tw * k / 10.0)
        py = round(th * k / 10.0)
        col = (255, 245, 160, 95) if k == 5 else (255, 255, 255, 68)
        od.line([(px, 0), (px, th - 1)], fill=col, width=1)
        od.line([(0, py), (tw - 1, py)], fill=col, width=1)

    def _to_rect(b100):
        x1 = max(0, min(tw - 1, round(b100[0] / 100.0 * (tw - 1))))
        y1 = max(0, min(th - 1, round(b100[1] / 100.0 * (th - 1))))
        x2 = max(x1 + 1, min(tw - 1, round(b100[2] / 100.0 * (tw - 1))))
        y2 = max(y1 + 1, min(th - 1, round(b100[3] / 100.0 * (th - 1))))
        return (x1, y1, x2, y2)

    if box_100 is not None:
        r = _to_rect(box_100)
        if dashed:
            draw_dashed_rect(od, r, color=box_color, dash=6, gap=4)
        else:
            od.rectangle(r, outline=box_color, width=1)

    if second_box_100 is not None:
        r2 = _to_rect(second_box_100)
        od.rectangle(r2, outline=second_color, width=1)

    gridded = Image.alpha_composite(base, overlay).convert("RGB")

    # Outer numeric axis margins
    out_w = AXIS_PAD + tw + RIGHT_PAD
    out_h = AXIS_PAD + th + RIGHT_PAD
    panel = Image.new("RGB", (out_w, out_h), (22, 27, 34))
    panel.paste(gridded, (AXIS_PAD, AXIS_PAD))
    pd = ImageDraw.Draw(panel)
    font = load_font(11)

    # X axis ticks (0..100, step 5 minor, step 10 major + label)
    for v in range(0, 101, 5):
        x = AXIS_PAD + round(v / 100.0 * (tw - 1))
        if v % 10 == 0:
            pd.line([(x, AXIS_PAD - 7), (x, AXIS_PAD - 1)], fill=(210, 220, 235), width=1)
            lbl = str(v)
            tb = pd.textbbox((0, 0), lbl, font=font)
            lw = tb[2] - tb[0]
            tx = max(AXIS_PAD - 4, min(out_w - lw - 1, x - lw // 2))
            pd.text((tx, 7), lbl, fill=(225, 234, 246), font=font)
        else:
            pd.line([(x, AXIS_PAD - 4), (x, AXIS_PAD - 1)], fill=(130, 145, 165), width=1)

    # Y axis ticks (0..100)
    for v in range(0, 101, 5):
        y = AXIS_PAD + round(v / 100.0 * (th - 1))
        if v % 10 == 0:
            pd.line([(AXIS_PAD - 7, y), (AXIS_PAD - 1, y)], fill=(210, 220, 235), width=1)
            lbl = str(v)
            tb = pd.textbbox((0, 0), lbl, font=font)
            lh = tb[3] - tb[1]
            ty = max(AXIS_PAD - 4, min(out_h - lh - 2, y - lh // 2 - 1))
            pd.text((3, ty), lbl, fill=(225, 234, 246), font=font)
        else:
            pd.line([(AXIS_PAD - 4, y), (AXIS_PAD - 1, y)], fill=(130, 145, 165), width=1)

    pd.text((4, 6), "y\\x", fill=(148, 163, 184), font=font)
    return panel


def render_side_by_side_ruler(
    orig_rgb: Image.Image,
    crop_box: list[int],
    box_100: list[float] | None,
    box_color=(255, 52, 48, 240),
    dashed: bool = True,
    left_title: str = "Left: Clean 1.6x Crop (No Box)",
    out_path: Path | None = None,
) -> Image.Image:
    clean_tile = orig_rgb.crop(tuple(crop_box)).resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BICUBIC)
    right_panel = render_ruler_panel(clean_tile, box_100=box_100, box_color=box_color, dashed=dashed)

    gap = 8
    total_w = TILE_SIZE + gap + right_panel.width
    total_h = right_panel.height
    canvas = Image.new("RGB", (total_w, total_h), (22, 27, 34))
    canvas.paste(clean_tile, (0, AXIS_PAD))
    canvas.paste(right_panel, (TILE_SIZE + gap, 0))

    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), left_title, fill=(225, 234, 246), font=load_font(13))
    draw.line([(TILE_SIZE + gap // 2, 0), (TILE_SIZE + gap // 2, total_h - 1)], fill=(65, 76, 94), width=1)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, quality=94)
    return canvas


def render_full_frame_ruler(orig_rgb: Image.Image, out_path: Path):
    """Render 1280x720 full frame with 0..100 X/Y outer rulers and faint 10x10 grid (zero box)."""
    resized = orig_rgb.resize((1280, 720), Image.Resampling.BICUBIC)
    panel = render_ruler_panel(resized, box_100=None)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(out_path, quality=93)


def init_v3_db(db_path: Path, cases: list[dict]):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS cases (
                case_id TEXT PRIMARY KEY,
                track TEXT NOT NULL,
                frame_id TEXT NOT NULL,
                bucket TEXT NOT NULL,
                image_path TEXT NOT NULL,
                img_width INTEGER NOT NULL,
                img_height INTEGER NOT NULL,
                orig_bbox_json TEXT NOT NULL,
                crop_box_json TEXT DEFAULT '[]',
                zb_found INTEGER,
                zb_stage1_bbox_json TEXT DEFAULT '',
                zb_stage1_iou REAL,
                zb_stage1_desc TEXT DEFAULT '',
                zb_stage1_raw TEXT DEFAULT '',
                r1_action TEXT DEFAULT '',
                r1_bbox_json TEXT DEFAULT '',
                r1_conf TEXT DEFAULT '',
                r1_reason TEXT DEFAULT '',
                r1_raw TEXT DEFAULT '',
                r2_action TEXT DEFAULT '',
                final_bbox_json TEXT DEFAULT '',
                r2_conf TEXT DEFAULT '',
                r2_reason TEXT DEFAULT '',
                r2_raw TEXT DEFAULT '',
                guardrail_note TEXT DEFAULT '',
                delta_l REAL,
                delta_t REAL,
                delta_r REAL,
                delta_b REAL,
                area_ratio REAL,
                iou_with_orig REAL,
                center_shift_px REAL,
                compare_path TEXT DEFAULT '',
                overlay_path TEXT DEFAULT '',
                context_path TEXT DEFAULT '',
                human_accept TEXT DEFAULT '',
                human_note TEXT DEFAULT '',
                updated_at TEXT DEFAULT ''
            );
            """
        )
        for c in cases:
            conn.execute(
                """
                INSERT INTO cases (
                    case_id, track, frame_id, bucket, image_path,
                    img_width, img_height, orig_bbox_json, crop_box_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(case_id) DO UPDATE SET
                    track = excluded.track,
                    frame_id = excluded.frame_id,
                    bucket = excluded.bucket,
                    image_path = excluded.image_path,
                    img_width = excluded.img_width,
                    img_height = excluded.img_height,
                    orig_bbox_json = excluded.orig_bbox_json,
                    crop_box_json = excluded.crop_box_json
                """,
                (
                    c["case_id"],
                    c["track"],
                    c["frame_id"],
                    c["bucket"],
                    c["image_path"],
                    c["img_width"],
                    c["img_height"],
                    json.dumps(c["orig_bbox"]),
                    json.dumps(c["crop_box"]),
                ),
            )
        conn.commit()
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser(description="Prepare v3_auto_refine Track A (15) & Track B (5) datasets.")
    ap.add_argument("--seed", type=int, default=20261130, help="Shuffle seed for double-blind folders.")
    args = ap.parse_args()

    if not V2_DB.exists():
        raise SystemExit(f"Error: v2 SQLite DB not found: {V2_DB}")

    conn = sqlite3.connect(V2_DB)
    conn.row_factory = sqlite3.Row
    try:
        v2_frames = {r["frame_id"]: dict(r) for r in conn.execute("SELECT * FROM frames").fetchall()}
    finally:
        conn.close()

    for d in (R1_DIR, BLIND_R1_DIR, ZB_DIR, BLIND_ZB_DIR):
        d.mkdir(parents=True, exist_ok=True)

    cases = []
    track_a_cases = []
    track_b_cases = []

    # Prepare Track A (15 frames with 1.6x ruler crops)
    for fid, bucket in TRACK_A_PLAN:
        row = v2_frames[fid]
        img_abs = (V2_ROOT / row["image_path"]).resolve()
        orig_bbox = [float(v) for v in json.loads(row["boxes_json"])[0]["bbox"]]
        with Image.open(img_abs) as raw:
            rgb = raw.convert("RGB")
            img_w, img_h = rgb.size
            crop_box = compute_square_crop(orig_bbox, img_w, img_h, EXPAND_FACTOR)
            orig_100 = bbox_px_to_100(orig_bbox, crop_box)
            out_r1 = R1_DIR / f"trackA_{fid}.jpg"
            render_side_by_side_ruler(
                rgb,
                crop_box,
                box_100=orig_100,
                box_color=(255, 52, 48, 240),
                dashed=True,
                left_title="Left: Clean 1.6x Crop (No Box)",
                out_path=out_r1,
            )

        c = {
            "case_id": f"trackA_{fid}",
            "track": "track_A",
            "frame_id": fid,
            "bucket": bucket,
            "image_path": str(img_abs),
            "img_width": img_w,
            "img_height": img_h,
            "orig_bbox": orig_bbox,
            "crop_box": crop_box,
        }
        cases.append(c)
        track_a_cases.append(c)

    # Prepare Track B (5 frames full-frame with 0~100 ruler, zero initial box)
    for fid, bucket in TRACK_B_PLAN:
        row = v2_frames[fid]
        img_abs = (V2_ROOT / row["image_path"]).resolve()
        orig_bbox = [float(v) for v in json.loads(row["boxes_json"])[0]["bbox"]]
        with Image.open(img_abs) as raw:
            rgb = raw.convert("RGB")
            img_w, img_h = rgb.size
            out_zb = ZB_DIR / f"trackB_{fid}.jpg"
            render_full_frame_ruler(rgb, out_zb)

        c = {
            "case_id": f"trackB_{fid}",
            "track": "track_B",
            "frame_id": fid,
            "bucket": bucket,
            "image_path": str(img_abs),
            "img_width": img_w,
            "img_height": img_h,
            "orig_bbox": orig_bbox,
            "crop_box": [],
        }
        cases.append(c)
        track_b_cases.append(c)

    # Create independently shuffled anonymous blind copies (no leakage in stdout!)
    rng_a = random.Random(args.seed)
    order_a = list(track_a_cases)
    rng_a.shuffle(order_a)
    blind_r1_map = {}
    for i, c in enumerate(order_a, 1):
        alias = f"sample_{i:02d}"
        (BLIND_R1_DIR / f"{alias}.jpg").write_bytes((R1_DIR / f"{c['case_id']}.jpg").read_bytes())
        blind_r1_map[alias] = c["case_id"]

    rng_b = random.Random(args.seed + 31337)
    order_b = list(track_b_cases)
    rng_b.shuffle(order_b)
    blind_zb_map = {}
    for i, c in enumerate(order_b, 1):
        alias = f"zb_{i:02d}"
        (BLIND_ZB_DIR / f"{alias}.jpg").write_bytes((ZB_DIR / f"{c['case_id']}.jpg").read_bytes())
        blind_zb_map[alias] = c["case_id"]

    BLIND_KEY_PATH.write_text(
        json.dumps(
            {
                "note": "Secret blind mapping for v3_auto_refine. Do not inspect during blind passes.",
                "blind_r1": blind_r1_map,
                "blind_zerobox": blind_zb_map,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    init_v3_db(V3_DB, cases)
    print(f"Prepared Track A: {len(track_a_cases)} ruler crops -> {BLIND_R1_DIR} (sample_01..sample_{len(track_a_cases):02d})")
    print(f"Prepared Track B: {len(track_b_cases)} zero-box full-frame rulers -> {BLIND_ZB_DIR} (zb_01..zb_{len(track_b_cases):02d})")
    print(f"Initialized SQLite: {V3_DB}")


if __name__ == "__main__":
    main()
