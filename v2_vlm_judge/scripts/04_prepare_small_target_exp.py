"""Prepare isolated small-target ablation experiment inputs (Group A & Group B).

Selects from v2_vlm_judge/results/review_log.sqlite (read-only):
  - All small-target (<80px short side) FN frames missed by baseline crop_context (8 frames)
  - 4~5 human-verified normal frames (smallest targets first) as negative controls

Generates two isolated visual input sets under v2_vlm_judge/dataset/exp_small_target/:
  - clean_tight_pair/ : 1024x512 left=clean 1.4x Bicubic crop | right=1px dashed box + 4x4 grid
  - temporal_3frame/  : 2x2 grid of 384x384 Bicubic crops at exact same coordinates
                        (t-2 clean, t clean, t+2 clean, t 1px dashed box + 4x4 grid)
  - blind_A/ & blind_B/ : Independently shuffled anonymous copies (sample_01.jpg ..) for true
                          double-blind VLM review, with secret mapping stored in blind_key.json.
"""

import argparse
import importlib.util
import json
import random
import sqlite3
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

V2_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = V2_ROOT / "results" / "review_log.sqlite"
RAW_USC_DIR = V2_ROOT / "dataset" / "raw_usc"
EXP_ROOT = V2_ROOT / "dataset" / "exp_small_target"
GROUP_A_DIR = EXP_ROOT / "clean_tight_pair"
GROUP_B_DIR = EXP_ROOT / "temporal_3frame"
BLIND_A_DIR = EXP_ROOT / "blind_A"
BLIND_B_DIR = EXP_ROOT / "blind_B"
BLIND_KEY_PATH = EXP_ROOT / "blind_key.json"

EXPAND_FACTOR = 1.4
SEQ_MAX_FRAME = {
    "Drone_frames": 421,
    "Drone_garden": 2210,
    "Drone_test": 1179,
}


def load_prep_module():
    spec = importlib.util.spec_from_file_location(
        "v2_prep_mod", Path(__file__).resolve().parent / "01_prepare_inputs.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def select_experiment_samples(db_path: Path, normal_limit: int = 5) -> list[dict]:
    """Read-only query: 8 small-target (<80px) Crop FN frames + up to 5 smallest normal frames."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        frames = [dict(r) for r in conn.execute("SELECT * FROM frames ORDER BY frame_id").fetchall()]
        crop_runs = {
            r["frame_id"]: dict(r)
            for r in conn.execute(
                """
                SELECT v.* FROM vlm_runs v
                INNER JOIN (
                    SELECT frame_id, MAX(id) AS max_id FROM vlm_runs
                    WHERE mode = 'crop_context' GROUP BY frame_id
                ) l ON v.id = l.max_id
                """
            ).fetchall()
        }
    finally:
        conn.close()

    fn_small = []
    normals = []
    for f in frames:
        boxes = json.loads(f["boxes_json"] or "[]")
        if not boxes:
            continue
        x1, y1, x2, y2 = [float(v) for v in boxes[0]["bbox"]]
        bw, bh = x2 - x1, y2 - y1
        short_side = min(bw, bh)
        run = crop_runs.get(f["frame_id"])
        hv = (f.get("human_verdict") or "").strip()

        item = {
            "frame_id": f["frame_id"],
            "sequence": f["sequence"],
            "frame_number": int(f["frame_number"]),
            "bbox": [x1, y1, x2, y2],
            "width_px": round(bw),
            "height_px": round(bh),
            "short_side": short_side,
            "image_path": f["image_path"],
            "human_verdict": hv,
            "human_defect_type": f.get("human_defect_type", ""),
            "baseline_crop_valid": run["is_valid"] if run else None,
            "baseline_crop_defect": run["defect_type"] if run else "",
            "baseline_crop_conf": run["confidence"] if run else "",
        }
        if short_side < 80 and hv == "不合格" and run and run["is_valid"] == 1:
            item["sample_group"] = "漏报小目标"
            fn_small.append(item)
        elif hv == "合格":
            item["sample_group"] = "正常对照"
            normals.append(item)

    normals.sort(key=lambda x: (x["short_side"], x["frame_id"]))
    selected = fn_small + normals[:normal_limit]
    return selected


def compute_tight_square_crop(bbox: list[float], img_w: int, img_h: int, factor: float = EXPAND_FACTOR) -> tuple[int, int, int, int]:
    """Square 1.4x crop around bbox center, preserving true 1:1 aspect ratio and image bounds."""
    x1, y1, x2, y2 = bbox
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = min(float(min(img_w, img_h)), max(bw, bh) * factor)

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
    return int(round(left)), int(round(top)), int(round(right)), int(round(bottom))


def draw_dashed_rect(draw: ImageDraw.ImageDraw, rect: tuple[int, int, int, int], color=(255, 42, 42, 235), dash: int = 6, gap: int = 4):
    """Draw a crisp 1-pixel dashed rectangle without obscuring small target edges."""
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


def make_boxed_grid_tile(clean_tile: Image.Image, bbox: list[float], crop_box: tuple[int, int, int, int]) -> Image.Image:
    """Overlay a subtle 4x4 translucent grid and 1px red dashed bbox onto a square Bicubic tile."""
    size = clean_tile.width
    cw = max(1, crop_box[2] - crop_box[0])
    ch = max(1, crop_box[3] - crop_box[1])

    base = clean_tile.convert("RGBA")
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    # Subtle 4x4 grid (3 interior lines each way)
    grid_color = (255, 255, 255, 78)
    for k in (1, 2, 3):
        pos = round(size * k / 4)
        od.line([(pos, 0), (pos, size - 1)], fill=grid_color, width=1)
        od.line([(0, pos), (size - 1, pos)], fill=grid_color, width=1)

    bx1 = max(0, min(size - 1, round((bbox[0] - crop_box[0]) * (size / cw))))
    by1 = max(0, min(size - 1, round((bbox[1] - crop_box[1]) * (size / ch))))
    bx2 = max(bx1 + 1, min(size - 1, round((bbox[2] - crop_box[0]) * (size / cw))))
    by2 = max(by1 + 1, min(size - 1, round((bbox[3] - crop_box[1]) * (size / ch))))
    draw_dashed_rect(od, (bx1, by1, bx2, by2), color=(255, 42, 42, 235), dash=6, gap=4)

    return Image.alpha_composite(base, overlay).convert("RGB")


def ensure_frame_file(seq: str, frame_num: int, zf_holder: dict, prep_mod) -> Path:
    local_path = RAW_USC_DIR / seq / "img" / f"{frame_num:04d}.jpg"
    if local_path.exists():
        return local_path
    if zf_holder["zf"] is None:
        zf_holder["zf"] = zipfile.ZipFile(prep_mod.RangeReader())
    member = f"{seq}/img/{frame_num:04d}.jpg"
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_bytes(zf_holder["zf"].read(member))
    return local_path


def neighbor_frame_nums(seq: str, t: int) -> tuple[int, int, str, str]:
    max_f = SEQ_MAX_FRAME.get(seq, t + 2)
    if t - 2 >= 1:
        prev_f, prev_lbl = t - 2, "t-2"
    elif t - 1 >= 1:
        prev_f, prev_lbl = t - 1, "t-1"
    else:
        prev_f, prev_lbl = t, "t"

    if t + 2 <= max_f:
        next_f, next_lbl = t + 2, "t+2"
    elif t + 1 <= max_f:
        next_f, next_lbl = t + 1, "t+1"
    else:
        next_f, next_lbl = t, "t"
    return prev_f, next_f, prev_lbl, next_lbl


def render_group_a(orig_t: Image.Image, bbox: list[float], crop_box: tuple[int, int, int, int], out_path: Path):
    """Exact 1024x512 side-by-side: Left=Clean Bicubic 512x512 | Right=1px dashed box + 4x4 grid."""
    left_tile = orig_t.crop(crop_box).resize((512, 512), Image.Resampling.BICUBIC)
    right_tile = make_boxed_grid_tile(left_tile, bbox, crop_box)

    canvas = Image.new("RGB", (1024, 512), (18, 20, 24))
    canvas.paste(left_tile, (0, 0))
    canvas.paste(right_tile, (512, 0))
    ImageDraw.Draw(canvas).line([(512, 0), (512, 511)], fill=(60, 68, 82), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=94)


def render_group_b(
    img_prev: Image.Image,
    img_t: Image.Image,
    img_next: Image.Image,
    bbox: list[float],
    crop_box: tuple[int, int, int, int],
    prev_lbl: str,
    next_lbl: str,
    out_path: Path,
):
    """2x2 temporal grid of 384x384 Bicubic tiles with crisp non-overlapping header bars."""
    tile_sz = 384
    hdr_h = 26
    gap = 6

    t_prev = img_prev.crop(crop_box).resize((tile_sz, tile_sz), Image.Resampling.BICUBIC)
    t_curr = img_t.crop(crop_box).resize((tile_sz, tile_sz), Image.Resampling.BICUBIC)
    t_next = img_next.crop(crop_box).resize((tile_sz, tile_sz), Image.Resampling.BICUBIC)
    t_box = make_boxed_grid_tile(t_curr, bbox, crop_box)

    cell_h = hdr_h + tile_sz
    w = tile_sz * 2 + gap
    h = cell_h * 2 + gap
    canvas = Image.new("RGB", (w, h), (20, 24, 30))
    draw = ImageDraw.Draw(canvas)
    font = load_font(14)

    cells = [
        (0, 0, f"{prev_lbl} (No Box)", t_prev),
        (tile_sz + gap, 0, "t (Current, No Box)", t_curr),
        (0, cell_h + gap, f"{next_lbl} (No Box)", t_next),
        (tile_sz + gap, cell_h + gap, "t (1px Dashed Box + 4x4 Grid)", t_box),
    ]
    for x, y, label, tile in cells:
        draw.text((x + 8, y + 5), label, fill=(232, 238, 248), font=font)
        canvas.paste(tile, (x, y + hdr_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=94)


def main():
    ap = argparse.ArgumentParser(description="Generate Group A (clean_tight_pair) and Group B (temporal_3frame) images.")
    ap.add_argument("--seed", type=int, default=20261130, help="Random seed for double-blind shuffling.")
    args = ap.parse_args()

    prep_mod = load_prep_module()
    samples = select_experiment_samples(DB_PATH, normal_limit=5)
    n_fn = sum(1 for s in samples if s["sample_group"] == "漏报小目标")
    n_ok = sum(1 for s in samples if s["sample_group"] == "正常对照")

    for d in (GROUP_A_DIR, GROUP_B_DIR, BLIND_A_DIR, BLIND_B_DIR):
        d.mkdir(parents=True, exist_ok=True)

    zf_holder = {"zf": None}
    try:
        for s in samples:
            seq = s["sequence"]
            t = s["frame_number"]
            prev_f, next_f, prev_lbl, next_lbl = neighbor_frame_nums(seq, t)

            p_curr = ensure_frame_file(seq, t, zf_holder, prep_mod)
            p_prev = ensure_frame_file(seq, prev_f, zf_holder, prep_mod)
            p_next = ensure_frame_file(seq, next_f, zf_holder, prep_mod)

            with Image.open(p_curr) as im_t, Image.open(p_prev) as im_p, Image.open(p_next) as im_n:
                rgb_t = im_t.convert("RGB")
                rgb_p = im_p.convert("RGB")
                rgb_n = im_n.convert("RGB")
                crop_box = compute_tight_square_crop(s["bbox"], rgb_t.width, rgb_t.height)

                out_a = GROUP_A_DIR / f"{s['frame_id']}.jpg"
                out_b = GROUP_B_DIR / f"{s['frame_id']}.jpg"
                render_group_a(rgb_t, s["bbox"], crop_box, out_a)
                render_group_b(rgb_p, rgb_t, rgb_n, s["bbox"], crop_box, prev_lbl, next_lbl, out_b)
    finally:
        if zf_holder["zf"] is not None:
            zf_holder["zf"].close()

    # Build two independent random shuffles for strict double-blind evaluation (never printed!)
    rng_a = random.Random(args.seed)
    rng_b = random.Random(args.seed + 7919)
    order_a = list(samples)
    order_b = list(samples)
    rng_a.shuffle(order_a)
    rng_b.shuffle(order_b)

    blind_a_map = {}
    for i, s in enumerate(order_a, 1):
        alias = f"sample_{i:02d}"
        src = GROUP_A_DIR / f"{s['frame_id']}.jpg"
        dst = BLIND_A_DIR / f"{alias}.jpg"
        dst.write_bytes(src.read_bytes())
        blind_a_map[alias] = s["frame_id"]

    blind_b_map = {}
    for i, s in enumerate(order_b, 1):
        alias = f"sample_{i:02d}"
        src = GROUP_B_DIR / f"{s['frame_id']}.jpg"
        dst = BLIND_B_DIR / f"{alias}.jpg"
        dst.write_bytes(src.read_bytes())
        blind_b_map[alias] = s["frame_id"]

    BLIND_KEY_PATH.write_text(
        json.dumps(
            {
                "note": "DO NOT READ until both Group A and Group B blind reviews are locked!",
                "samples": samples,
                "blind_A": blind_a_map,
                "blind_B": blind_b_map,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    # Print ONLY aggregate counts & sanity checks (zero frame_id / group leakage!)
    print(f"Prepared {len(samples)} experiment samples ({n_fn} small-target FN + {n_ok} normal controls).")
    print(f"  Group A (clean_tight_pair): {len(list(GROUP_A_DIR.glob('*.jpg')))} files (1024x512)")
    print(f"  Group B (temporal_3frame) : {len(list(GROUP_B_DIR.glob('*.jpg')))} files (774x826)")
    print(f"  Double-blind shuffled dirs: {BLIND_A_DIR} & {BLIND_B_DIR} (sample_01.jpg .. sample_{len(samples):02d}.jpg)")


if __name__ == "__main__":
    main()
