"""Track B Step 2: Build strict zero-leakage 448x448 YOLO dataset from PanoUAV-AntiUAV-V1 human keyframes."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any

from PIL import Image, ImageDraw

V11 = Path(__file__).resolve().parents[1]
REPO = V11.parent
if str(V11) not in sys.path:
    sys.path.insert(0, str(V11))

from panouav_qa.dataset import (  # noqa: E402
    HF_REPO_BASE,
    _parse_zip_central_directory,
    fetch_manifest,
    fetch_zip_members_via_range,
    parse_frame_annotation,
)
from panouav_qa.erp_geometry import (  # noqa: E402
    ErpBox,
    auto_perspective_fov_deg,
    crop_erp_wraparound,
    erp_center_angles,
    project_erp_box_to_perspective,
    reproject_erp_to_perspective,
)

DEFAULT_OUT = Path(r"D:\GPU-Workspace\Models\panouav_yolo_track_b")
BENCH40_MANIFEST = V11 / "results" / "bench40" / "bench40_manifest.json"
CACHE_MANIFEST = V11 / "dataset" / "cache" / "manifest.json"
_MANUAL_JSON_RE = re.compile(r"frame_(\d+)\.json$")


def _seq_hour(seq_name: str) -> int | None:
    parts = seq_name.split("_")
    if len(parts) >= 3 and len(parts[2]) >= 2 and parts[2][:2].isdigit():
        return int(parts[2][:2])
    return None


def select_disjoint_sequences(
    *,
    n_night: int = 84,
    n_day: int = 56,
    n_val: int = 22,
    seed: int = 20261212,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    bench_man = json.loads(BENCH40_MANIFEST.read_text(encoding="utf-8"))
    bench_seqs = {m["sequence"] for m in bench_man}

    manifest = fetch_manifest(V11 / "dataset" / "cache")
    archives = manifest.get("archives", [])

    night_pool: list[dict[str, Any]] = []
    day_pool: list[dict[str, Any]] = []
    for a in archives:
        seq = a["sequence"]
        if seq in bench_seqs:
            continue
        if int(a.get("manual_frames", 0)) < 8:
            continue
        hr = _seq_hour(seq)
        if hr is None:
            continue
        if hr >= 18 or hr <= 5:
            night_pool.append(a)
        else:
            day_pool.append(a)

    rng = random.Random(seed)
    rng.shuffle(night_pool)
    rng.shuffle(day_pool)

    # Prefer smaller archives slightly within shuffled pools? No, uniform random across all valid sequences
    chosen_night = night_pool[:n_night]
    chosen_day = day_pool[:n_day]

    # Sequence-level train/val split preserving night/day ratio (~60/40)
    n_val_night = round(n_val * (len(chosen_night) / max(1, len(chosen_night) + len(chosen_day))))
    n_val_day = n_val - n_val_night

    val_seqs = chosen_night[:n_val_night] + chosen_day[:n_val_day]
    train_seqs = chosen_night[n_val_night:] + chosen_day[n_val_day:]
    rng.shuffle(train_seqs)
    rng.shuffle(val_seqs)

    tr_set = {a["sequence"] for a in train_seqs}
    va_set = {a["sequence"] for a in val_seqs}
    assert tr_set.isdisjoint(va_set), "Train and val sequences overlap!"
    assert tr_set.isdisjoint(bench_seqs), "Train and bench40 sequences overlap!"
    assert va_set.isdisjoint(bench_seqs), "Val and bench40 sequences overlap!"
    return train_seqs, val_seqs, bench_seqs


def _fetch_sequence_keyframes(archive_info: dict[str, Any], raw_dir: Path, max_per_seq: int = 10) -> list[int]:
    archive = archive_info["archive"]
    url = f"{HF_REPO_BASE}/{archive}"
    entries = _parse_zip_central_directory(url, total_size=int(archive_info["archive_bytes"]))
    # Human keyframes in PanoUAV-AntiUAV-V1 are every 50 frames (1, 51, 101, ...).
    # Sample evenly across the sequence up to max_per_seq, then verify is_manual == True from JSON.
    all_nums = sorted(
        int(m.group(1))
        for fname in entries
        if (m := _MANUAL_JSON_RE.match(fname)) is not None
    )
    if not all_nums:
        return []
    manual_candidates = [n for n in all_nums if (n - 1) % 50 == 0]
    if not manual_candidates:
        manual_candidates = all_nums[::50]
    if len(manual_candidates) > max_per_seq:
        idxs = [int(round(i * (len(manual_candidates) - 1) / (max_per_seq - 1))) for i in range(max_per_seq)]
        manual_candidates = [manual_candidates[i] for i in idxs]

    fetch_zip_members_via_range(archive, manual_candidates, raw_dir, exts=(".json", ".jpg"))
    return manual_candidates


def _project_box_into_erp_crop(gt: ErpBox, meta: dict[str, Any]) -> tuple[float, float, float, float]:
    crop_cx = meta["left"] + meta["crop_w"] / 2.0
    dcx = ((gt.cx - crop_cx + gt.width / 2.0) % gt.width) - gt.width / 2.0
    cx_in_crop = meta["crop_w"] / 2.0 + dcx
    bx1 = (cx_in_crop - gt.w / 2.0) * meta["scale_x"]
    bx2 = (cx_in_crop + gt.w / 2.0) * meta["scale_x"]
    by1 = (gt.y1 - meta["top"]) * meta["scale_y"]
    by2 = (gt.y2 - meta["top"]) * meta["scale_y"]
    return (bx1, by1, bx2, by2)


def _clip_and_validate_box(
    box: tuple[float, float, float, float],
    out_size: int = 448,
    min_visible_frac: float = 0.80,
    min_side_px: float = 4.0,
) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = box
    raw_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if raw_area <= 1e-6:
        return None
    cx1 = max(0.0, min(float(out_size), x1))
    cy1 = max(0.0, min(float(out_size), y1))
    cx2 = max(0.0, min(float(out_size), x2))
    cy2 = max(0.0, min(float(out_size), y2))
    cw, ch = cx2 - cx1, cy2 - cy1
    if cw < min_side_px or ch < min_side_px:
        return None
    if (cw * ch) / raw_area < min_visible_frac:
        return None
    return (cx1, cy1, cx2, cy2)


def _to_yolo_line(box: tuple[float, float, float, float], out_size: int = 448) -> str:
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2.0) / float(out_size)
    cy = ((y1 + y2) / 2.0) / float(out_size)
    w = (x2 - x1) / float(out_size)
    h = (y2 - y1) / float(out_size)
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def _make_positive_crop(
    img: Image.Image,
    gt: ErpBox,
    rng: random.Random,
    *,
    strong_jitter: bool,
    out_size: int = 448,
) -> tuple[Image.Image, tuple[float, float, float, float]] | None:
    _, el_deg = erp_center_angles(gt)
    use_persp = abs(el_deg) >= 30.0
    base_span = max(gt.w, gt.h, 24.0)

    for _ in range(8):
        ctx_scale = rng.uniform(2.6, 4.5) if strong_jitter else rng.uniform(2.1, 3.0)
        shift_frac = rng.uniform(0.55, 1.45) if strong_jitter else rng.uniform(0.05, 0.35)
        angle = rng.uniform(0.0, 2.0 * math.pi)
        # Approximate visual crop size in ERP px for shift scaling
        est_side = max(160.0, base_span * ctx_scale)
        dx = math.cos(angle) * est_side * 0.28 * shift_frac
        dy = math.sin(angle) * est_side * 0.28 * shift_frac

        vx = (gt.cx + dx) % float(gt.width)
        vy = max(gt.h / 2.0 + 4.0, min(float(gt.height) - gt.h / 2.0 - 4.0, gt.cy + dy))
        vx1 = (vx - gt.w / 2.0) % float(gt.width)
        vx2 = vx1 + gt.w
        v_box = ErpBox(
            x1=vx1,
            y1=vy - gt.h / 2.0,
            x2=vx2,
            y2=vy + gt.h / 2.0,
            width=gt.width,
            height=gt.height,
            wrapped=vx2 > gt.width,
        )

        if use_persp:
            fov = auto_perspective_fov_deg(v_box, context_scale=ctx_scale)
            crop_img, meta = reproject_erp_to_perspective(
                img, center_x=v_box.cx, center_y=v_box.cy, fov_deg=fov, out_size=out_size
            )
            raw_box = project_erp_box_to_perspective(gt, meta)
        else:
            crop_img, meta = crop_erp_wraparound(img, v_box, context_scale=ctx_scale, out_size=out_size)
            raw_box = _project_box_into_erp_crop(gt, meta)

        clipped = _clip_and_validate_box(raw_box, out_size=out_size)
        if clipped is not None:
            return crop_img, clipped
    return None


def _make_hard_negative_crop(
    img: Image.Image,
    gt: ErpBox | None,
    rng: random.Random,
    out_size: int = 448,
) -> Image.Image:
    w, h = img.size
    for _ in range(16):
        nx = rng.uniform(0.0, float(w))
        ny = rng.uniform(90.0, float(h - 90))
        if gt is not None:
            dx = abs(((nx - gt.cx + w / 2.0) % w) - w / 2.0)
            dy = abs(ny - gt.cy)
            if math.hypot(dx, dy) < 320.0:
                continue
        side = rng.uniform(180.0, 448.0)
        bg_box = ErpBox(
            x1=nx - side / 4.0,
            y1=max(0.0, ny - side / 4.0),
            x2=nx + side / 4.0,
            y2=min(float(h), ny + side / 4.0),
            width=w,
            height=h,
            wrapped=False,
        )
        _, el_deg = erp_center_angles(bg_box)
        if abs(el_deg) >= 30.0:
            crop_img, _ = reproject_erp_to_perspective(
                img, center_x=bg_box.cx, center_y=bg_box.cy, fov_deg=rng.uniform(22.0, 48.0), out_size=out_size
            )
        else:
            crop_img, _ = crop_erp_wraparound(img, bg_box, context_scale=2.2, out_size=out_size)
        return crop_img
    # Fallback random far crop
    bg_box = ErpBox(x1=100.0, y1=300.0, x2=300.0, y2=500.0, width=w, height=h)
    crop_img, _ = crop_erp_wraparound(img, bg_box, context_scale=2.2, out_size=out_size)
    return crop_img


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-night", type=int, default=84)
    ap.add_argument("--n-day", type=int, default=56)
    ap.add_argument("--n-val", type=int, default=22)
    ap.add_argument("--max-per-seq", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()

    out_dir = args.out_dir
    raw_dir = out_dir / "raw_frames"
    ds_dir = out_dir / "yolo_dataset"
    for split in ("train", "val"):
        (ds_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    train_seqs, val_seqs, bench_seqs = select_disjoint_sequences(
        n_night=args.n_night, n_day=args.n_day, n_val=args.n_val, seed=args.seed
    )
    print(f"[split] train={len(train_seqs)} seqs, val={len(val_seqs)} seqs, bench40_excluded={len(bench_seqs)} seqs", flush=True)

    all_seqs = [("train", a) for a in train_seqs] + [("val", a) for a in val_seqs]
    fetched_frames: dict[str, list[int]] = {}
    failed_seqs: list[str] = []

    print("[fetch] Fetching human keyframes via HTTP Range...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        fut_map = {
            ex.submit(_fetch_sequence_keyframes, a, raw_dir, args.max_per_seq): (sp, a)
            for sp, a in all_seqs
        }
        for i, fut in enumerate(as_completed(fut_map), start=1):
            sp, a = fut_map[fut]
            seq = a["sequence"]
            try:
                nums = fut.result()
                fetched_frames[seq] = nums
            except Exception as exc:
                failed_seqs.append(seq)
                print(f"  [WARN] {seq} failed: {exc}", flush=True)
            if i % 20 == 0 or i == len(all_seqs):
                print(f"  [fetch] {i}/{len(all_seqs)} sequences done (failed={len(failed_seqs)})", flush=True)

    rng = random.Random(args.seed + 1)
    stats = {
        "train": {"pos": 0, "neg": 0, "manual_frames": 0, "cxs": [], "cys": []},
        "val": {"pos": 0, "neg": 0, "manual_frames": 0, "cxs": [], "cys": []},
    }
    sanity_samples: list[tuple[Image.Image, tuple[float, float, float, float] | None, str]] = []

    for split, a in all_seqs:
        seq = a["sequence"]
        cam = a["camera"]
        if seq not in fetched_frames:
            continue
        seq_dir = raw_dir / cam / seq
        for fnum in fetched_frames[seq]:
            jpath = seq_dir / f"frame_{fnum:06d}.json"
            ipath = seq_dir / f"frame_{fnum:06d}.jpg"
            if not (jpath.is_file() and ipath.is_file()):
                continue
            ann = parse_frame_annotation(jpath)
            if not ann.is_manual:
                continue
            stats[split]["manual_frames"] += 1
            with Image.open(ipath) as raw_im:
                im = raw_im.convert("RGB")

            stem_base = f"{seq}_f{fnum:06d}"
            if ann.is_empty or ann.primary_target is None:
                neg_img = _make_hard_negative_crop(im, None, rng)
                out_stem = f"{stem_base}_empty"
                neg_img.save(ds_dir / "images" / split / f"{out_stem}.jpg", quality=92)
                (ds_dir / "labels" / split / f"{out_stem}.txt").write_text("", encoding="utf-8")
                stats[split]["neg"] += 1
                continue

            gt_box = ann.primary_target["box"]
            # 1 light jitter + 2 strong jitter positive crops
            for k, strong in enumerate((False, True, True)):
                res = _make_positive_crop(im, gt_box, rng, strong_jitter=strong)
                if res is None:
                    continue
                crop_img, clipped = res
                out_stem = f"{stem_base}_p{k}"
                crop_img.save(ds_dir / "images" / split / f"{out_stem}.jpg", quality=92)
                line = _to_yolo_line(clipped)
                (ds_dir / "labels" / split / f"{out_stem}.txt").write_text(line + "\n", encoding="utf-8")
                stats[split]["pos"] += 1
                parts = line.split()
                stats[split]["cxs"].append(float(parts[1]))
                stats[split]["cys"].append(float(parts[2]))
                if split == "train" and len(sanity_samples) < 16 and rng.random() < 0.08:
                    sanity_samples.append((crop_img.copy(), clipped, f"{seq[:14]}_p{k}"))

            # 1 hard negative crop from same frame >=320px away
            neg_img = _make_hard_negative_crop(im, gt_box, rng)
            out_stem = f"{stem_base}_neg"
            neg_img.save(ds_dir / "images" / split / f"{out_stem}.jpg", quality=92)
            (ds_dir / "labels" / split / f"{out_stem}.txt").write_text("", encoding="utf-8")
            stats[split]["neg"] += 1

    # Write dataset.yaml
    yaml_text = (
        f"path: {ds_dir.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: 1\n"
        f"names: ['drone']\n"
    )
    (ds_dir / "dataset.yaml").write_text(yaml_text, encoding="utf-8")

    # Save sanity visual grid
    if sanity_samples:
        grid = Image.new("RGB", (4 * 448, 4 * 448), (20, 20, 20))
        for idx, (cim, cbox, cap) in enumerate(sanity_samples[:16]):
            draw = ImageDraw.Draw(cim)
            if cbox is not None:
                draw.rectangle([cbox[0], cbox[1], cbox[2], cbox[3]], outline=(0, 255, 80), width=2)
            draw.text((6, 6), cap, fill=(255, 255, 0))
            grid.paste(cim, ((idx % 4) * 448, (idx // 4) * 448))
        grid.save(out_dir / "train_crops_sanity.jpg", quality=90)

    def _std(xs: list[float]) -> float:
        if not xs:
            return 0.0
        m = sum(xs) / len(xs)
        return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))

    summary = {
        "train_sequences": sorted(a["sequence"] for a in train_seqs),
        "val_sequences": sorted(a["sequence"] for a in val_seqs),
        "excluded_bench40_sequences": sorted(bench_seqs),
        "failed_sequences": failed_seqs,
        "train_counts": {k: v for k, v in stats["train"].items() if k not in ("cxs", "cys")},
        "val_counts": {k: v for k, v in stats["val"].items() if k not in ("cxs", "cys")},
        "train_cx_std": round(_std(stats["train"]["cxs"]), 4),
        "train_cy_std": round(_std(stats["train"]["cys"]), 4),
        "val_cx_std": round(_std(stats["val"]["cxs"]), 4),
        "val_cy_std": round(_std(stats["val"]["cys"]), 4),
    }
    (out_dir / "split_manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if "sequences" not in k}, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
