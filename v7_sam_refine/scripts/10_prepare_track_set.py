"""Round 5: tiny-drone video sets from DUT Anti-UAV *tracking* (test split, per-frame GT [x, y, w, h]).

Needs data/dut_tracking/meta.json from 08_scan_dut_tracking.py. Everything up to the image download uses
metadata only. Pre-registered in PLAN.md round 5 (seed 20261207):

  eligible video : >= 60 frames whose GT short side is 12-34 px and >= 3 px from the border ("tiny")
  split          : sorted eligible ids, shuffled with the seed; first ceil(n/3) -> explore, rest -> confirm
  centre frame t : tiny GT at t; frames t-16 .. t+16 all present; valid GT at t-16 and t+16 (the simulated
                   human keyframes); centres >= 60 frames apart within a video
  sizes          : explore 12 (loose/clipped/drift/clean 3 each, <= 4 per video)
                   confirm 30 (loose 9 / clipped 9 / drift 6 / clean 6, <= 5 per video)
  defects        : v4 inject_defect on the GT at t (read-only import), as in rounds 3-4

Outputs data/<set>/ (gitignored): input/images/<centre>.jpg + X-AnyLabeling JSON with the defective box (the
only thing the blind R1 run sees), context/<frames t+-k>.jpg, keyframes.json (GT boxes at t-16 / t+16 = method
input, simulating human keyframes), context.json, _eval/gt_key.json (GT at t, read only by evaluation).
Only counts are printed.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import math
import random
import time
import urllib.request
from pathlib import Path

from PIL import Image

V7 = Path(__file__).resolve().parent.parent
REPO = V7.parent
META = V7 / "data" / "dut_tracking" / "meta.json"
ROWS_URL = ("https://datasets-server.huggingface.co/rows?dataset=aegean-ai%2Fdut-anti-uav"
            "&config=tracking&split=test&offset={o}&length=100")
UA = {"User-Agent": "aqe-v7-drone/0.1"}
SEED = 20261207
KEY_GAP = 16
SETS = {
    "track_explore": {"part": "explore", "n": 12, "cap": 4,
                      "defects": ["loose_box"] * 3 + ["clipped_edge"] * 3 + ["offset_drift"] * 3 + ["clean_gt"] * 3},
    "track_confirm": {"part": "confirm", "n": 30, "cap": 5,
                      "defects": ["loose_box"] * 9 + ["clipped_edge"] * 9 + ["offset_drift"] * 6 + ["clean_gt"] * 6},
}


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def xyxy(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def valid(f, margin=3.0):
    x, y, w, h = f["bbox"]
    return w > 0 and h > 0 and x >= margin and y >= margin and x + w <= f["w"] - margin and y + h <= f["h"] - margin


def tiny(f):
    return valid(f) and 12 <= min(f["bbox"][2], f["bbox"][3]) < 35


def split_videos(frames):
    by_video: dict[str, dict[int, dict]] = {}
    for f in frames:
        by_video.setdefault(f["video"], {})[f["frame"]] = f
    eligible = sorted(v for v, fs in by_video.items() if sum(tiny(f) for f in fs.values()) >= 60)
    order = list(eligible)
    random.Random(SEED).shuffle(order)
    k = math.ceil(len(order) / 3)
    return by_video, {"explore": sorted(order[:k]), "confirm": sorted(order[k:])}


def candidates(fs: dict[int, dict]):
    out = []
    for i, f in fs.items():
        if not tiny(f):
            continue
        if not all((i + d) in fs for d in range(-KEY_GAP, KEY_GAP + 1)):
            continue
        if valid(fs[i - KEY_GAP]) and valid(fs[i + KEY_GAP]):
            out.append(i)
    return sorted(out)


def fresh_rows(row: int, cache: dict):
    """Fresh signed image URL for a dataset row (pages re-fetched once per run; URLs expire)."""
    page = row // 100 * 100
    if page not in cache:
        for k in range(1, 9):
            try:
                with urllib.request.urlopen(urllib.request.Request(ROWS_URL.format(o=page), headers=UA), timeout=60) as r:
                    cache[page] = {rw["row_idx"]: rw["row"]["image"]["src"] for rw in json.loads(r.read().decode("utf-8"))["rows"]}
                time.sleep(0.8)
                break
            except OSError as exc:
                if k == 8:
                    raise
                print(f"  rows request failed ({type(exc).__name__}); retry {k}", flush=True)
                time.sleep(min(120.0, 10.0 * 2 ** (k - 1)))
    return cache[page][row]


def download(url: str, dest: Path, size):
    if not dest.is_file():
        for attempt in range(1, 7):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as resp:
                    raw = resp.read()
                break
            except OSError as exc:
                if attempt == 6:
                    raise
                print(f"  image download failed ({type(exc).__name__}); retry {attempt}", flush=True)
                time.sleep(3.0 * attempt)
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.open(io.BytesIO(raw)).convert("RGB").save(dest, quality=95)
    with Image.open(dest) as im:
        if im.size != tuple(size):
            raise SystemExit(f"size mismatch for {dest.name}: {im.size} vs {tuple(size)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", choices=sorted(SETS), required=True)
    ap.add_argument("--context", default="2,4,6,8,16", help="context frame offsets (+-k) to download")
    ap.add_argument("--split-only", action="store_true", help="print the video split (metadata only) and stop")
    args = ap.parse_args()
    cfg = SETS[args.name]
    frames = json.loads(META.read_text(encoding="utf-8"))
    by_video, parts = split_videos(frames)
    print(f"eligible videos: explore={parts['explore']} confirm={parts['confirm']}")
    if args.split_only:
        return

    rng = random.Random(SEED + (0 if cfg["part"] == "explore" else 1))
    per_video = {}
    for v in parts[cfg["part"]]:
        cands = candidates(by_video[v])
        rng.shuffle(cands)
        picked = []
        for i in cands:
            if all(abs(i - j) >= 60 for j in picked):
                picked.append(i)
            if len(picked) >= cfg["cap"]:
                break
        per_video[v] = picked
    chosen, vids = [], [v for v in parts[cfg["part"]] if per_video[v]]
    rng.shuffle(vids)
    while len(chosen) < cfg["n"] and any(per_video[v] for v in vids):   # round-robin over videos
        for v in vids:
            if per_video[v] and len(chosen) < cfg["n"]:
                chosen.append((v, per_video[v].pop(0)))
    if len(chosen) < cfg["n"]:
        raise SystemExit(f"not enough centre frames: {len(chosen)}/{cfg['n']}")
    defects = list(cfg["defects"])
    rng.shuffle(defects)

    demo = load(REPO / "v5_prod_pipeline" / "scripts" / "01_prepare_coco_demo.py", "v5_demo_prep")
    v4 = demo.load_v4_prep()
    out = V7 / "data" / args.name
    offsets = sorted({int(x) for x in args.context.split(",") if x.strip()} | {KEY_GAP})
    url_cache: dict = {}
    key, kf, ctx = {}, {}, {}
    for (v, i), d in zip(chosen, defects):
        fs = by_video[v]
        f = fs[i]
        fname = f"TRK_{v}_{i:05d}.jpg"
        gt = [round(x, 1) for x in xyxy(f["bbox"])]
        download(fresh_rows(f["row"], url_cache), out / "input" / "images" / fname, (f["w"], f["h"]))
        inp = v4.inject_defect(gt, d, f["w"], f["h"], rng)
        doc = {"version": "2.4.4", "flags": {}, "shapes": [demo.shape("drone", inp)], "imagePath": fname,
               "imageData": None, "imageHeight": f["h"], "imageWidth": f["w"]}
        (out / "input" / "images" / fname).with_suffix(".json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
        ctx[fname] = {}
        for k in offsets:
            for s in (-k, k):
                g = fs[i + s]
                cname = f"TRK_{v}_{i + s:05d}.jpg"
                download(fresh_rows(g["row"], url_cache), out / "context" / cname, (g["w"], g["h"]))
                ctx[fname][str(s)] = cname
        kf[fname] = {str(s): {"file": ctx[fname][str(s)], "box": [round(x, 1) for x in xyxy(fs[i + s]["bbox"])]}
                     for s in (-KEY_GAP, KEY_GAP)}
        key[fname] = {"case": "refine", "stratum": "tiny", "label": "drone", "gt_bbox": gt, "defect_type": d,
                      "input_bbox": inp, "iou_before": v4.box_iou(inp, gt), "video": v, "frame": i,
                      "dut_row": f["row"], "dut_split": "test", "dut_config": "tracking"}
        print(f"  {len(key)}/{len(chosen)}", flush=True)
    (out / "keyframes.json").write_text(json.dumps(kf, indent=1), encoding="utf-8")
    (out / "context.json").write_text(json.dumps(ctx, indent=1), encoding="utf-8")
    (out / "_eval").mkdir(parents=True, exist_ok=True)
    (out / "_eval" / "gt_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = {}
    for v, _ in chosen:
        counts[v] = counts.get(v, 0) + 1
    print(f"prepared {len(chosen)} centre frames from {len(counts)} videos {counts} -> {out}")


if __name__ == "__main__":
    main()
