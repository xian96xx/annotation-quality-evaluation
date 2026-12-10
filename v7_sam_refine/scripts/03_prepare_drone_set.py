"""Build the pre-registered drone sets (PLAN.md rounds 3 and 4) from DUT Anti-UAV (public, gitignored).

Source: HF datasets-server rows of aegean-ai/dut-anti-uav, config "detection"
(dataset card licence: Apache-2.0; human GT boxes in xyxy pixels; GT includes rotor/propeller discs).
Only targets with no neighbouring drone, 3 px clear of the image border and longest side <= 0.8 x image short side.

  --name drone   round 3 (validation rows 400-2599; v4 used rows 0-159), seed 20261205
                 refine 30: tiny 12-34 px 10 / small 35-59 8 / medium 60-119 8 / large >=120 4 (amended, PLAN.md)
                 zero_box 6: tiny 2 / small 2 / medium 2
  --name drone2  round 4 confirmation (TEST split rows 0-2199, never inspected before), seed 20261206
                 refine 30: tiny 10 / small 10 / medium 10, each loose 3 / clipped 3 / drift 2 / clean 2
                 zero_box 6: tiny 2 / small 2 / medium 2
Defects via v4 `inject_defect` (read-only import). Writes data/<name>/input/images/*.jpg (+ X-AnyLabeling JSON
for refine), data/<name>/input/tasks.csv and data/<name>/_eval/gt_key.json. Only counts are printed, so the
local-client blind run never sees coordinates.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import random
import time
import urllib.request
from pathlib import Path

from PIL import Image

V7 = Path(__file__).resolve().parent.parent
REPO = V7.parent
ROWS_URL = ("https://datasets-server.huggingface.co/rows?dataset=aegean-ai%2Fdut-anti-uav"
            "&config=detection&split={split}&offset={o}&length=100")
UA = {"User-Agent": "aqe-v7-drone/0.1"}
L3C3D2K2 = ["loose_box"] * 3 + ["clipped_edge"] * 3 + ["offset_drift"] * 2 + ["clean_gt"] * 2
CONFIGS = {
    "drone": {
        "split": "validation", "offsets": range(400, 2600, 100), "seed": 20261205,
        # final strata (amended before any answer; rows 400-2599 contain only 4 valid large drones, see PLAN.md)
        "strata": {"tiny": (12, 35, 10), "small": (35, 60, 8), "medium": (60, 120, 8), "large": (120, 10_000, 4)},
        "defects": {
            "tiny": L3C3D2K2,
            "small": ["loose_box"] * 2 + ["clipped_edge"] * 3 + ["offset_drift"] * 2 + ["clean_gt"],
            "medium": ["loose_box"] * 2 + ["clipped_edge"] * 2 + ["offset_drift"] * 2 + ["clean_gt"] * 2,
            "large": ["loose_box"] * 2 + ["clipped_edge"] + ["clean_gt"],
        },
        "zero_box": {"tiny": 2, "small": 2, "medium": 2},
    },
    "drone2": {
        "split": "test", "offsets": range(0, 2200, 100), "seed": 20261206,
        "strata": {"tiny": (12, 35, 10), "small": (35, 60, 10), "medium": (60, 120, 10)},
        "defects": {"tiny": L3C3D2K2, "small": L3C3D2K2, "medium": L3C3D2K2},
        "zero_box": {"tiny": 2, "small": 2, "medium": 2},
    },
}


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get_json(url: str, cache: Path, tries: int = 6):
    """Rows page with a local cache (the datasets server rate-limits repeated scans: HTTP 429)."""
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    for k in range(1, tries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = json.loads(r.read().decode("utf-8"))
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data), encoding="utf-8")
            time.sleep(1.0)  # be polite between pages
            return data
        except OSError as exc:
            if k == tries:
                raise
            ra = getattr(exc, "headers", None) and exc.headers.get("Retry-After")
            wait = float(ra) if ra and str(ra).isdigit() else min(120.0, 15.0 * 2 ** (k - 1))
            print(f"  rows request failed ({exc}); retry in {wait:.0f}s", flush=True)
            time.sleep(wait)


def stratum(short: float, strata: dict):
    for name, (lo, hi, _) in strata.items():
        if lo <= short < hi:
            return name
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", choices=sorted(CONFIGS), default="drone")
    args = ap.parse_args()
    cfg = CONFIGS[args.name]
    out = V7 / "data" / args.name
    rng = random.Random(cfg["seed"])
    demo = load(REPO / "v5_prod_pipeline" / "scripts" / "01_prepare_coco_demo.py", "v5_demo_prep")
    v4 = demo.load_v4_prep()
    strata = cfg["strata"]

    cands = {k: [] for k in strata}
    singles = {k: [] for k in strata}
    for offset in cfg["offsets"]:
        page = get_json(ROWS_URL.format(split=cfg["split"], o=offset), out / "raw" / f"rows_{offset:05d}.json")
        for rw in page.get("rows", []):
            r = rw["row"]
            w, h = int(r["width"]), int(r["height"])
            boxes = [[float(v) for v in b] for b in r.get("objects", {}).get("bbox", [])]
            for i, b in enumerate(boxes):
                bw, bh = b[2] - b[0], b[3] - b[1]
                if bw <= 0 or bh <= 0 or b[0] < 3 or b[1] < 3 or b[2] > w - 3 or b[3] > h - 3:
                    continue
                others = [o for j, o in enumerate(boxes) if j != i]
                if any(demo.inter(demo.expand(b, 0.5), o) > 0 for o in others):
                    continue
                s = stratum(min(bw, bh), strata)
                if s is None or max(bw, bh) > 0.8 * min(w, h):  # widened from 0.6 before any answer (PLAN.md)
                    continue
                rec = {"image_id": str(r["image_id"]), "src": r["image"]["src"], "w": w, "h": h, "gt": [round(v, 1) for v in b],
                       "n_drones": len(boxes), "row": offset + rw["row_idx"] % 100 if isinstance(rw.get("row_idx"), int) else None}
                (singles if len(boxes) == 1 else cands)[s].append(rec)
    for d in (cands, singles):
        for v in d.values():
            rng.shuffle(v)

    used: set[str] = set()
    chosen = []
    for s, (_, _, n) in strata.items():
        pool = singles[s] + cands[s]  # prefer single-drone images, keep multi-drone as fallback
        rng.shuffle(pool)
        picked = []
        for c in pool:
            if len(picked) >= n:
                break
            if c["image_id"] not in used:
                picked.append(c)
                used.add(c["image_id"])
        if len(picked) < n:
            raise SystemExit(f"not enough refine candidates in {s}: {len(picked)}/{n}")
        defects = list(cfg["defects"][s])
        rng.shuffle(defects)
        chosen += [("refine", s, c, d) for c, d in zip(picked, defects)]
    for s, n in cfg["zero_box"].items():
        picked = [c for c in singles[s] if c["image_id"] not in used][:n]
        if len(picked) < n:
            raise SystemExit(f"not enough single-drone zero-box candidates in {s}")
        used.update(c["image_id"] for c in picked)
        chosen += [("zero_box", s, c, "zero_box") for c in picked]

    img_dir = out / "input" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    key, tasks = {}, ["image,label"]
    for case, s, c, d in chosen:
        fname = f"DUT_{c['image_id']}.jpg"
        dest = img_dir / fname
        if not dest.is_file():
            for attempt in range(1, 6):  # the local proxy occasionally drops TLS handshakes
                try:
                    with urllib.request.urlopen(urllib.request.Request(c["src"], headers=UA), timeout=60) as resp:
                        raw = resp.read()
                    break
                except OSError as exc:
                    if attempt == 5:
                        raise
                    print(f"  image download failed ({exc}); retry {attempt}", flush=True)
                    time.sleep(3.0 * attempt)
            Image.open(io.BytesIO(raw)).convert("RGB").save(dest, quality=95)
        with Image.open(dest) as im:
            if im.size != (c["w"], c["h"]):
                raise SystemExit(f"size mismatch for {fname}: {im.size} vs {(c['w'], c['h'])}")
        entry = {"case": case, "stratum": s, "label": "drone", "gt_bbox": c["gt"], "defect_type": d,
                 "size_bucket": v4.size_bucket(c["gt"]), "n_drones": c["n_drones"], "dut_image_id": c["image_id"],
                 "dut_split": cfg["split"]}
        if case == "zero_box":
            tasks.append(f"{fname},drone")
            entry["input_bbox"] = None
        else:
            inp = v4.inject_defect(c["gt"], d, c["w"], c["h"], rng)
            doc = {"version": "2.4.4", "flags": {}, "shapes": [demo.shape("drone", inp)], "imagePath": fname,
                   "imageData": None, "imageHeight": c["h"], "imageWidth": c["w"]}
            dest.with_suffix(".json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
            entry.update(input_bbox=inp, iou_before=v4.box_iou(inp, c["gt"]))
        key[fname] = entry
    (out / "input" / "tasks.csv").write_text("\n".join(tasks) + "\n", encoding="utf-8")
    (out / "_eval").mkdir(parents=True, exist_ok=True)
    (out / "_eval" / "gt_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = {}
    for case, s, _, _ in chosen:
        counts[f"{case}:{s}"] = counts.get(f"{case}:{s}", 0) + 1
    print(f"prepared {len(chosen)} drone tasks {counts} -> {out / 'input'}")


if __name__ == "__main__":
    main()
