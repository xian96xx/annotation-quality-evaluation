"""Build the pre-registered drone validation set (PLAN.md round 3) from DUT Anti-UAV (public, gitignored).

Source: HF datasets-server rows of aegean-ai/dut-anti-uav, config "detection", split "validation"
(dataset card licence: Apache-2.0; human GT boxes in xyxy pixels). Rows 400-2599 are scanned
(v4 used rows 0-159; range widened to 2599 before any answer, see PLAN.md). Only targets with no neighbouring drone and 3 px clear of the image border.
  refine   30: tiny 12-34 px 10 / small 35-59 8 / medium 60-119 8 / large >=120 4 (amended, PLAN.md),
               defects loose 9 / clipped 9 / drift 6 / clean 6 via v4 `inject_defect` (read-only import)
  zero_box  6: single-drone images, tiny 2 / small 2 / medium 2 (tasks.csv)
Writes data/drone/input/images/*.jpg (+ X-AnyLabeling JSON for refine) and data/drone/_eval/gt_key.json.
Only counts are printed, so the local-client blind run never sees coordinates.
"""

from __future__ import annotations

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
OUT = V7 / "data" / "drone"
ROWS_URL = ("https://datasets-server.huggingface.co/rows?dataset=aegean-ai%2Fdut-anti-uav"
            "&config=detection&split=validation&offset={o}&length=100")
UA = {"User-Agent": "aqe-v7-drone/0.1"}
SEED = 20261205
# Final strata (amended before any answer; DUT rows 400-2599 contain only 4 valid large drones, see PLAN.md)
STRATA = {"tiny": (12, 35, 10), "small": (35, 60, 8), "medium": (60, 120, 8), "large": (120, 10_000, 4)}
DEFECTS = {
    "tiny": ["loose_box"] * 3 + ["clipped_edge"] * 3 + ["offset_drift"] * 2 + ["clean_gt"] * 2,
    "small": ["loose_box"] * 2 + ["clipped_edge"] * 3 + ["offset_drift"] * 2 + ["clean_gt"],
    "medium": ["loose_box"] * 2 + ["clipped_edge"] * 2 + ["offset_drift"] * 2 + ["clean_gt"] * 2,
    "large": ["loose_box"] * 2 + ["clipped_edge"] + ["clean_gt"],
}
ZERO_BOX = {"tiny": 2, "small": 2, "medium": 2}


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


def stratum(short: float):
    for name, (lo, hi, _) in STRATA.items():
        if lo <= short < hi:
            return name
    return None


def main():
    rng = random.Random(SEED)
    demo = load(REPO / "v5_prod_pipeline" / "scripts" / "01_prepare_coco_demo.py", "v5_demo_prep")
    v4 = demo.load_v4_prep()

    cands = {k: [] for k in STRATA}
    singles = {k: [] for k in STRATA}
    for offset in range(400, 2600, 100):
        for rw in get_json(ROWS_URL.format(o=offset), OUT / "raw" / f"rows_{offset:05d}.json").get("rows", []):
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
                s = stratum(min(bw, bh))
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
    for s, (_, _, n) in STRATA.items():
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
        defects = list(DEFECTS[s])
        rng.shuffle(defects)
        chosen += [("refine", s, c, d) for c, d in zip(picked, defects)]
    for s, n in ZERO_BOX.items():
        picked = [c for c in singles[s] if c["image_id"] not in used][:n]
        if len(picked) < n:
            raise SystemExit(f"not enough single-drone zero-box candidates in {s}")
        used.update(c["image_id"] for c in picked)
        chosen += [("zero_box", s, c, "zero_box") for c in picked]

    img_dir = OUT / "input" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    key, tasks = {}, ["image,label"]
    for case, s, c, d in chosen:
        fname = f"DUT_{c['image_id']}.jpg"
        dest = img_dir / fname
        if not dest.is_file():
            raw = urllib.request.urlopen(urllib.request.Request(c["src"], headers=UA), timeout=60).read()
            Image.open(io.BytesIO(raw)).convert("RGB").save(dest, quality=95)
        with Image.open(dest) as im:
            if im.size != (c["w"], c["h"]):
                raise SystemExit(f"size mismatch for {fname}: {im.size} vs {(c['w'], c['h'])}")
        entry = {"case": case, "stratum": s, "label": "drone", "gt_bbox": c["gt"], "defect_type": d,
                 "size_bucket": v4.size_bucket(c["gt"]), "n_drones": c["n_drones"], "dut_image_id": c["image_id"]}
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
    (OUT / "input" / "tasks.csv").write_text("\n".join(tasks) + "\n", encoding="utf-8")
    (OUT / "_eval").mkdir(parents=True, exist_ok=True)
    (OUT / "_eval" / "gt_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = {}
    for case, s, _, _ in chosen:
        counts[f"{case}:{s}"] = counts.get(f"{case}:{s}", 0) + 1
    print(f"prepared {len(chosen)} drone tasks {counts} -> {OUT / 'input'}")


if __name__ == "__main__":
    main()
