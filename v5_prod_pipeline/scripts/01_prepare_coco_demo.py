"""Prepare a small GT-backed COCO val2017 input folder to exercise the v5 pipeline end to end.

Source (public, downloaded on demand into gitignored v5_prod_pipeline/demo_data/coco/):
  HF dataset LibreYOLO/coco-val2017-mini500 (dataset card: CC BY 4.0 for the COCO annotations;
  COCO images remain under their Flickr terms and are never committed).
    annotations/instances_val2017_mini500.json  (~2.1 MB, once)
    images/val2017/<file>.jpg                   (only the ~19 selected images)

Cases (distinct images, fixed seed):
  normal  10  isolated objects, short side >= 40 px; v4 defects loose x3 / clipped x3 / drift x2 / clean x2
  tiny     2  isolated objects, short side 18-34 px; loose / clean
  crowded  2  same-class neighbour within the crop; clipped / drift; neighbours added as protected shapes
  zero_box 4  class unique in the image, short side >= 40 px; no box given (tasks.csv)
  p0       1  degenerate (zero-width) rectangle -> must be routed to a human without VLM calls
Defect injection reuses v4's `inject_defect` (read-only import) so the protocol is identical.

Outputs:
  demo_data/coco/input/images/*.jpg (+ X-AnyLabeling *.json for refine / p0 cases), input/tasks.csv
  demo_data/coco/_eval/gt_key.json  -> ground truth + defect labels, read ONLY by 02_eval_demo_vs_gt.py
Only counts are printed (no coordinates), so a local-client blind run does not see the answers.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import time
import urllib.request
from pathlib import Path

V5_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = V5_ROOT.parent
DEMO = V5_ROOT / "demo_data" / "coco"
HF_BASE = "https://huggingface.co/datasets/LibreYOLO/coco-val2017-mini500/resolve/main"
UA = {"User-Agent": "aqe-v5-demo/0.1"}


def load_v4_prep():
    p = REPO_ROOT / "v4_multi_dataset_bench" / "scripts" / "01_prepare_multidataset.py"
    spec = importlib.util.spec_from_file_location("v4_prep_demo", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fetch(url: str, dest: Path, timeout: int = 60, retries: int = 4) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):  # proxies occasionally drop TLS handshakes
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                data = r.read()
            break
        except OSError:
            if attempt == retries:
                raise
            time.sleep(2.0 * attempt)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def xyxy(b, w, h):
    x1, y1 = max(0.0, float(b[0])), max(0.0, float(b[1]))
    x2, y2 = min(float(w), float(b[0]) + float(b[2])), min(float(h), float(b[1]) + float(b[3]))
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def expand(b, f):
    bw, bh = b[2] - b[0], b[3] - b[1]
    return [b[0] - bw * f, b[1] - bh * f, b[2] + bw * f, b[3] + bh * f]


def shape(label, b, protected=False):
    x1, y1, x2, y2 = b
    return {"label": label, "score": None, "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], "group_id": None,
            "description": "aqe:skip neighbour (GT, protected)" if protected else "", "difficult": False,
            "shape_type": "rectangle", "flags": {"aqe_skip": True} if protected else {}, "attributes": {}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    v4 = load_v4_prep()

    ann_p = fetch(f"{HF_BASE}/annotations/instances_val2017_mini500.json", DEMO / "raw" / "instances_val2017_mini500.json")
    coco = json.loads(ann_p.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    imgs = {im["id"]: im for im in coco["images"]}
    lic = {l["id"]: l.get("name", "") for l in coco.get("licenses", [])}
    by_img: dict[int, list] = {}
    for a in coco["annotations"]:
        if not a.get("iscrowd", 0):
            by_img.setdefault(a["image_id"], []).append(a)

    cands = {"normal": [], "tiny": [], "crowded": [], "zero_box": []}
    for iid, anns in sorted(by_img.items()):
        im = imgs[iid]
        w, h = im["width"], im["height"]
        boxes = [(a, xyxy(a["bbox"], w, h), cats[a["category_id"]]) for a in anns]
        for a, b, cname in boxes:
            bw, bh = b[2] - b[0], b[3] - b[1]
            short, long_ = min(bw, bh), max(bw, bh)
            if b[0] < 3 or b[1] < 3 or b[2] > w - 3 or b[3] > h - 3:
                continue  # touches the border -> likely truncated
            same = [ob for oa, ob, on in boxes if on == cname and oa["id"] != a["id"]]
            near = [ob for ob in same if inter(expand(b, 0.5), ob) > 0]
            touching = [ob for ob in same if inter(expand(b, 0.25), ob) > 0 and min(ob[2] - ob[0], ob[3] - ob[1]) >= 30]
            rec = {"image_id": iid, "file": im["file_name"], "w": w, "h": h, "label": cname, "gt": b,
                   "license": lic.get(im.get("license"), ""), "flickr_url": im.get("flickr_url", ""), "neighbours": same}
            if not near and 40 <= short and long_ <= 0.6 * min(w, h):
                cands["normal"].append(rec)
                if not same:
                    cands["zero_box"].append(rec)
            elif not near and 18 <= short < 35 and long_ <= 80:
                cands["tiny"].append(rec)
            elif touching and short >= 35 and long_ <= 0.6 * min(w, h):
                cands["crowded"].append(rec)

    for v in cands.values():
        rng.shuffle(v)
    used_imgs: set[int] = set()

    def pick(pool, n, cat_cap=2):
        out, per_cat = [], {}
        for c in pool:
            if len(out) >= n:
                break
            if c["image_id"] in used_imgs or per_cat.get(c["label"], 0) >= cat_cap:
                continue
            out.append(c)
            used_imgs.add(c["image_id"])
            per_cat[c["label"]] = per_cat.get(c["label"], 0) + 1
        if len(out) < n:
            raise SystemExit(f"not enough candidates ({len(out)}/{n})")
        return out

    chosen = {
        "zero_box": pick(cands["zero_box"], 4, cat_cap=1),
        "crowded": pick(cands["crowded"], 2),
        "tiny": pick(cands["tiny"], 2),
        "normal": pick(cands["normal"], 10),
    }
    p0_pool = [c for c in cands["normal"] if c["image_id"] not in used_imgs]
    chosen["p0"] = pick(p0_pool, 1)
    schedule = {
        "normal": ["loose_box"] * 3 + ["clipped_edge"] * 3 + ["offset_drift"] * 2 + ["clean_gt"] * 2,
        "tiny": ["loose_box", "clean_gt"],
        "crowded": ["clipped_edge", "offset_drift"],
    }
    for k in schedule:
        rng.shuffle(schedule[k])

    img_dir = DEMO / "input" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    key, tasks = {}, ["image,label"]
    for case, recs in chosen.items():
        for i, c in enumerate(recs):
            fetch(f"{HF_BASE}/images/val2017/{c['file']}", img_dir / c["file"])
            entry = {"case": case, "label": c["label"], "gt_bbox": c["gt"], "coco_image_id": c["image_id"],
                     "license": c["license"], "flickr_url": c["flickr_url"], "size_bucket": v4.size_bucket(c["gt"])}
            if case == "zero_box":
                tasks.append(f"{c['file']},{c['label']}")
                entry.update(defect_type="zero_box", input_bbox=None)
            else:
                if case == "p0":
                    d_type = "invalid_geometry"
                    g = c["gt"]
                    inp = [g[0], g[1], g[0], g[3]]  # zero width
                else:
                    d_type = schedule[case][i]
                    inp = v4.inject_defect(c["gt"], d_type, c["w"], c["h"], rng)
                shapes = [shape(c["label"], inp)]
                if case == "crowded":
                    crop = v4.compute_square_crop(inp, c["w"], c["h"])
                    for nb in c["neighbours"]:
                        if inter(nb, crop) > 0:
                            shapes.append(shape(c["label"], nb, protected=True))
                doc = {"version": "2.4.4", "flags": {}, "shapes": shapes, "imagePath": c["file"], "imageData": None,
                       "imageHeight": c["h"], "imageWidth": c["w"]}
                (img_dir / c["file"]).with_suffix(".json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
                entry.update(defect_type=d_type, input_bbox=inp, n_protected_neighbours=len(shapes) - 1,
                             iou_before=v4.box_iou(inp, c["gt"]) if case != "p0" else None)
            key[c["file"]] = entry
    (DEMO / "input" / "tasks.csv").write_text("\n".join(tasks) + "\n", encoding="utf-8")
    (DEMO / "_eval").mkdir(parents=True, exist_ok=True)
    (DEMO / "_eval" / "gt_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = {k: len(v) for k, v in chosen.items()}
    print(f"prepared {sum(counts.values())} images {counts} -> {DEMO / 'input'}")
    print("ground truth kept in _eval/gt_key.json (not used by the pipeline)")


if __name__ == "__main__":
    main()
