"""Build the v10 fresh confirmation set (see ../PREREG.md): COCO val2017 mini500 images never used before.

    python -I v10_triage/scripts/01_build_fresh.py

Candidate rules copied from v6 scripts/01_prepare_heldout.py (normal: isolated, short side >= 40, long side
<= 0.6 x image short side; crowded: a same-class neighbour within 0.25 x box, short side >= 35); no tiny stratum.
Images used by the v5 demo and v6 heldout / heldout2 / heldout3 are excluded. Per-category cap 6; targets
normal 150 / crowded 50 (fewer if the pool runs out; reported). Defects via v4 `inject_defect` (read-only import):
normal loose 54 / clipped 41 / drift 25 / clean 30, crowded clipped 25 / drift 25 (crowded only clipped / drift,
as in v6), i.e. 27 / 33 / 25 / 15 % overall; scaled proportionally if fewer candidates.
Sets (in creation order, each excludes the images of the sets before it): fresh1 seed 20261211 (round 1),
fresh2 seed 20261212 (round 2, PREREG_R2.md).
    python -I v10_triage/scripts/01_build_fresh.py --name fresh2
Writes data/<name>/input/images/*.jpg + X-AnyLabeling JSON and data/<name>/_eval/gt_key.json. Prints counts only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

V10 = Path(__file__).resolve().parent.parent
REPO = V10.parent
SEEDS = {"fresh1": 20261211, "fresh2": 20261212}  # creation order matters for exclusions
TARGET = {"normal": 150, "crowded": 50}
SPLIT = {"normal": {"loose_box": 54, "clipped_edge": 41, "offset_drift": 25, "clean_gt": 30},
         "crowded": {"clipped_edge": 25, "offset_drift": 25}}
CAT_CAP = 6


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def allocate(split: dict, n: int) -> list:
    """Defect list of length n with the split's proportions (largest remainder)."""
    tot = sum(split.values())
    raw = {k: v * n / tot for k, v in split.items()}
    cnt = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - cnt[k], reverse=True)[: n - sum(cnt.values())]:
        cnt[k] += 1
    return [k for k, c in cnt.items() for _ in range(c)]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", choices=list(SEEDS), default="fresh1")
    args = ap.parse_args()
    OUT = V10 / "data" / args.name
    rng = random.Random(SEEDS[args.name])
    demo = load(REPO / "v5_prod_pipeline" / "scripts" / "01_prepare_coco_demo.py", "v5_demo_prep")
    v4 = demo.load_v4_prep()
    excluded = set()
    earlier = list(SEEDS)[: list(SEEDS).index(args.name)]
    for p in [REPO / "v5_prod_pipeline" / "demo_data" / "coco" / "_eval" / "gt_key.json",
              *[REPO / "v6_precision_lab" / "data" / n / "_eval" / "gt_key.json" for n in ("heldout", "heldout2", "heldout3")],
              *[V10 / "data" / n / "_eval" / "gt_key.json" for n in earlier]]:
        excluded |= set(json.loads(p.read_text(encoding="utf-8")))
    coco = json.loads(demo.fetch(f"{demo.HF_BASE}/annotations/instances_val2017_mini500.json",
                                 REPO / "v6_precision_lab" / "data" / "raw" / "instances_val2017_mini500.json").read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    imgs = {im["id"]: im for im in coco["images"]}
    lic = {l["id"]: l.get("name", "") for l in coco.get("licenses", [])}
    by_img = {}
    for a in coco["annotations"]:
        if not a.get("iscrowd", 0):
            by_img.setdefault(a["image_id"], []).append(a)

    cands = {"normal": [], "crowded": []}
    for iid, anns in sorted(by_img.items()):
        im = imgs[iid]
        if im["file_name"] in excluded:
            continue
        w, h = im["width"], im["height"]
        boxes = [(a, demo.xyxy(a["bbox"], w, h), cats[a["category_id"]]) for a in anns]
        for a, b, cname in boxes:
            bw, bh = b[2] - b[0], b[3] - b[1]
            short, long_ = min(bw, bh), max(bw, bh)
            if b[0] < 3 or b[1] < 3 or b[2] > w - 3 or b[3] > h - 3:
                continue
            same = [ob for oa, ob, on in boxes if on == cname and oa["id"] != a["id"]]
            near = [ob for ob in same if demo.inter(demo.expand(b, 0.5), ob) > 0]
            touching = [ob for ob in same if demo.inter(demo.expand(b, 0.25), ob) > 0 and min(ob[2] - ob[0], ob[3] - ob[1]) >= 30]
            rec = {"image_id": iid, "file": im["file_name"], "w": w, "h": h, "label": cname, "gt": b,
                   "license": lic.get(im.get("license"), ""), "flickr_url": im.get("flickr_url", ""), "neighbours": same}
            if not near and 40 <= short and long_ <= 0.6 * min(w, h):
                cands["normal"].append(rec)
            elif touching and short >= 35 and long_ <= 0.6 * min(w, h):
                cands["crowded"].append(rec)
    for v in cands.values():
        rng.shuffle(v)

    used, per = set(), {}
    chosen = {}
    for stratum in ("crowded", "normal"):  # crowded first: its pool is smaller
        out = []
        for c in cands[stratum]:
            if len(out) >= TARGET[stratum]:
                break
            if c["image_id"] in used or per.get(c["label"], 0) >= CAT_CAP:
                continue
            out.append(c)
            used.add(c["image_id"])
            per[c["label"]] = per.get(c["label"], 0) + 1
        chosen[stratum] = out

    img_dir = OUT / "input" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    key = {}
    for stratum, recs in chosen.items():
        schedule = allocate(SPLIT[stratum], len(recs))
        rng.shuffle(schedule)
        for c, d_type in zip(recs, schedule):
            demo.fetch(f"{demo.HF_BASE}/images/val2017/{c['file']}", img_dir / c["file"])
            inp = v4.inject_defect(c["gt"], d_type, c["w"], c["h"], rng)
            shapes = [demo.shape(c["label"], inp)]
            if stratum == "crowded":
                crop = v4.compute_square_crop(inp, c["w"], c["h"])
                shapes += [demo.shape(c["label"], nb, protected=True) for nb in c["neighbours"] if demo.inter(nb, crop) > 0]
            doc = {"version": "2.4.4", "flags": {}, "shapes": shapes, "imagePath": c["file"], "imageData": None,
                   "imageHeight": c["h"], "imageWidth": c["w"]}
            (img_dir / c["file"]).with_suffix(".json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
            key[c["file"]] = {"case": stratum, "label": c["label"], "defect_type": d_type, "gt_bbox": c["gt"],
                              "input_bbox": inp, "iou_before": v4.box_iou(inp, c["gt"]), "coco_image_id": c["image_id"],
                              "license": c["license"], "flickr_url": c["flickr_url"], "n_protected_neighbours": len(shapes) - 1}
    (OUT / "_eval").mkdir(parents=True, exist_ok=True)
    (OUT / "_eval" / "gt_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = {s: {d: sum(1 for k in key.values() if k["case"] == s and k["defect_type"] == d) for d in SPLIT[s]} for s in SPLIT}
    print(f"pool: normal {len(cands['normal'])} candidates, crowded {len(cands['crowded'])}; excluded {len(excluded)} images")
    print(f"prepared {len(key)} boxes: {counts}")


if __name__ == "__main__":
    main()
