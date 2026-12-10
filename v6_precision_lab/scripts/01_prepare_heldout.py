"""Build the v6 held-out COCO refine benchmark (24 boxes, zero image overlap with the v5 demo).

Reuses the v5 demo helpers (download, candidate geometry, X-AnyLabeling shape) and v4 `inject_defect`
through read-only imports, so the defect protocol is identical to v4/v5.
Strata: normal 16 (loose 5 / clipped 5 / drift 4 / clean 2), tiny 18-34 px 4 (loose 2 / clipped 1 /
clean 1), crowded same-class 4 (clipped 2 / drift 2). Ground truth goes to data/heldout/_eval/gt_key.json
and is read only by the evaluation script. Only counts are printed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path

V6_ROOT = Path(__file__).resolve().parent.parent
REPO = V6_ROOT.parent

SCHEDULES = {
    # name: (seed, counts, defect schedule)
    "heldout": (20261201, {"crowded": 4, "tiny": 4, "normal": 16}, {
        "normal": ["loose_box"] * 5 + ["clipped_edge"] * 5 + ["offset_drift"] * 4 + ["clean_gt"] * 2,
        "tiny": ["loose_box", "loose_box", "clipped_edge", "clean_gt"],
        "crowded": ["clipped_edge", "clipped_edge", "offset_drift", "offset_drift"]}),
    "heldout2": (20261203, {"crowded": 3, "tiny": 3, "normal": 10}, {
        "normal": ["loose_box"] * 3 + ["clipped_edge"] * 3 + ["offset_drift"] * 2 + ["clean_gt"] * 2,
        "tiny": ["loose_box", "clipped_edge", "clean_gt"],
        "crowded": ["clipped_edge", "clipped_edge", "offset_drift"]}),
    # v7 confirmation set for rule E1 (pre-registered in v7_sam_refine/PLAN.md before generation)
    "heldout3": (20261204, {"crowded": 5, "tiny": 5, "normal": 20}, {
        "normal": ["loose_box"] * 6 + ["clipped_edge"] * 6 + ["offset_drift"] * 5 + ["clean_gt"] * 3,
        "tiny": ["loose_box", "loose_box", "clipped_edge", "clipped_edge", "clean_gt"],
        "crowded": ["clipped_edge", "clipped_edge", "clipped_edge", "offset_drift", "offset_drift"]}),
}


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", choices=sorted(SCHEDULES), default="heldout")
    args = ap.parse_args()
    seed, counts, schedule = SCHEDULES[args.name]
    OUT = V6_ROOT / "data" / args.name
    rng = random.Random(seed)
    demo = load(REPO / "v5_prod_pipeline" / "scripts" / "01_prepare_coco_demo.py", "v5_demo_prep")
    v4 = demo.load_v4_prep()

    excluded: set[str] = set()
    earlier = list(SCHEDULES)[: list(SCHEDULES).index(args.name)]  # only sets created before this one
    for prev in [REPO / "v5_prod_pipeline" / "demo_data" / "coco" / "_eval" / "gt_key.json",
                 *[V6_ROOT / "data" / n / "_eval" / "gt_key.json" for n in earlier]]:
        if prev.is_file():
            excluded |= set(json.loads(prev.read_text(encoding="utf-8")))

    ann_p = demo.fetch(f"{demo.HF_BASE}/annotations/instances_val2017_mini500.json",
                       V6_ROOT / "data" / "raw" / "instances_val2017_mini500.json")
    coco = json.loads(ann_p.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    imgs = {im["id"]: im for im in coco["images"]}
    lic = {l["id"]: l.get("name", "") for l in coco.get("licenses", [])}
    by_img: dict[int, list] = {}
    for a in coco["annotations"]:
        if not a.get("iscrowd", 0):
            by_img.setdefault(a["image_id"], []).append(a)

    cands = {"normal": [], "tiny": [], "crowded": []}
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
            elif not near and 18 <= short < 35 and long_ <= 80:
                cands["tiny"].append(rec)
            elif touching and short >= 35 and long_ <= 0.6 * min(w, h):
                cands["crowded"].append(rec)
    for v in cands.values():
        rng.shuffle(v)

    used: set[int] = set()

    def pick(pool, n, cat_cap=2):
        out, per = [], {}
        for c in pool:
            if len(out) >= n:
                break
            if c["image_id"] in used or per.get(c["label"], 0) >= cat_cap:
                continue
            out.append(c)
            used.add(c["image_id"])
            per[c["label"]] = per.get(c["label"], 0) + 1
        if len(out) < n:
            raise SystemExit(f"not enough candidates ({len(out)}/{n})")
        return out

    chosen = {k: pick(cands[k], n) for k, n in counts.items()}
    schedule = {k: list(v) for k, v in schedule.items()}
    for k in schedule:
        rng.shuffle(schedule[k])

    img_dir = OUT / "input" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    key = {}
    for case, recs in chosen.items():
        for i, c in enumerate(recs):
            demo.fetch(f"{demo.HF_BASE}/images/val2017/{c['file']}", img_dir / c["file"])
            d_type = schedule[case][i]
            inp = v4.inject_defect(c["gt"], d_type, c["w"], c["h"], rng)
            shapes = [demo.shape(c["label"], inp)]
            if case == "crowded":
                crop = v4.compute_square_crop(inp, c["w"], c["h"])
                shapes += [demo.shape(c["label"], nb, protected=True) for nb in c["neighbours"] if demo.inter(nb, crop) > 0]
            doc = {"version": "2.4.4", "flags": {}, "shapes": shapes, "imagePath": c["file"], "imageData": None,
                   "imageHeight": c["h"], "imageWidth": c["w"]}
            (img_dir / c["file"]).with_suffix(".json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
            key[c["file"]] = {"case": case, "label": c["label"], "defect_type": d_type, "gt_bbox": c["gt"],
                              "input_bbox": inp, "iou_before": v4.box_iou(inp, c["gt"]),
                              "size_bucket": v4.size_bucket(c["gt"]), "coco_image_id": c["image_id"],
                              "license": c["license"], "flickr_url": c["flickr_url"],
                              "n_protected_neighbours": len(shapes) - 1}
    (OUT / "_eval").mkdir(parents=True, exist_ok=True)
    (OUT / "_eval" / "gt_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"prepared {len(key)} held-out boxes {({k: len(v) for k, v in chosen.items()})}; "
          f"excluded {len(excluded)} v5 demo images -> {OUT / 'input'}")


if __name__ == "__main__":
    main()
