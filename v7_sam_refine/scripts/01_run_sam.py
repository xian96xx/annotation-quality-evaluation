"""Run SAM 2.1 on every prompt box of the v6 held-out sets and the v5 demo (run with the SAM env python).

    E:\\...\\sam2-cpu\\Scripts\\python.exe v7_sam_refine/scripts/01_run_sam.py --device cpu

Reads only prompts and images (never ground truth):
  v6 sets : INPUT (defective coarse box), M0 (R1), M1 (P2), H (P2 if high confidence else R1 + bias shrink)
  v5 demo : FINAL (R2 / zero-box final box) and INPUT (coarse box or Stage-1 box)
Writes results/sam_outputs_<device>.json with raw SAM boxes, scores, component stats and timing.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

V7 = Path(__file__).resolve().parent.parent
REPO = V7.parent
sys.path.insert(0, str(V7))
sys.path.insert(0, str(REPO / "v6_precision_lab"))
import sam_refine  # noqa: E402,F401
from aqe_pipeline.render import load_image  # noqa: E402
from precision_lab.snap import apply_bias  # noqa: E402
from sam_refine.runner import SamBoxRefiner  # noqa: E402


def ro(db: Path):
    conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def v6_items(name: str, shrink: dict):
    v6 = REPO / "v6_precision_lab"
    p2_path = v6 / "runs" / f"{name}_p2" / "p2_results.json"
    p2 = json.loads(p2_path.read_text(encoding="utf-8")) if p2_path.is_file() else None  # set 3: R1 only
    conn = ro(v6 / "runs" / f"{name}_r1" / "run.sqlite")
    rows = conn.execute("SELECT b.*, i.path, i.rel_path FROM boxes b JOIN images i ON i.image_id=b.image_id "
                        "WHERE b.mode='refine' AND b.route='vlm' AND b.r1_bbox_json != '' ORDER BY b.box_id").fetchall()
    conn.close()
    for r in rows:
        m0 = json.loads(r["r1_bbox_json"])
        prompts = {"INPUT": json.loads(r["work_bbox_json"]), "M0": m0}
        if p2 is not None:
            pr = p2[r["box_id"]]
            m2 = apply_bias(m0, shrink) if r["r1_action"] == "refine" else list(m0)
            prompts.update(M1=pr["p2_bbox"], H=pr["p2_bbox"] if pr["confidence"] == "high" else m2)
        yield {"set": name, "box_id": r["box_id"], "image": r["rel_path"], "path": r["path"], "label": r["label"],
               "r1_action": r["r1_action"], "prompts": prompts}


def run_db_items(name: str, db: Path):
    """Any v5 run stopped after R1 (refine and zero-box): prompts INPUT (coarse / Stage-1 box) and M0 (R1 box)."""
    conn = ro(db)
    rows = conn.execute("SELECT b.*, i.path, i.rel_path FROM boxes b JOIN images i ON i.image_id=b.image_id "
                        "WHERE b.route='vlm' AND b.r1_bbox_json != '' ORDER BY b.box_id").fetchall()
    conn.close()
    for r in rows:
        inp = r["work_bbox_json"] if r["mode"] == "refine" else r["s1_bbox_json"]
        yield {"set": name, "box_id": r["box_id"], "image": r["rel_path"], "path": r["path"], "label": r["label"],
               "mode": r["mode"], "r1_action": r["r1_action"], "r1_confidence": r["r1_confidence"],
               "prompts": {"INPUT": json.loads(inp), "M0": json.loads(r["r1_bbox_json"])}}


def v5_items():
    conn = ro(REPO / "v5_prod_pipeline" / "runs" / "coco_demo_final" / "run.sqlite")
    rows = conn.execute("SELECT b.*, i.path, i.rel_path FROM boxes b JOIN images i ON i.image_id=b.image_id "
                        "WHERE b.route='vlm' AND b.final_bbox_json != '' ORDER BY b.box_id").fetchall()
    conn.close()
    for r in rows:
        inp = r["work_bbox_json"] if r["mode"] == "refine" else r["s1_bbox_json"]
        yield {"set": "v5_demo", "box_id": r["box_id"], "image": r["rel_path"], "path": r["path"], "label": r["label"],
               "mode": r["mode"], "prompts": {"FINAL": json.loads(r["final_bbox_json"]), "INPUT": json.loads(inp)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--manifest", default=str(REPO.parent / "_envs" / "sam2-cpu" / "env_manifest.json"),
                    help="env_manifest.json written by env/setup_sam_env.py (default: <repo parent>/_envs/sam2-cpu)")
    ap.add_argument("--sets", default="heldout,heldout2,v5_demo", help="comma list: heldout, heldout2, heldout3, v5_demo")
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. heldout3")
    ap.add_argument("--multimask", action="store_true", help="also record SAM's 3 multimask candidates (round 4)")
    ap.add_argument("--expand-prompt", type=float, default=0.0,
                    help="also prompt with the R1 box grown by this fraction per side, named M0x (round 4: 0.10)")
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    anatomy = json.loads((REPO / "v6_precision_lab" / "results" / "v5_error_anatomy.json").read_text(encoding="utf-8"))
    shrink = {k: -v for k, v in anatomy["bias_positive_means_too_tight"].items()}

    items = []
    for s in [x.strip() for x in args.sets.split(",") if x.strip()]:
        if s == "v5_demo":
            items += list(v5_items())
        elif s.startswith("drone"):  # drone (round 3), drone2 (round-4 confirmation)
            items += list(run_db_items(s, V7 / "runs" / f"{s}_r1" / "run.sqlite"))
        else:
            items += list(v6_items(s, shrink))
    sam = SamBoxRefiner(manifest["checkpoint"], device=args.device)
    print(f"device={sam.device} {sam.gpu_name} load={sam.load_s}s items={len(items)}", flush=True)
    t0 = time.perf_counter()
    for k, it in enumerate(items, 1):
        rgb = np.asarray(load_image(Path(it["path"])))
        if args.expand_prompt > 0 and "M0" in it["prompts"]:  # round-4 rule X4: R1 box grown by a fraction per side
            x1, y1, x2, y2 = it["prompts"]["M0"]
            dx, dy = args.expand_prompt * (x2 - x1), args.expand_prompt * (y2 - y1)
            h, w = rgb.shape[:2]
            it["prompts"]["M0x"] = [max(0.0, x1 - dx), max(0.0, y1 - dy), min(float(w), x2 + dx), min(float(h), y2 + dy)]
        it["results"] = sam.refine_image(rgb, it["prompts"], multimask=args.multimask)
        it.pop("path")
        if k % 10 == 0 or k == len(items):
            print(f"  {k}/{len(items)}", flush=True)
    wall = round(time.perf_counter() - t0, 2)
    embeds = [it["results"]["_timing"]["embed_ms"] for it in items]
    preds = [v["predict_ms"] for it in items for n, v in it["results"].items() if n != "_timing"]
    import importlib.metadata as md

    meta = {"device": sam.device, "gpu": sam.gpu_name, "model_load_s": sam.load_s, "wall_s": wall,
            "images": len(items), "prompts": len(preds),
            "embed_ms_median": sorted(embeds)[len(embeds) // 2], "predict_ms_median": sorted(preds)[len(preds) // 2],
            "torch": sam.torch.__version__, "sam2": md.version("SAM-2"),
            "checkpoint_sha256": manifest.get("checkpoint_sha256"),
            "multimask": bool(args.multimask), "expand_prompt": args.expand_prompt}
    out = V7 / "results" / f"sam_outputs_{sam.device}{'_' + args.tag if args.tag else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
