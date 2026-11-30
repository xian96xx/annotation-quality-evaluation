"""Round 5: SAM outputs for the tiny-drone video sets (run with the SAM env python; never reads GT at t).

For every centre frame t that went through R1 (runs/<set>_r1/run.sqlite):
  frame t          : native SAM with prompts M0 (R1 box) and INPUT (defective box)      -> E1 and rules A/B
  keyframes t+-16  : native SAM with the keyframe box (simulated human box)             -> rules A1/A2
  neighbours t+-2/4: native SAM with the R1 box of frame t                               -> rule B1
Writes results/sam_outputs_<device>_<set>.json (boxes only).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

V7 = Path(__file__).resolve().parent.parent
REPO = V7.parent
sys.path.insert(0, str(V7))
import sam_refine  # noqa: E402,F401
from aqe_pipeline.render import load_image  # noqa: E402
from sam_refine.runner import SamBoxRefiner  # noqa: E402

NEIGHBOURS = (-4, -2, 2, 4)


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", required=True, help="track_explore or track_confirm")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--manifest", default=str(REPO.parent / "_envs" / "sam2-cpu" / "env_manifest.json"))
    args = ap.parse_args()
    run_sam = load(V7 / "scripts" / "01_run_sam.py", "v7_run_sam")
    data = V7 / "data" / args.set
    kf = json.loads((data / "keyframes.json").read_text(encoding="utf-8"))
    ctx = json.loads((data / "context.json").read_text(encoding="utf-8"))
    items = list(run_sam.run_db_items(args.set, V7 / "runs" / f"{args.set}_r1" / "run.sqlite"))
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    sam = SamBoxRefiner(manifest["checkpoint"], device=args.device)
    print(f"device={sam.device} items={len(items)}", flush=True)
    t0 = time.perf_counter()
    for n, it in enumerate(items, 1):
        name = Path(it["image"]).name
        m0 = it["prompts"]["M0"]
        it["results"] = sam.refine_image(np.asarray(load_image(Path(it.pop("path")))), it["prompts"])
        it["keyframes"] = {}
        for s, k in kf[name].items():
            rgb = np.asarray(load_image(data / "context" / k["file"]))
            it["keyframes"][s] = {"human_box": k["box"], **sam.refine_image(rgb, {"KF": k["box"]})["KF"]}
        it["neighbours"] = {}
        for s in NEIGHBOURS:
            rgb = np.asarray(load_image(data / "context" / ctx[name][str(s)]))
            it["neighbours"][str(s)] = sam.refine_image(rgb, {"M0": m0})["M0"]
        print(f"  {n}/{len(items)}", flush=True)
    meta = {"device": sam.device, "gpu": sam.gpu_name, "wall_s": round(time.perf_counter() - t0, 2),
            "items": len(items), "neighbours": list(NEIGHBOURS), "checkpoint_sha256": manifest.get("checkpoint_sha256")}
    out = V7 / "results" / f"sam_outputs_{sam.device}_{args.set}.json"
    out.write_text(json.dumps({"meta": meta, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
