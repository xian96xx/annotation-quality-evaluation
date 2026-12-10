"""Round 5 diagnosis (exploration only): where does the error on tiny drones (short side < 35 px) come from?

Run with the SAM env python. Uses the 20 existing tiny refine boxes (round-3 drone + round-4 drone2 sets; both
already evaluated, so this is exploration data). Reads GT: the GT prompt is an *oracle* used only to measure
SAM's own ceiling at native resolution vs. inside a zoom window; it never enters a method.

  native : SAM on the whole 1920x1080 frame (what E1 does today)
  zK     : SAM on a square window of K x the prompt's long side (min 64 px) centred on the prompt (zoom.py)
Writes results/r5_diag_tiny_<device>.json and prints IoU and signed per-side errors (+ = box too big).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

V7 = Path(__file__).resolve().parent.parent
REPO = V7.parent
sys.path.insert(0, str(V7))
import sam_refine  # noqa: E402,F401
from aqe_pipeline.render import load_image  # noqa: E402
from sam_refine.postprocess import guarded  # noqa: E402
from sam_refine.runner import SamBoxRefiner  # noqa: E402
from sam_refine.zoom import zoom_window  # noqa: E402

KS = [3, 5, 8, 16]


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def side_err(b, g):
    """Signed per-side error in px, positive = the box extends beyond GT on that side."""
    return [g[0] - b[0], g[1] - b[1], b[2] - g[2], b[3] - g[3]]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--manifest", default=str(REPO.parent / "_envs" / "sam2-cpu" / "env_manifest.json"))
    args = ap.parse_args()
    run_sam = load(V7 / "scripts" / "01_run_sam.py", "v7_run_sam")
    v6 = load(REPO / "v6_precision_lab" / "scripts" / "03_eval_heldout.py", "v6_eval")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    sam = SamBoxRefiner(manifest["checkpoint"], device=args.device)

    items = []
    for name in ("drone", "drone2"):
        key = json.loads((V7 / "data" / name / "_eval" / "gt_key.json").read_text(encoding="utf-8"))
        for it in run_sam.run_db_items(name, V7 / "runs" / f"{name}_r1" / "run.sqlite"):
            k = key[Path(it["image"]).name]
            if k["case"] == "refine" and k["stratum"] == "tiny":
                it["gt"], it["defect"] = k["gt_bbox"], k["defect_type"]
                items.append(it)
    print(f"device={sam.device} tiny refine items={len(items)}", flush=True)

    for n, it in enumerate(items, 1):
        rgb = np.asarray(load_image(Path(it["path"])))
        h, w = rgb.shape[:2]
        g, m0 = it["gt"], it["prompts"]["M0"]
        res = {"native": sam.refine_image(rgb, {"GT": g, "M0": m0})}
        for k in KS:
            res[f"z{k}_GT"] = sam.refine_window(rgb, zoom_window(g, w, h, k=k), {"GT": g})
            res[f"z{k}_M0"] = sam.refine_window(rgb, zoom_window(m0, w, h, k=k), {"M0": m0})
        it["results"] = res
        it.pop("path")
        print(f"  {n}/{len(items)}", flush=True)

    iou = v6.iou
    rows = {}

    def add(tag, b, g):
        rows.setdefault(tag, []).append((iou(b, g) if b else 0.0, side_err(b, g) if b else [0, 0, 0, 0]))

    for it in items:
        g, m0, r = it["gt"], it["prompts"]["M0"], it["results"]
        add("R1 (M0)", m0, g)
        add("E1 = native SAM(M0) if refine", guarded(m0, r["native"]["M0"]["sam_box"])[0] if it["r1_action"] == "refine" else m0, g)
        add("native SAM(GT) [oracle]", r["native"]["GT"]["sam_box"], g)
        add("native SAM(M0) unguarded", r["native"]["M0"]["sam_box"], g)
        for k in KS:
            add(f"z{k} SAM(GT) [oracle]", r[f"z{k}_GT"]["GT"]["sam_box"], g)
            add(f"z{k} SAM(M0) unguarded", r[f"z{k}_M0"]["M0"]["sam_box"], g)
            zb = r[f"z{k}_M0"]["M0"]["sam_box"]
            add(f"z{k} E1-style (refine only, guard 0.70)", guarded(m0, zb)[0] if it["r1_action"] == "refine" else m0, g)
            add(f"z{k} all tiny (guard 0.70)", guarded(m0, zb)[0], g)
    print(f"\n{'variant':42} {'meanIoU':>8} {'>=.75':>6}   mean signed side err px (L,T,R,B; + = too big)   mean |err|")
    for tag, v in rows.items():
        ious = [x for x, _ in v]
        errs = np.array([e for _, e in v], dtype=float)
        print(f"{tag:42} {np.mean(ious):8.4f} {sum(x >= 0.75 for x in ious):3}/{len(ious)}   "
              f"{np.round(errs.mean(0), 2).tolist()!s:40}   {np.abs(errs).mean():.2f}")
    border = sum(int(it["results"][f"z{k}_M0"]["M0"]["touches_border"]) for it in items for k in KS)
    print(f"\nzoom masks touching the window border: {border}/{len(items) * len(KS)}")
    out = V7 / "results" / f"r5_diag_tiny_{sam.device}.json"
    out.write_text(json.dumps({"ks": KS, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
