"""Second geometry opinion for the v10 round-2 triage rule: SAM 2.1 prompted from the SAM 3 box. No GT is read.

    <sam2-env>\\Scripts\\python.exe v10_triage/scripts/03_sam2_crosscheck.py --sam3 <sam3_outputs.json> --out <file>
        [--image-root <dir>]    (default: the exam's own data folders, or v10_triage/data/<set>/input/images)

For every item whose SAM 3 output has a selected box (v9 rule), one image embedding and three prompts:
  box     the SAM 3 box itself
  box125  the SAM 3 box grown by 25 % of its width / height on each side (clamped to the image)
  point   the centre of the SAM 3 box as one positive point, multimask output (all 3 masks kept)
Masks become boxes with v7 `sam_refine.postprocess.mask_to_box`. SAM 2.1 hiera-tiny, the same checkpoint as v7.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

V10 = Path(__file__).resolve().parent.parent
REPO = V10.parent
sys.path.insert(0, str(REPO / "v7_sam_refine"))
sys.path.insert(0, str(REPO / "v9_sam3_geometry" / "scripts"))
sys.path.insert(0, str(REPO / "v8_local_vlm" / "scripts"))
from lvlm_common import SETS  # noqa: E402
from v9_select import select  # noqa: E402


def grow(b, f, w, h):
    dx, dy = (b[2] - b[0]) * f, (b[3] - b[1]) * f
    return [max(0.0, b[0] - dx), max(0.0, b[1] - dy), min(float(w), b[2] + dx), min(float(h), b[3] + dy)]


def image_path(item, image_root: Path | None) -> Path:
    if image_root is not None:
        return image_root / item["image"]
    if item["set"] in SETS:
        return REPO / SETS[item["set"]] / "data" / item["set"] / "input" / "images" / item["image"]
    return V10 / "data" / item["set"] / "input" / "images" / item["image"]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam3", required=True, help="SAM 3 outputs (v9 01_run_sam3.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-root", default=None)
    ap.add_argument("--checkpoint", default=os.environ.get("SAM2_CHECKPOINT"),
                    help="sam2.1_hiera_tiny.pt (default: $SAM2_CHECKPOINT); v7 env/setup_sam_env.py puts it in <env>/checkpoints")
    args = ap.parse_args()
    if not args.checkpoint:
        ap.error("give --checkpoint or set SAM2_CHECKPOINT")

    import numpy as np
    from PIL import Image
    from sam_refine.postprocess import mask_to_box
    from sam_refine.runner import SamBoxRefiner

    ref = SamBoxRefiner(args.checkpoint, device="auto")
    pred, torch = ref.predictor, ref.torch
    items = [it for it in json.loads(Path(args.sam3).read_text(encoding="utf-8"))["items"] if it.get("coarse") is not None]
    root = Path(args.image_root) if args.image_root else None
    out, t0 = [], time.time()
    for n, it in enumerate(items, 1):
        sel = select(it["instances"], it["coarse"])
        rec = {"set": it["set"], "image": it["image"], "sam3_box": sel["box"] if sel else None, "results": {}}
        if sel:
            img = Image.open(image_path(it, root)).convert("RGB")
            w, h = img.size
            b = sel["box"]
            with torch.inference_mode():
                pred.set_image(np.asarray(img))
                for name, prompt in (("box", b), ("box125", grow(b, 0.25, w, h))):
                    masks, scores, _ = pred.predict(box=np.asarray(prompt, dtype=np.float32)[None, :], multimask_output=False)
                    sb, st = mask_to_box(np.asarray(masks[0]) > 0)
                    rec["results"][name] = {"prompt": [round(v, 1) for v in prompt], "sam_box": sb, "score": round(float(scores[0]), 4)}
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                masks, scores, _ = pred.predict(point_coords=np.asarray([[cx, cy]], dtype=np.float32),
                                                point_labels=np.asarray([1], dtype=np.int32), multimask_output=True)
                multi = []
                for m, s in zip(masks, scores):
                    mb, st = mask_to_box(np.asarray(m) > 0)
                    multi.append({"box": mb, "score": round(float(s), 4), "area": st["area"]})
                rec["results"]["point"] = multi
        out.append(rec)
        if n % 50 == 0 or n == len(items):
            print(f"[{n}/{len(items)}] {time.time() - t0:.0f}s", flush=True)
    meta = {"model": "SAM 2.1 hiera-tiny", "device": ref.device, "gpu": ref.gpu_name, "load_s": ref.load_s,
            "seconds": round(time.time() - t0, 1), "sam3": Path(args.sam3).name}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"meta": meta, "items": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("meta:", json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
