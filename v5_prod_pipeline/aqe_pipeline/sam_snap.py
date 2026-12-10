"""Optional SAM 2.1 boundary-snapping stage (zero API, local CPU or NVIDIA GPU).

The VLM decides WHICH instance (its final box is the prompt); SAM 2.1 draws the pixel boundary.
Post-processing and guard are the ones pre-registered and evaluated in v7_sam_refine:
  * drop mask components smaller than 2% of the mask area, take the bounding box of the rest;
  * accept the SAM box only if IoU(SAM box, VLM box) >= 0.70, otherwise keep the VLM box.
torch / sam2 live in a separate environment (v7_sam_refine/env/setup_sam_env.py). The pipeline runs
``<sam-python> -m aqe_pipeline.sam_snap --worker`` and exchanges JSON lines through files, so the base
pipeline keeps depending on Pillow only.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import geometry as geo

MIN_COMPONENT_FRAC = 0.02
GUARD_MIN_IOU = 0.70
AGREEMENT_REVIEW = 0.85  # below this, triage routes the box to a human (`sam_disagree`)
SAM_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
V5_ROOT = Path(__file__).resolve().parent.parent


def mask_to_box(mask, min_frac: float = MIN_COMPONENT_FRAC):
    """Box [x1, y1, x2, y2] (x2/y2 exclusive) of the mask after dropping small components (needs numpy + cv2)."""
    import cv2
    import numpy as np

    m = np.asarray(mask).astype(np.uint8)
    total = int(m.sum())
    if total == 0:
        return None, {"area": 0, "kept_components": 0, "dropped_components": 0}
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= min_frac * total]
    if not keep:
        keep = [1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))]
    x1 = min(int(st[k, cv2.CC_STAT_LEFT]) for k in keep)
    y1 = min(int(st[k, cv2.CC_STAT_TOP]) for k in keep)
    x2 = max(int(st[k, cv2.CC_STAT_LEFT] + st[k, cv2.CC_STAT_WIDTH]) for k in keep)
    y2 = max(int(st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT]) for k in keep)
    return [float(x1), float(y1), float(x2), float(y2)], {
        "area": int(sum(st[k, cv2.CC_STAT_AREA] for k in keep)), "kept_components": len(keep),
        "dropped_components": n - 1 - len(keep)}


def guarded(prompt_box, sam_box, min_iou: float = GUARD_MIN_IOU):
    """(final_box, accepted, agreement) with agreement = IoU(SAM box, prompt box)."""
    if not sam_box:
        return list(prompt_box), False, 0.0
    agreement = geo.box_iou(sam_box, prompt_box)
    return (list(sam_box), True, agreement) if agreement >= min_iou else (list(prompt_box), False, agreement)


# ---------------------------------------------------------------- v7 round-5 rule A1: keyframe calibration
KEYFRAME_MIN_IOU = 0.5   # a keyframe counts only if SAM on it agrees with the human box at IoU >= 0.5
KEYFRAME_MAX_GAP = 16    # frames; the distance confirmed in v7 round 5 (keyframes at t-16 and t+16)


def keyframe_offsets(human, sam) -> list[float]:
    """Per-side offsets [left, top, right, bottom] (positive = outward) that move the SAM box onto the human
    keyframe box, as fractions of the SAM box width/height (same as v7 sam_refine.temporal.side_offsets)."""
    w, h = float(sam[2]) - float(sam[0]), float(sam[3]) - float(sam[1])
    if w <= 0 or h <= 0:
        raise ValueError("degenerate SAM box")
    return [(float(sam[0]) - float(human[0])) / w, (float(sam[1]) - float(human[1])) / h,
            (float(human[2]) - float(sam[2])) / w, (float(human[3]) - float(sam[3])) / h]


def apply_keyframe_offsets(box, offs) -> list[float]:
    w, h = float(box[2]) - float(box[0]), float(box[3]) - float(box[1])
    return [float(box[0]) - offs[0] * w, float(box[1]) - offs[1] * h,
            float(box[2]) + offs[2] * w, float(box[3]) + offs[3] * h]


# ---------------------------------------------------------------- worker (runs inside the SAM env)
def _fake_predict(prompt):
    """Deterministic stand-in used by tests (AQE_SAM_FAKE=1): shrink the prompt by 2 px per side."""
    x1, y1, x2, y2 = prompt
    return [x1 + 2, y1 + 2, x2 - 2, y2 - 2], 0.9


def run_worker(req_path: Path, resp_path: Path, checkpoint: str, device: str):
    reqs = [json.loads(line) for line in req_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_image: dict[str, list[dict]] = {}
    for r in reqs:
        by_image.setdefault(r["image"], []).append(r)
    fake = os.environ.get("AQE_SAM_FAKE") == "1"
    meta = {"device": "fake" if fake else device}
    out = []
    if fake:
        for r in reqs:
            box, score = _fake_predict(r["prompt"])
            out.append({"id": r["id"], "sam_box": box, "score": score})
    else:
        import numpy as np
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        from .render import load_image

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        meta.update(device=device, gpu=torch.cuda.get_device_name(0) if device == "cuda" else "")
        predictor = SAM2ImagePredictor(build_sam2(SAM_CONFIG, checkpoint, device=device))
        with torch.inference_mode():
            for image, items in by_image.items():
                predictor.set_image(np.array(load_image(Path(image))))  # writable copy for torch
                for r in items:
                    masks, scores, _ = predictor.predict(box=np.asarray(r["prompt"], dtype=np.float32)[None, :],
                                                         multimask_output=False)
                    box, stats = mask_to_box(np.asarray(masks[0]) > 0)
                    out.append({"id": r["id"], "sam_box": box, "score": round(float(scores[0]), 4), **stats})
    resp_path.write_text("\n".join(json.dumps(o) for o in [{"_meta": meta}] + out) + "\n", encoding="utf-8")


class SamSnapper:
    """Launches the worker under the SAM environment's interpreter and returns {id: result}."""

    def __init__(self, python_exe: str, checkpoint: str, device: str = "auto", timeout: float = 7200):
        self.python_exe = python_exe
        self.checkpoint = checkpoint
        self.device = device
        self.timeout = timeout
        self.meta: dict = {}

    @classmethod
    def from_env_dir(cls, env_dir: str, device: str = "auto"):
        man = json.loads((Path(env_dir) / "env_manifest.json").read_text(encoding="utf-8"))
        return cls(man["python"], man["checkpoint"], device)

    def snap(self, requests: list[dict], work_dir: Path) -> dict:
        work_dir.mkdir(parents=True, exist_ok=True)
        req_p, resp_p = work_dir / "sam_requests.jsonl", work_dir / "sam_responses.jsonl"
        req_p.write_text("\n".join(json.dumps(r) for r in requests) + "\n", encoding="utf-8")
        if resp_p.exists():
            resp_p.unlink()
        env = dict(os.environ, PYTHONPATH=str(V5_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        proc = subprocess.run([self.python_exe, "-m", "aqe_pipeline.sam_snap", "--worker", "--requests", str(req_p),
                               "--responses", str(resp_p), "--checkpoint", self.checkpoint, "--device", self.device],
                              cwd=str(V5_ROOT), env=env, capture_output=True, text=True, timeout=self.timeout)
        if proc.returncode != 0 or not resp_p.is_file():
            raise RuntimeError(f"SAM worker failed ({proc.returncode}): {proc.stderr[-800:]}")
        lines = [json.loads(x) for x in resp_p.read_text(encoding="utf-8").splitlines() if x.strip()]
        self.meta = lines[0].get("_meta", {}) if lines else {}
        return {o["id"]: o for o in lines[1:]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="SAM 2.1 worker (run with the SAM environment's python)")
    ap.add_argument("--worker", action="store_true", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--responses", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a = ap.parse_args(argv)
    run_worker(Path(a.requests), Path(a.responses), a.checkpoint, a.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
