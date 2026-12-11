"""Optional SAM 3 geometry mode (no LLM): text-prompted instances + the v10 triage rule.

SAM 3 (Hugging Face ``facebook/sam3``, gated, Meta SAM License; weights are not shipped here) finds every
instance of the box's class in the full image. The kept instance (score >= 0.5) that overlaps the existing box
most is selected, and the rule pre-registered and confirmed in v10_triage (round 1, PREREG.md) decides:

  REVIEW   no kept candidate overlaps the box, agreement a = IoU(SAM 3 box, box) < 0.30,
           or two or more kept candidates overlap the box at IoU >= 0.3 (ambiguous)
  KEEP     a >= 0.85: SAM 3 already agrees with the existing box, keep it unchanged
  REPLACE  otherwise take the SAM 3 box

Zero-box tasks take the top-scoring kept instance; none -> not found; two or more kept instances -> review
(which instance is meant is ambiguous; a conservative rule that v10 did not test).

torch / transformers live in a separate venv. The pipeline runs
``<sam3-python> -m aqe_pipeline.sam3_geometry --worker`` and exchanges JSON lines through files, as sam_snap
does, so the base pipeline keeps depending on Pillow only. AQE_SAM3_FAKE=1 replaces SAM 3 by the bounding box
of the non-background pixels of the synthetic test images (tests only).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

V5_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "facebook/sam3"
TAU = 0.5          # keep instances with score >= 0.5 (v9 / v10 PREREG)
T_KEEP = 0.85      # v10 round 1, frozen 2026-12-11
T_LOW = 0.30
AMBIG_IOU = 0.3
STORE_SCORE = 0.05  # the worker returns every instance at or above this score
REVIEW_REASONS = ("sam3_not_found", "sam3_low_agreement", "sam3_ambiguous")


def iou(a, b) -> float:
    """Same definition and 4-decimal rounding as v8/v10 scoring, so the frozen thresholds act identically."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return round(inter / u, 4) if u > 0 else 0.0


def kept(instances, tau: float = TAU) -> list[dict]:
    return [i for i in instances if i["score"] >= tau]


def select(instances, coarse, tau: float = TAU):
    """Kept instance with the highest IoU with the box (ties: higher score); None if none overlaps it."""
    cands = kept(instances, tau)
    if not cands:
        return None
    best = max(cands, key=lambda i: (iou(i["box"], coarse), i["score"]))
    return best if iou(best["box"], coarse) > 0 else None


def decide_refine(instances, coarse) -> tuple[str, list, dict]:
    """(decision, final box, info) for an existing box."""
    cands = kept(instances)
    sel = select(instances, coarse)
    a = iou(sel["box"], coarse) if sel else 0.0
    info = {"agreement": a, "n_kept": len(cands), "n_overlap": sum(iou(i["box"], coarse) >= AMBIG_IOU for i in cands),
            "score": sel["score"] if sel else 0.0, "sam_box": sel["box"] if sel else None}
    if sel is None:
        return "REVIEW", list(coarse), {**info, "review_reason": "sam3_not_found"}
    if a < T_LOW:
        return "REVIEW", list(coarse), {**info, "review_reason": "sam3_low_agreement"}
    if info["n_overlap"] >= 2:
        return "REVIEW", list(coarse), {**info, "review_reason": "sam3_ambiguous"}
    if a >= T_KEEP:
        return "KEEP", list(coarse), info
    return "REPLACE", list(sel["box"]), info


def decide_zero_box(instances) -> tuple[str, list | None, dict]:
    """(decision, box or None, info) for a zero-box task (no existing box)."""
    cands = kept(instances)
    if not cands:
        return "REVIEW", None, {"n_kept": 0, "score": 0.0, "sam_box": None, "review_reason": "zero_box_not_found"}
    top = max(cands, key=lambda i: i["score"])
    info = {"n_kept": len(cands), "score": top["score"], "sam_box": top["box"]}
    if len(cands) >= 2:
        return "REVIEW", list(top["box"]), {**info, "review_reason": "sam3_ambiguous"}
    return "FOUND", list(top["box"]), info


# ---------------------------------------------------------------- worker (runs inside the SAM 3 env)
def _fake_instances(image_path: str) -> list[dict]:
    """Tests only: bounding box of the pixels that differ from the background of v5_test_helpers.make_image."""
    from PIL import Image, ImageChops

    from .render import load_image

    im = load_image(Path(image_path))
    diff = ImageChops.difference(im, Image.new("RGB", im.size, (96, 110, 120))).convert("L").point(lambda v: 255 if v > 40 else 0)
    bb = diff.getbbox()
    return [{"box": [float(v) for v in bb], "score": 0.9}] if bb else []


def run_worker(req_path: Path, resp_path: Path, model_id: str, device: str):
    reqs = [json.loads(line) for line in req_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    groups: dict[tuple, list[str]] = {}
    for r in reqs:
        groups.setdefault((r["image"], r["label"]), []).append(r["id"])
    fake = os.environ.get("AQE_SAM3_FAKE") == "1"
    meta = {"model": "fake" if fake else model_id, "device": "fake" if fake else device}
    out, t0 = [], time.time()
    if fake:
        for (image, _label), ids in groups.items():
            inst = _fake_instances(image)
            out += [{"id": i, "instances": inst} for i in ids]
    else:
        import torch
        import transformers
        from transformers import Sam3Model, Sam3Processor

        from .render import load_image

        dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        dtype = torch.bfloat16 if dev == "cuda" else torch.float32
        model = Sam3Model.from_pretrained(model_id, dtype=dtype).to(dev).eval()
        proc = Sam3Processor.from_pretrained(model_id)
        meta.update(device=dev, dtype=str(dtype), transformers=transformers.__version__, torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "", load_s=round(time.time() - t0, 1))
        for (image, label), ids in groups.items():
            img = load_image(Path(image))
            inputs = proc(images=img, text=label, return_tensors="pt").to(dev)
            for k, v in list(inputs.items()):
                if hasattr(v, "is_floating_point") and v.is_floating_point():
                    inputs[k] = v.to(dtype)
            with torch.inference_mode():
                outputs = model(**inputs)
            res = proc.post_process_instance_segmentation(outputs, threshold=STORE_SCORE, mask_threshold=0.5,
                                                          target_sizes=[[img.height, img.width]])[0]
            inst = [{"box": [round(float(v), 1) for v in b], "score": round(float(s), 4)}
                    for b, s in zip(res["boxes"].float().cpu().tolist(), res["scores"].float().cpu().tolist())]
            inst.sort(key=lambda d: -d["score"])
            out += [{"id": i, "instances": inst} for i in ids]
        if dev == "cuda":
            meta["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    meta["images"] = len(groups)
    meta["seconds"] = round(time.time() - t0, 1)
    resp_path.write_text("\n".join(json.dumps(o) for o in [{"_meta": meta}] + out) + "\n", encoding="utf-8")


class Sam3Runner:
    """Launches the worker under the SAM 3 environment's interpreter and returns {id: {"instances": [...]}}."""

    def __init__(self, python_exe: str, model: str = DEFAULT_MODEL, device: str = "auto", timeout: float = 7200):
        self.python_exe = python_exe
        self.model = model
        self.device = device
        self.timeout = timeout
        self.meta: dict = {}

    @classmethod
    def from_env_dir(cls, env: str, model: str = DEFAULT_MODEL, device: str = "auto"):
        """``env`` is a venv directory (Scripts/python.exe or bin/python) or a python executable."""
        p = Path(env)
        if p.is_file():
            return cls(str(p), model, device)
        for cand in (p / "Scripts" / "python.exe", p / "bin" / "python"):
            if cand.is_file():
                return cls(str(cand), model, device)
        raise FileNotFoundError(f"no python interpreter found for the SAM 3 env {p}")

    def run(self, requests: list[dict], work_dir: Path) -> dict:
        work_dir.mkdir(parents=True, exist_ok=True)
        req_p, resp_p = work_dir / "sam3_requests.jsonl", work_dir / "sam3_responses.jsonl"
        req_p.write_text("\n".join(json.dumps(r) for r in requests) + "\n", encoding="utf-8")
        if resp_p.exists():
            resp_p.unlink()
        env = dict(os.environ, PYTHONPATH=str(V5_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   HF_HUB_DISABLE_SYMLINKS_WARNING="1")
        proc = subprocess.run([self.python_exe, "-m", "aqe_pipeline.sam3_geometry", "--worker", "--requests", str(req_p),
                               "--responses", str(resp_p), "--model", self.model, "--device", self.device],
                              cwd=str(V5_ROOT), env=env, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=self.timeout)
        if proc.returncode != 0 or not resp_p.is_file():
            raise RuntimeError(f"SAM 3 worker failed ({proc.returncode}): {proc.stderr[-800:]}")
        lines = [json.loads(x) for x in resp_p.read_text(encoding="utf-8").splitlines() if x.strip()]
        self.meta = lines[0].get("_meta", {}) if lines else {}
        return {o["id"]: o for o in lines[1:]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="SAM 3 worker (run with the SAM 3 environment's python)")
    ap.add_argument("--worker", action="store_true", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--responses", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a = ap.parse_args(argv)
    run_worker(Path(a.requests), Path(a.responses), a.model, a.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
