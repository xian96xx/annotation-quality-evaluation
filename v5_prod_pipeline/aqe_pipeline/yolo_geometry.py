"""Optional YOLO geometry mode (no LLM): a trained single-class detector + the v10-shaped KEEP / REPLACE / REVIEW rule.

Built for the v11 Track B detector (YOLO11m trained on 448x448 PanoUAV crops; weights stay outside the repo), but any
Ultralytics detection weights work. The detection (conf >= ``conf``) that overlaps the existing box most is selected
and the rule has the same shape as the frozen v10 SAM 3 rule (sam3_geometry.py):

  REVIEW   no kept detection overlaps the box, agreement a = IoU(detection, box) < 0.30,
           or two or more kept detections overlap the box at IoU >= 0.30 (ambiguous)
  KEEP     a >= 0.85: the detector already agrees with the existing box, keep it unchanged
  REPLACE  otherwise take the detector box

Zero-box tasks take the top-confidence kept detection; none -> not found; two or more -> review.

These thresholds are carried over from v10; they were not re-tuned for YOLO. In v11 Track B (bench40, n_eval = 32)
the same rule with conf 0.20-0.35 was reported in v11_panouav_qa/results/track_b_yolo11m_report.md; there an
overlap counted as ambiguous at IoU > 0, here at IoU >= 0.30 as in v10, so routing can differ on crowded crops.

Crop modes:
  local_crop  (default, matches Track B training) refine boxes: square 1.6x crop around the box, resized to imgsz;
              detections are mapped back to full-image pixels. Zero-box tasks have no box, so they use the full frame.
  full        the full frame at imgsz.

torch / ultralytics live in a separate venv. The pipeline runs ``<yolo-python> -m aqe_pipeline.yolo_geometry --worker``
and exchanges JSON lines through files, as sam3_geometry does. AQE_YOLO_FAKE=1 replaces the detector by the bounding box
of the non-background pixels of the synthetic test images (tests only), in the same crop / map-back path.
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
DEFAULT_CONF = 0.25
T_KEEP = 0.85
T_LOW = 0.30
AMBIG_IOU = 0.30
STORE_CONF = 0.05   # the worker returns every detection at or above this confidence
DEFAULT_IMGSZ = 448
CROP_MODES = ("local_crop", "full")
REVIEW_REASONS = ("yolo_not_found", "yolo_low_agreement", "yolo_ambiguous")


def iou(a, b) -> float:
    """Same definition and 4-decimal rounding as sam3_geometry / v10 scoring."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return round(inter / u, 4) if u > 0 else 0.0


def kept(instances, conf: float = DEFAULT_CONF) -> list[dict]:
    return [i for i in instances if i["score"] >= conf]


def select(instances, coarse, conf: float = DEFAULT_CONF):
    """Kept detection with the highest IoU with the box (ties: higher confidence); None if none overlaps it."""
    cands = kept(instances, conf)
    if not cands:
        return None
    best = max(cands, key=lambda i: (iou(i["box"], coarse), i["score"]))
    return best if iou(best["box"], coarse) > 0 else None


def decide_refine(instances, coarse, conf: float = DEFAULT_CONF) -> tuple[str, list, dict]:
    """(decision, final box, info) for an existing box."""
    cands = kept(instances, conf)
    sel = select(instances, coarse, conf)
    a = iou(sel["box"], coarse) if sel else 0.0
    info = {"agreement": a, "n_kept": len(cands), "n_overlap": sum(iou(i["box"], coarse) >= AMBIG_IOU for i in cands),
            "score": sel["score"] if sel else 0.0, "det_box": sel["box"] if sel else None, "conf_threshold": conf}
    if sel is None:
        return "REVIEW", list(coarse), {**info, "review_reason": "yolo_not_found"}
    if a < T_LOW:
        return "REVIEW", list(coarse), {**info, "review_reason": "yolo_low_agreement"}
    if info["n_overlap"] >= 2:
        return "REVIEW", list(coarse), {**info, "review_reason": "yolo_ambiguous"}
    if a >= T_KEEP:
        return "KEEP", list(coarse), info
    return "REPLACE", list(sel["box"]), info


def decide_zero_box(instances, conf: float = DEFAULT_CONF) -> tuple[str, list | None, dict]:
    """(decision, box or None, info) for a zero-box task (no existing box)."""
    cands = kept(instances, conf)
    if not cands:
        return "REVIEW", None, {"n_kept": 0, "score": 0.0, "det_box": None, "conf_threshold": conf,
                                "review_reason": "zero_box_not_found"}
    top = max(cands, key=lambda i: i["score"])
    info = {"n_kept": len(cands), "score": top["score"], "det_box": top["box"], "conf_threshold": conf}
    if len(cands) >= 2:
        return "REVIEW", list(top["box"]), {**info, "review_reason": "yolo_ambiguous"}
    return "FOUND", list(top["box"]), info


# ---------------------------------------------------------------- crops (pure Pillow, shared by fake and real worker)
def view_for(img, coarse, crop_mode: str, imgsz: int):
    """(view image, crop box in full-image px, scale x, scale y): what the detector sees and how to map back."""
    from PIL import Image

    from . import geometry as geo

    if crop_mode == "local_crop" and coarse:
        crop = geo.compute_square_crop(coarse, img.width, img.height)
        tile = img.crop(tuple(crop)).resize((imgsz, imgsz), Image.Resampling.BICUBIC)
        return tile, crop, (crop[2] - crop[0]) / imgsz, (crop[3] - crop[1]) / imgsz
    return img, [0, 0, img.width, img.height], 1.0, 1.0


def map_back(box, crop, sx: float, sy: float, img_w: int, img_h: int) -> list[float]:
    x1 = min(max(crop[0] + box[0] * sx, 0.0), float(img_w))
    y1 = min(max(crop[1] + box[1] * sy, 0.0), float(img_h))
    x2 = min(max(crop[0] + box[2] * sx, 0.0), float(img_w))
    y2 = min(max(crop[1] + box[3] * sy, 0.0), float(img_h))
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


# ---------------------------------------------------------------- worker (runs inside the YOLO env)
def _fake_detect(view) -> list[dict]:
    """Tests only: bounding box of the pixels that differ from the background of v5_test_helpers.make_image."""
    from PIL import Image, ImageChops

    diff = ImageChops.difference(view, Image.new("RGB", view.size, (96, 110, 120))).convert("L").point(
        lambda v: 255 if v > 40 else 0)
    bb = diff.getbbox()
    return [{"box": [float(v) for v in bb], "score": 0.9}] if bb else []


def run_worker(req_path: Path, resp_path: Path, weights: str, device: str, imgsz: int, crop_mode: str):
    from .render import load_image

    reqs = [json.loads(line) for line in req_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fake = os.environ.get("AQE_YOLO_FAKE") == "1"
    meta = {"weights": "fake" if fake else str(weights), "device": "fake" if fake else device, "imgsz": imgsz,
            "crop_mode": crop_mode}
    out, t0 = [], time.time()
    model = dev = None
    if not fake:
        import torch
        import ultralytics
        from ultralytics import YOLO

        dev = (0 if torch.cuda.is_available() else "cpu") if device == "auto" else (0 if device == "cuda" else device)
        model = YOLO(str(weights))
        meta.update(device="cuda" if dev == 0 else str(dev), torch=torch.__version__, ultralytics=ultralytics.__version__,
                    gpu=torch.cuda.get_device_name(0) if dev == 0 else "", load_s=round(time.time() - t0, 1))
    images: dict[str, object] = {}
    t_inf = time.time()
    for r in reqs:
        if r["image"] not in images:
            images.clear()  # requests come sorted by box id, so boxes of one image are adjacent
            images[r["image"]] = load_image(Path(r["image"]))
        img = images[r["image"]]
        view, crop, sx, sy = view_for(img, r.get("coarse"), crop_mode, imgsz)
        if fake:
            raw = _fake_detect(view)
        else:
            res = model.predict(source=view, imgsz=imgsz, conf=STORE_CONF, device=dev, verbose=False)[0]
            raw = []
            if res.boxes is not None and len(res.boxes) > 0:
                raw = [{"box": [float(v) for v in b], "score": round(float(c), 4)}
                       for b, c in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist())]
        inst = [{"box": map_back(d["box"], crop, sx, sy, img.width, img.height), "score": d["score"]} for d in raw]
        inst.sort(key=lambda d: -d["score"])
        out.append({"id": r["id"], "instances": inst, "crop_box": crop})
    meta["requests"] = len(reqs)
    meta["ms_per_request"] = round((time.time() - t_inf) * 1000.0 / max(1, len(reqs)), 2)
    if not fake and dev == 0:
        import torch

        meta["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    meta["seconds"] = round(time.time() - t0, 1)
    resp_path.write_text("\n".join(json.dumps(o) for o in [{"_meta": meta}] + out) + "\n", encoding="utf-8")


class YoloRunner:
    """Launches the worker under the YOLO environment's interpreter and returns {id: {"instances": [...]}}."""

    def __init__(self, python_exe: str, weights: str, device: str = "auto", conf: float = DEFAULT_CONF,
                 imgsz: int = DEFAULT_IMGSZ, crop_mode: str = "local_crop", timeout: float = 7200):
        if crop_mode not in CROP_MODES:
            raise ValueError(f"crop_mode must be one of {CROP_MODES}")
        self.python_exe = python_exe
        self.weights = weights
        self.device = device
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.crop_mode = crop_mode
        self.timeout = timeout
        self.meta: dict = {}

    @classmethod
    def from_env_dir(cls, env: str, weights: str, device: str = "auto", conf: float = DEFAULT_CONF,
                     imgsz: int = DEFAULT_IMGSZ, crop_mode: str = "local_crop"):
        """``env`` is a venv directory (Scripts/python.exe or bin/python) or a python executable."""
        p = Path(env)
        exe = None
        if p.is_file():
            exe = str(p)
        else:
            for cand in (p / "Scripts" / "python.exe", p / "bin" / "python"):
                if cand.is_file():
                    exe = str(cand)
                    break
        if exe is None:
            raise FileNotFoundError(f"no python interpreter found for the YOLO env {p}")
        if os.environ.get("AQE_YOLO_FAKE") != "1" and not Path(weights).is_file():
            raise FileNotFoundError(f"YOLO weights not found: {weights}")
        return cls(exe, weights, device, conf, imgsz, crop_mode)

    def run(self, requests: list[dict], work_dir: Path) -> dict:
        work_dir.mkdir(parents=True, exist_ok=True)
        req_p, resp_p = work_dir / "yolo_requests.jsonl", work_dir / "yolo_responses.jsonl"
        req_p.write_text("\n".join(json.dumps(r) for r in requests) + "\n", encoding="utf-8")
        if resp_p.exists():
            resp_p.unlink()
        env = dict(os.environ, PYTHONPATH=str(V5_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        proc = subprocess.run([self.python_exe, "-m", "aqe_pipeline.yolo_geometry", "--worker", "--requests", str(req_p),
                               "--responses", str(resp_p), "--weights", str(self.weights), "--device", self.device,
                               "--imgsz", str(self.imgsz), "--crop-mode", self.crop_mode],
                              cwd=str(V5_ROOT), env=env, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=self.timeout)
        if proc.returncode != 0 or not resp_p.is_file():
            raise RuntimeError(f"YOLO worker failed ({proc.returncode}): {proc.stderr[-800:]}")
        lines = [json.loads(x) for x in resp_p.read_text(encoding="utf-8").splitlines() if x.strip()]
        self.meta = lines[0].get("_meta", {}) if lines else {}
        return {o["id"]: o for o in lines[1:]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="YOLO worker (run with the YOLO environment's python)")
    ap.add_argument("--worker", action="store_true", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--responses", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    ap.add_argument("--crop-mode", default="local_crop", choices=list(CROP_MODES))
    a = ap.parse_args(argv)
    run_worker(Path(a.requests), Path(a.responses), a.weights, a.device, a.imgsz, a.crop_mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
