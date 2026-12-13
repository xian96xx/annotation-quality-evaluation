"""Track B Step 3: Train YOLO11m on 448x448 PanoUAV human-keyframe crops."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch
from ultralytics import YOLO

DEFAULT_BASE = Path(r"D:\GPU-Workspace\Models\panouav_yolo_track_b")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-dir", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--weights", default="yolo11m.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="yolo11m_pano448")
    args = ap.parse_args()

    base = args.base_dir
    data_yaml = base / "yolo_dataset" / "dataset.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Missing dataset.yaml: {data_yaml}")

    weights_path = base / args.weights
    weights_arg = str(weights_path) if weights_path.is_file() else args.weights

    t0 = time.perf_counter()
    batch = args.batch
    results = None
    while True:
        try:
            model = YOLO(weights_arg)
            results = model.train(
                data=str(data_yaml),
                imgsz=448,
                epochs=args.epochs,
                patience=20,
                batch=batch,
                device=0,
                workers=args.workers,
                amp=True,
                optimizer="AdamW",
                lr0=1e-3,
                cos_lr=True,
                mosaic=0.8,
                close_mosaic=15,
                hsv_v=0.45,
                hsv_s=0.5,
                hsv_h=0.02,
                fliplr=0.5,
                scale=0.5,
                translate=0.2,
                project=str(base / "runs"),
                name=args.name,
                exist_ok=True,
            )
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch <= 16:
                raise
            batch = 16
            print("[WARN] CUDA OOM at batch=32, retrying with batch=16", flush=True)

    wall_s = round(time.perf_counter() - t0, 1)
    best_pt = base / "runs" / args.name / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))
    val_res = best_model.val(data=str(data_yaml), imgsz=448, batch=batch, device=0, workers=args.workers)

    metrics = {
        "best_pt": str(best_pt),
        "batch_used": batch,
        "epochs_arg": args.epochs,
        "wall_seconds": wall_s,
        "wall_minutes": round(wall_s / 60.0, 2),
        "map50": round(float(val_res.box.map50), 4),
        "map50_95": round(float(val_res.box.map), 4),
        "precision": round(float(val_res.box.mp), 4),
        "recall": round(float(val_res.box.mr), 4),
        "save_dir": str(getattr(results, "save_dir", base / "runs" / args.name)),
    }
    out_json = base / "val_metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== VAL METRICS ===", flush=True)
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
