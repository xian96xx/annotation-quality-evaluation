"""Contact sheet of the scored items where the local model trails Claude the most (R1), to eyeball failure modes.

    D:\\dev\\python\\python.exe -I v8_local_vlm/scripts/03_overlay.py --model-tag <tag> [--n 12]

Needs results/<tag>_vs_claude.csv from 02_eval.py. Green (thick) = GT, white = INPUT, cyan = Claude R1,
red = local R1. Writes results/<tag>_worst.jpg; *.jpg in results/ is gitignored (crops of COCO / DUT images).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lvlm_common import V8, gt_path, ro  # noqa: E402

TILE, COLS = 320, 4
COLORS = {"GT": (60, 200, 60), "INPUT": (235, 235, 235), "CLAUDE": (230, 200, 0), "LOCAL": (40, 40, 240)}


def boxes_for(workdir: Path, image: str) -> tuple[str, list, list]:
    conn = ro(workdir / "run.sqlite")
    try:
        for r in conn.execute("SELECT b.work_bbox_json, b.r1_bbox_json, i.path, i.rel_path FROM boxes b "
                              "JOIN images i ON i.image_id = b.image_id WHERE b.route = 'vlm'"):
            if Path(r["rel_path"]).name == image:
                return r["path"], json.loads(r["work_bbox_json"]), json.loads(r["r1_bbox_json"])
    finally:
        conn.close()
    raise KeyError(image)


def tile_for(rec: dict, tag: str) -> np.ndarray:
    gt = json.loads(gt_path(rec["set"]).read_text(encoding="utf-8"))[rec["image"]]["gt_bbox"]
    path, inp, local = boxes_for(V8 / "runs" / f"{rec['set']}__{tag}", rec["image"])
    _, _, claude = boxes_for(V8 / "runs" / f"{rec['set']}__claude_e1", rec["image"])
    boxes = {"GT": gt, "INPUT": inp, "CLAUDE": claude, "LOCAL": local}
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    x0 = min(b[0] for b in boxes.values()); y0 = min(b[1] for b in boxes.values())
    x1 = max(b[2] for b in boxes.values()); y1 = max(b[3] for b in boxes.values())
    side = max(x1 - x0, y1 - y0) * 1.3 + 20
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sx, sy = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    ex, ey = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    crop = img[sy:ey, sx:ex]
    s = TILE / max(crop.shape[:2])
    crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_CUBIC)
    tile = np.full((TILE, TILE, 3), 25, np.uint8)
    tile[:crop.shape[0], :crop.shape[1]] = crop
    for key in ("INPUT", "GT", "CLAUDE", "LOCAL"):
        b = boxes[key]
        p1 = (int(round((b[0] - sx) * s)), int(round((b[1] - sy) * s)))
        p2 = (int(round((b[2] - sx) * s)), int(round((b[3] - sy) * s)))
        cv2.rectangle(tile, p1, p2, COLORS[key], 3 if key == "GT" else 1)
    head = np.full((46, TILE, 3), 25, np.uint8)
    cv2.putText(head, f"{rec['set']} {rec['image'][:16]} {rec['defect']}", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(head, f"IoU in {float(rec['iou_input']):.2f} C {float(rec['c_iou_r1']):.2f} "
                      f"L {float(rec['l_iou_r1']):.2f} ({rec['l_action']})", (6, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([head, tile])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()
    with (V8 / "results" / f"{args.model_tag}_vs_claude.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("mode") == "refine" and r["nontiny"] == "True"
                and r["view_same_local"] == "True" and r["view_same_claude"] == "True"]
    rows.sort(key=lambda r: float(r["l_iou_r1"]) - float(r["c_iou_r1"]))
    tiles = [tile_for(r, args.model_tag) for r in rows[: args.n]]
    while len(tiles) % COLS:
        tiles.append(np.full_like(tiles[0], 25))
    grid = [np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)]
    legend = np.full((34, grid[0].shape[1], 3), 25, np.uint8)
    x = 8
    for key, label in (("GT", "GT (thick)"), ("INPUT", "INPUT"), ("CLAUDE", "Claude R1"), ("LOCAL", "local R1")):
        cv2.rectangle(legend, (x, 10), (x + 22, 24), COLORS[key], 2)
        cv2.putText(legend, label, (x + 30, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        x += 60 + 11 * len(label)
    out = V8 / "results" / f"{args.model_tag}_worst.jpg"
    cv2.imencode(".jpg", np.vstack([legend] + grid), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(out))
    print("wrote", out)


if __name__ == "__main__":
    main()
