"""Error anatomy of a finished v5 run vs COCO GT: signed per-edge errors and systematic bias.

Signed edge error, normalised by the GT box size (positive = AI edge lies INSIDE the GT box, i.e. too tight):
    left = (ai.x1 - gt.x1) / gt.w      right = (gt.x2 - ai.x2) / gt.w
    top  = (ai.y1 - gt.y1) / gt.h      bottom = (gt.y2 - ai.y2) / gt.h
Bias is estimated on "clean-semantics" boxes (final IoU >= --min-iou), so gross semantic failures
(wrong part / wrong instance) do not dominate the precision estimate. Output: JSON + Markdown.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

V6_ROOT = Path(__file__).resolve().parent.parent
REPO = V6_ROOT.parent


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def signed_errors(ai, gt):
    gw, gh = gt[2] - gt[0], gt[3] - gt[1]
    return {"left": (ai[0] - gt[0]) / gw, "top": (ai[1] - gt[1]) / gh,
            "right": (gt[2] - ai[2]) / gw, "bottom": (gt[3] - ai[3]) / gh}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workdir", default=str(REPO / "v5_prod_pipeline" / "runs" / "coco_demo_final"))
    ap.add_argument("--gt", default=str(REPO / "v5_prod_pipeline" / "demo_data" / "coco" / "_eval" / "gt_key.json"))
    ap.add_argument("--min-iou", type=float, default=0.80)
    ap.add_argument("--out", default=str(V6_ROOT / "results" / "v5_error_anatomy"))
    args = ap.parse_args()

    gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    db = Path(args.workdir).resolve() / "run.sqlite"
    conn = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT b.*, i.rel_path FROM boxes b JOIN images i ON i.image_id=b.image_id "
                        "WHERE b.route='vlm' AND b.final_bbox_json != ''").fetchall()
    conn.close()

    recs = []
    for r in rows:
        k = gt.get(Path(r["rel_path"]).name)
        if not k:
            continue
        final = json.loads(r["final_bbox_json"])
        g = k["gt_bbox"]
        e = signed_errors(final, g)
        recs.append({"image": r["rel_path"], "case": k["case"], "label": k["label"], "defect": k["defect_type"],
                     "iou": round(iou(final, g), 4), "kept_original": r["r1_action"] == "keep",
                     **{f"e_{s}": round(v, 4) for s, v in e.items()}})

    clean = [x for x in recs if x["iou"] >= args.min_iou and not x["kept_original"]]
    sides = ["left", "top", "right", "bottom"]
    bias = {s: round(sum(x[f"e_{s}"] for x in clean) / len(clean), 4) for s in sides} if clean else {}
    mae = {s: round(sum(abs(x[f"e_{s}"]) for x in clean) / len(clean), 4) for s in sides} if clean else {}
    out = {"n_boxes": len(recs), "n_clean_semantics": len(clean), "min_iou": args.min_iou,
           "bias_positive_means_too_tight": bias, "mean_abs_edge_error": mae, "boxes": recs}
    Path(args.out + ".json").parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"# v5 演示框误差解剖（{len(recs)} 个 VLM 框；精度统计用 IoU≥{args.min_iou} 且非 keep 的 {len(clean)} 个）", "",
             "边误差 = 按 GT 宽/高归一化的有符号偏差，正值 = AI 边在 GT 内侧（偏紧）。", "",
             "| 边 | 系统偏差（均值） | 平均绝对误差 |", "|---|---:|---:|"]
    for s in sides:
        lines.append(f"| {s} | {bias.get(s, 0):+.4f} | {mae.get(s, 0):.4f} |")
    lines += ["", "| 图片 | 类型 | 类别 | 缺陷 | IoU | 左 | 上 | 右 | 下 |", "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for x in sorted(recs, key=lambda x: x["iou"]):
        lines.append(f"| {x['image']} | {x['case']} | {x['label']} | {x['defect']} | {x['iou']} | "
                     f"{x['e_left']:+.3f} | {x['e_top']:+.3f} | {x['e_right']:+.3f} | {x['e_bottom']:+.3f} |")
    Path(args.out + ".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
