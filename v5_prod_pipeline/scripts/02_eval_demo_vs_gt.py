"""Score a finished v5 demo run against the COCO ground truth written by 01_prepare_coco_demo.py.

Reads the run's run.sqlite (read-only) and demo_data/coco/_eval/gt_key.json, then writes
results/<name>_eval.csv and results/<name>_eval.md. GT is used ONLY here, after all VLM rounds.

Triage check (the pipeline never saw GT): a VLM box is "bad" when its final IoU vs GT < --bad-iou
(default 0.75) or the zero-box search abstained. We report how many bad boxes the GT-free signals
routed to a human, and how many bad boxes slipped into the auto-accepted pool.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
from pathlib import Path

V5_ROOT = Path(__file__).resolve().parent.parent


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return round(inter / ua, 4) if ua > 0 else 0.0


def cerr(a, b):
    return round(math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2), 1)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--gt", default=str(V5_ROOT / "demo_data" / "coco" / "_eval" / "gt_key.json"))
    ap.add_argument("--name", default="coco_demo")
    ap.add_argument("--bad-iou", type=float, default=0.75)
    args = ap.parse_args()

    gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    db = Path(args.workdir).resolve() / "run.sqlite"
    conn = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT b.*, i.rel_path FROM boxes b JOIN images i ON i.image_id = b.image_id "
                        "WHERE b.route != 'protected' ORDER BY i.rel_path").fetchall()
    conn.close()

    recs = []
    for r in rows:
        k = gt.get(Path(r["rel_path"]).name)
        if k is None:
            continue
        reasons = json.loads(r["review_reasons_json"] or "[]")
        final = json.loads(r["final_bbox_json"]) if r["final_bbox_json"] else None
        g = k["gt_bbox"]
        rec = {
            "image": r["rel_path"], "case": k["case"], "label": k["label"], "defect_type": k["defect_type"],
            "size_bucket": k["size_bucket"], "status": r["status"], "needs_review": r["needs_review"],
            "signal_flagged": int(any(x != "audit_sample" for x in reasons)), "reasons": ";".join(reasons),
            "r1_action": r["r1_action"], "r2_action": r["r2_action"],
            "r1_conf": r["r1_confidence"], "r2_conf": r["r2_confidence"],
            "iou_before": k.get("iou_before"), "iou_after": iou(final, g) if final else 0.0,
            "center_err_before": cerr(k["input_bbox"], g) if k.get("input_bbox") and k["case"] != "p0" else None,
            "center_err_after": cerr(final, g) if final else None,
            "s1_iou": iou(json.loads(r["s1_bbox_json"]), g) if r["s1_bbox_json"] else None,
            "r1_iou": iou(json.loads(r["r1_bbox_json"]), g) if r["r1_bbox_json"] else None,
        }
        if rec["iou_before"] is not None and k["case"] != "p0":
            rec["delta_iou"] = round(rec["iou_after"] - rec["iou_before"], 4)
        else:
            rec["delta_iou"] = None
        recs.append(rec)

    out_dir = V5_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = list(recs[0].keys())
    with (out_dir / f"{args.name}_eval.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(recs)

    refine = [x for x in recs if x["case"] in ("normal", "tiny", "crowded")]
    defect = [x for x in refine if x["defect_type"] != "clean_gt"]
    zb = [x for x in recs if x["case"] == "zero_box"]
    vlm = refine + zb
    bad = [x for x in vlm if x["iou_after"] < args.bad_iou]
    good = [x for x in vlm if x["iou_after"] >= args.bad_iou]
    L = []
    L.append(f"# v5 COCO 演示集对 GT 评测（{len(recs)} 个框任务，bad 阈值 IoU<{args.bad_iou}）\n")
    L.append("| 指标 | 修前 | 修后 |\n|---|---:|---:|")
    L.append(f"| 粗框精修 {len(refine)} 框均值 IoU | {mean([x['iou_before'] for x in refine])} | {mean([x['iou_after'] for x in refine])} |")
    L.append(f"| 其中注入缺陷 {len(defect)} 框均值 IoU | {mean([x['iou_before'] for x in defect])} | {mean([x['iou_after'] for x in defect])} |")
    L.append(f"| 粗框精修 IoU≥0.75 | {sum(x['iou_before'] >= 0.75 for x in refine)}/{len(refine)} | {sum(x['iou_after'] >= 0.75 for x in refine)}/{len(refine)} |")
    L.append(f"| 粗框精修 IoU≥0.85 | {sum(x['iou_before'] >= 0.85 for x in refine)}/{len(refine)} | {sum(x['iou_after'] >= 0.85 for x in refine)}/{len(refine)} |")
    L.append(f"| 零框 {len(zb)} 框：命中 / 均值 IoU（S1 粗框 → 终框） | {sum(1 for x in zb if x['s1_iou'] is not None)}/{len(zb)} · {mean([x['s1_iou'] for x in zb])} | {mean([x['iou_after'] for x in zb])} |")
    L.append("\n## 按样本类型 / 缺陷类型\n")
    L.append("| 分组 | n | 修前均值 IoU | 修后均值 IoU | ΔIoU 为正 |\n|---|---:|---:|---:|---:|")
    groups = {}
    for x in refine:
        groups.setdefault(f"case={x['case']}", []).append(x)
        groups.setdefault(f"defect={x['defect_type']}", []).append(x)
    for gname, xs in groups.items():
        pos = sum(1 for x in xs if (x["delta_iou"] or 0) > 0)
        L.append(f"| {gname} | {len(xs)} | {mean([x['iou_before'] for x in xs])} | {mean([x['iou_after'] for x in xs])} | {pos}/{len(xs)} |")
    L.append("\n## GT-free 分流 vs GT（流水线运行时未见 GT）\n")
    L.append("| | 修后 good（IoU≥阈值） | 修后 bad |\n|---|---:|---:|")
    L.append(f"| 信号分流进人工 | {sum(x['signal_flagged'] for x in good)} | {sum(x['signal_flagged'] for x in bad)} |")
    L.append(f"| 随机抽检进人工 | {sum(1 for x in good if x['needs_review'] and not x['signal_flagged'])} | "
             f"{sum(1 for x in bad if x['needs_review'] and not x['signal_flagged'])} |")
    L.append(f"| 自动通过 | {sum(1 for x in good if not x['needs_review'])} | {sum(1 for x in bad if not x['needs_review'])} |")
    adj = [x for x in vlm if x["r2_action"] == "adjust"]
    L.append(f"\nR2 自检：{len(vlm)} 个 VLM 框中 {len(adj)} 个被 R2 改动"
             + "".join(f"；{x['image']} R1 IoU {x['r1_iou']} → R2 {x['iou_after']}" for x in adj) + "。")
    L.append(f"R1 后均值 IoU {mean([x['r1_iou'] for x in vlm])} → R2 后 {mean([x['iou_after'] for x in vlm])}（{len(vlm)} 框）。")
    p0 = [x for x in recs if x["case"] == "p0"]
    L.append(f"\nP0 无效几何：{sum(x['needs_review'] for x in p0)}/{len(p0)} 直接进入人工队列（未调用 VLM）。")
    L.append(f"\n人工队列合计 {sum(x['needs_review'] for x in recs)}/{len(recs)} 个框任务。\n")
    L.append("## 逐框明细\n")
    L.append("| 图片 | 类型 | 类别 | 缺陷 | 尺寸 | 修前 | 修后 | R1/R2 | 置信 | 分流原因 |\n|---|---|---|---|---|---:|---:|---|---|---|")
    for x in recs:
        L.append(f"| {x['image']} | {x['case']} | {x['label']} | {x['defect_type']} | {x['size_bucket']} | "
                 f"{x['iou_before'] if x['iou_before'] is not None else '-'} | {x['iou_after']} | "
                 f"{x['r1_action'] or '-'}/{x['r2_action'] or '-'} | {x['r1_conf'] or '-'}/{x['r2_conf'] or '-'} | {x['reasons'] or '自动通过'} |")
    (out_dir / f"{args.name}_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:12]))
    print(f"-> {out_dir / (args.name + '_eval.md')}")


if __name__ == "__main__":
    main()
