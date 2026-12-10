"""Confirm the frozen round-2 rule (round 1 + SAM 2.1 cross-check) on fresh2, as pre-registered in ../PREREG_R2.md.
GT is read only here.

    python -I v10_triage/scripts/05_confirm_r2.py

Reads results/sam3_outputs_fresh2.json, results/sam2_cross_fresh2.json and data/fresh2/_eval/gt_key.json.
Writes results/confirm_fresh2.md and results/confirm_fresh2.csv. The round-1 rule on fresh2 is reported as well
(descriptive: a second independent estimate of round 1).
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

V10 = Path(__file__).resolve().parent.parent
REPO = V10.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "v9_sam3_geometry" / "scripts"))
sys.path.insert(0, str(REPO / "v8_local_vlm" / "scripts"))
from lvlm_common import iou, mean  # noqa: E402
from triage_rule import FROZEN, FROZEN_R2, cross_agreement, decide, decide_r2  # noqa: E402
from v9_select import final_box  # noqa: E402

_spec = importlib.util.spec_from_file_location("v10_confirm", Path(__file__).resolve().parent / "02_confirm.py")
_r1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_r1)
binom_sf, summarize, BAD, GROSS = _r1.binom_sf, _r1.summarize, _r1.BAD, _r1.GROSS


def build(items, cross, gt):
    recs = []
    for it in items:
        g = gt[it["image"]]
        G = g["gt_bbox"]
        cr = cross.get(it["image"])
        d2, b2 = decide_r2(it["instances"], it["coarse"], cr)
        d1, b1 = decide(it["instances"], it["coarse"], **{k: FROZEN[k] for k in ("t_keep", "t_low", "ambiguous_to_review", "tau")})
        c = cross_agreement(cr, FROZEN_R2["cross"])
        recs.append({"image": it["image"], "case": g["case"], "defect": g["defect_type"], "label": it["label"],
                     "iou_coarse": iou(it["coarse"], G), "iou_sam3": iou(final_box(it["instances"], it["coarse"]), G),
                     "cross_c": round(c, 4) if c is not None else "", "decision_r1": d1, "iou_final_r1": iou(b1, G),
                     "decision": d2, "iou_final": iou(b2, G)})
    return recs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    items = json.loads((V10 / "results" / "sam3_outputs_fresh2.json").read_text(encoding="utf-8"))["items"]
    cross = {c["image"]: c for c in json.loads((V10 / "results" / "sam2_cross_fresh2.json").read_text(encoding="utf-8"))["items"]}
    gt = json.loads((V10 / "data" / "fresh2" / "_eval" / "gt_key.json").read_text(encoding="utf-8"))
    recs = build(items, cross, gt)
    with (V10 / "results" / "confirm_fresh2.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    s2 = summarize(recs)
    s1 = summarize([{**r, "decision": r["decision_r1"], "iou_final": r["iou_final_r1"]} for r in recs])
    n = s2["n"]

    def verdict(s):
        bad_rate = s["auto_bad"] / s["auto"] if s["auto"] else float("nan")
        ok1 = s["rate"] <= 0.25 and bad_rate <= 0.05
        ok2 = None if s["gross"] < 5 else s["p"] < 0.05
        return bad_rate, ok1, ok2

    b2, ok1, ok2 = verdict(s2)
    b1, r1ok1, r1ok2 = verdict(s1)
    L = ["# v10 第二轮确认：第一轮规则 + SAM 2.1 交叉核对，在 fresh2 上（COCO，没见过的图）", "",
         f"预注册：`v10_triage/PREREG_R2.md`；规则 {FROZEN_R2}。IoU 是与 COCO 真值的一致度（代理指标）。", "",
         f"## 1. 预注册判定（n = {n}）", "", "| 指标 | 第二轮规则（判定用） | 第一轮规则（对照，描述性） |", "|---|---:|---:|",
         f"| 送人工比例 | {s2['rate']:.1%}（{s2['review']}/{n}） | {s1['rate']:.1%}（{s1['review']}/{n}） |",
         f"| 自动通过的框里坏框（IoU < {BAD}） | {b2:.1%}（{s2['auto_bad']}/{s2['auto']}） | {b1:.1%}（{s1['auto_bad']}/{s1['auto']}） |",
         f"| 自动通过的框里大错（IoU < {GROSS}） | {s2['auto_gross']} | {s1['auto_gross']} |",
         f"| SAM 3 大错被送人工 | {s2['caught']}/{s2['gross']}（p = {s2['p']:.2g}） | {s1['caught']}/{s1['gross']}（p = {s1['p']:.2g}） |",
         f"| 自动通过的框平均 IoU | {s2['auto_mean']:.3f} | {s1['auto_mean']:.3f} |",
         f"| 人工把送审的改到真值后的整体平均 IoU（理想化） | {s2['final_fixed']:.3f} | {s1['final_fixed']:.3f} |", "",
         f"- 判定一（送人工 ≤ 25% 且坏框 ≤ 5%）：**{'达标' if ok1 else '不达标'}**。"
         f"（第一轮规则在 fresh2 上：{'达标' if r1ok1 else '不达标'}，描述性）",
         f"- 判定二（大错抓到率显著高于送人工比例）：**{'样本不足，无法判定' if ok2 is None else ('通过' if ok2 else '不通过')}**。", "",
         "## 2. 对照（描述性）", "", "| 做法 | 平均 IoU | 坏框（<0.75） | 大错（<0.5） |", "|---|---:|---:|---:|",
         f"| 全部保留粗框 | {mean(r['iou_coarse'] for r in recs):.3f} | {sum(r['iou_coarse'] < BAD for r in recs)} | {sum(r['iou_coarse'] < GROSS for r in recs)} |",
         f"| 全部用 SAM 3（不分流） | {mean(r['iou_sam3'] for r in recs):.3f} | {sum(r['iou_sam3'] < BAD for r in recs)} | {sum(r['iou_sam3'] < GROSS for r in recs)} |", "",
         "## 3. 拆开看（第二轮规则，描述性）", "", "| 分组 | n | 送人工 | 原框不动 | 换成 SAM 3 | 自动通过坏框 | 自动通过平均 IoU |", "|---|---:|---:|---:|---:|---:|---:|"]
    groups = defaultdict(list)
    for r in recs:
        groups[f"缺陷={r['defect']}"].append(r)
        groups[f"分层={r['case']}"].append(r)
    for gname in sorted(groups):
        g = groups[gname]
        auto = [r for r in g if r["decision"] != "REVIEW"]
        L.append(f"| {gname} | {len(g)} | {sum(r['decision'] == 'REVIEW' for r in g)} | {sum(r['decision'] == 'KEEP' for r in g)} | "
                 f"{sum(r['decision'] == 'REPLACE' for r in g)} | {sum(r['iou_final'] < BAD for r in auto)} | {mean(r['iou_final'] for r in auto):.3f} |")
    L += ["", "开发集上同一规则（旧卷 + fresh1 合并，已看过）：送人工 24.0%，坏框 4.7%，大错 0。"]
    (V10 / "results" / "confirm_fresh2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
