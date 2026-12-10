"""Confirm the frozen v10 triage rule on the fresh set, as pre-registered in ../PREREG.md. GT is read only here.

    python -I v10_triage/scripts/02_confirm.py

Reads results/sam3_outputs_fresh1.json (made by v9 01_run_sam3.py --input-dir data/fresh1/input/images) and
data/fresh1/_eval/gt_key.json. Writes results/confirm_fresh1.md and results/confirm_fresh1.csv.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

V10 = Path(__file__).resolve().parent.parent
REPO = V10.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "v9_sam3_geometry" / "scripts"))
sys.path.insert(0, str(REPO / "v8_local_vlm" / "scripts"))
from lvlm_common import iou, mean  # noqa: E402
from triage_rule import FROZEN, decide  # noqa: E402
from v9_select import final_box  # noqa: E402

BAD, GROSS = 0.75, 0.5


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def build(items, gt):
    recs = []
    for it in items:
        g = gt[it["image"]]
        G = g["gt_bbox"]
        d, box = decide(it["instances"], it["coarse"], t_keep=FROZEN["t_keep"], t_low=FROZEN["t_low"],
                        ambiguous_to_review=FROZEN["ambiguous_to_review"], tau=FROZEN["tau"])
        recs.append({"image": it["image"], "case": g["case"], "defect": g["defect_type"], "label": it["label"],
                     "iou_coarse": iou(it["coarse"], G), "iou_sam3": iou(final_box(it["instances"], it["coarse"]), G),
                     "decision": d, "iou_final": iou(box, G)})
    return recs


def summarize(recs):
    n = len(recs)
    rev = [r for r in recs if r["decision"] == "REVIEW"]
    auto = [r for r in recs if r["decision"] != "REVIEW"]
    gross = [r for r in recs if r["iou_sam3"] < GROSS]
    caught = sum(r["decision"] == "REVIEW" for r in gross)
    rate = len(rev) / n
    return {"n": n, "review": len(rev), "rate": rate, "auto": len(auto),
            "auto_bad": sum(r["iou_final"] < BAD for r in auto), "auto_gross": sum(r["iou_final"] < GROSS for r in auto),
            "gross": len(gross), "caught": caught, "p": binom_sf(caught, len(gross), rate) if gross else float("nan"),
            "auto_mean": mean(r["iou_final"] for r in auto),
            "final_fixed": (sum(r["iou_final"] for r in auto) + len(rev)) / n}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    data = json.loads((V10 / "results" / "sam3_outputs_fresh1.json").read_text(encoding="utf-8"))
    gt = json.loads((V10 / "data" / "fresh1" / "_eval" / "gt_key.json").read_text(encoding="utf-8"))
    recs = build(data["items"], gt)
    s = summarize(recs)
    with (V10 / "results" / "confirm_fresh1.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)

    bad_rate = s["auto_bad"] / s["auto"] if s["auto"] else float("nan")
    ok1 = s["rate"] <= 0.25 and bad_rate <= 0.05
    ok2 = None if s["gross"] < 5 else s["p"] < 0.05
    n = s["n"]
    keep = [r for r in recs if r["decision"] == "KEEP"]
    L = ["# v10 确认：冻结的分流规则在新题上（COCO，没见过的图）", "",
         f"预注册：`v10_triage/PREREG.md`；规则 {FROZEN}。IoU 是与 COCO 真值的一致度（代理指标）。", "",
         f"## 1. 预注册判定（n = {n}）", "",
         "| 指标 | 结果 |", "|---|---:|",
         f"| 送人工比例 r | {s['rate']:.1%}（{s['review']}/{n}） |",
         f"| 自动通过的框里坏框（IoU < {BAD}） | {bad_rate:.1%}（{s['auto_bad']}/{s['auto']}） |",
         f"| 自动通过的框里大错（IoU < {GROSS}） | {s['auto_gross']} |",
         f"| SAM 3 大错被送人工（抓到率） | {s['caught']}/{s['gross']} |",
         f"| 随机抽审在同样比例下抓到这么多的概率（单侧二项） | p = {s['p']:.2g} |", "",
         f"- 判定一（r ≤ 25% 且坏框 ≤ 5%）：**{'达标' if ok1 else '不达标'}**。",
         f"- 判定二（抓到率显著高于 r）：**{'样本不足，无法判定' if ok2 is None else ('通过' if ok2 else '不通过')}**。", "",
         "## 2. 和不分流的对照（描述性）", "", "| 做法 | 送人工 | 平均 IoU | 坏框（<0.75） | 大错（<0.5） |", "|---|---:|---:|---:|---:|",
         f"| 全部保留粗框 | 0 | {mean(r['iou_coarse'] for r in recs):.3f} | {sum(r['iou_coarse'] < BAD for r in recs)} | {sum(r['iou_coarse'] < GROSS for r in recs)} |",
         f"| 全部用 SAM 3（v9 规则，不分流） | 0 | {mean(r['iou_sam3'] for r in recs):.3f} | {sum(r['iou_sam3'] < BAD for r in recs)} | {sum(r['iou_sam3'] < GROSS for r in recs)} |",
         f"| 分流：只看自动通过的 {s['auto']} 个 | — | {s['auto_mean']:.3f} | {s['auto_bad']} | {s['auto_gross']} |",
         f"| 分流 + 人工把送审的改到真值（理想化） | {s['review']} | {s['final_fixed']:.3f} | — | — |", "",
         f"- 原框不动（KEEP）{len(keep)} 个，其中本来就对的框 {sum(r['defect'] == 'clean_gt' for r in keep)} 个。", "",
         "## 3. 拆开看（描述性）", "", "| 分组 | n | 送人工 | 原框不动 | 换成 SAM 3 | 自动通过坏框 | 自动通过平均 IoU |", "|---|---:|---:|---:|---:|---:|---:|"]
    groups = defaultdict(list)
    for r in recs:
        groups[f"缺陷={r['defect']}"].append(r)
        groups[f"分层={r['case']}"].append(r)
    for gname in sorted(groups):
        g = groups[gname]
        auto = [r for r in g if r["decision"] != "REVIEW"]
        L.append(f"| {gname} | {len(g)} | {sum(r['decision'] == 'REVIEW' for r in g)} | {sum(r['decision'] == 'KEEP' for r in g)} | "
                 f"{sum(r['decision'] == 'REPLACE' for r in g)} | {sum(r['iou_final'] < BAD for r in auto)} | "
                 f"{mean(r['iou_final'] for r in auto):.3f} |")
    L += ["", "开发集（旧卷 98 题，已看过）上同一规则：送人工 15%，自动通过 83 个里坏框 3 个、大错 0 个。"]
    (V10 / "results" / "confirm_fresh1.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
