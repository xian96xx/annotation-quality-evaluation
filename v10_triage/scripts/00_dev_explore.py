"""Development step for the v10 triage rule, on the v8/v9 exam only (already seen; never used to confirm).

    python -I v10_triage/scripts/00_dev_explore.py

Per scored refine item it computes GT-free signals of the v9 SAM 3 output (was a candidate found, agreement
a = IoU(selected SAM 3 box, coarse box), number of kept candidates overlapping the coarse box, score) and the
outcomes (IoU with GT of the coarse box and of the SAM 3 box). It then scores a small grid of rules
"REVIEW / KEEP coarse / REPLACE with SAM 3". Writes results/dev_explore.md.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

V10 = Path(__file__).resolve().parent.parent
REPO = V10.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "v9_sam3_geometry" / "scripts"))
sys.path.insert(0, str(REPO / "v8_local_vlm" / "scripts"))
from lvlm_common import gt_path, iou  # noqa: E402
from triage_rule import decide, signals  # noqa: E402


def load_exam():
    sam3 = {(it["set"], it["image"]): it for it in
            json.loads((REPO / "v9_sam3_geometry" / "results" / "sam3_outputs.json").read_text(encoding="utf-8"))["items"]}
    with (REPO / "v8_local_vlm" / "results" / "gemma4-12b-it-q4_K_M_think-off_e1_vs_claude.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("mode") == "refine" and r["nontiny"] == "True" and r["view_same_claude"] == "True"]
    gts, items = {}, []
    for r in rows:
        if r["set"] not in gts:
            gts[r["set"]] = json.loads(gt_path(r["set"]).read_text(encoding="utf-8"))
        it = sam3[(r["set"], r["image"])]
        items.append({"set": r["set"], "image": r["image"], "domain": r["domain"], "defect": r["defect"],
                      "gt": gts[r["set"]][r["image"]]["gt_bbox"], "coarse": it["coarse"], "instances": it["instances"]})
    return items


def score_rule(items, **kw):
    out = {"KEEP": [], "REPLACE": [], "REVIEW": []}
    for it in items:
        d, box = decide(it["instances"], it["coarse"], **kw)
        out[d].append(iou(box, it["gt"]) if box is not None else 0.0)
    auto = out["KEEP"] + out["REPLACE"]
    n = len(items)
    return {"review": len(out["REVIEW"]) / n, "keep": len(out["KEEP"]), "replace": len(out["REPLACE"]),
            "auto_bad": sum(x < 0.75 for x in auto), "auto_gross": sum(x < 0.5 for x in auto),
            "auto_mean": sum(auto) / len(auto) if auto else float("nan"),
            "final_if_review_fixed": (sum(auto) + len(out["REVIEW"])) / n}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    items = load_exam()
    n = len(items)
    L = ["# v10 开发：在旧卷上看分流信号和候选规则（只用于设计，不用于确认）", "",
         f"范围：v8/v9 那张卷上 {n} 道非超小 refine 题，用 v9 已有的 SAM 3 输出。", "",
         "## 1. 粗大错误（SAM 3 IoU < 0.5）和好框在各信号上的样子", "",
         "| 题 | 缺陷 | SAM 3 IoU | 找到重叠候选 | 一致度 a | 重叠候选数 | 分数 |", "|---|---|---:|---|---:|---:|---:|"]
    for it in items:
        s = signals(it["instances"], it["coarse"])
        sam_iou = iou(s["box"], it["gt"]) if s["box"] else iou(it["coarse"], it["gt"])
        if sam_iou < 0.5 or it["defect"] == "clean_gt":
            L.append(f"| {it['set']}/{it['image'][:12]} | {it['defect']} | {sam_iou:.2f} | {'是' if s['found'] else '否'} | "
                     f"{s['a']:.2f} | {s['n_overlap']} | {s['score']:.2f} |")
    L += ["", "## 2. 规则网格（REVIEW 的题假设人工改到真值，只是为了算「最终」一栏）", "",
          "| 保留阈值 t_keep | 送审阈值 t_low | 有歧义送审 | 送人工比例 | 原样保留 | 换成 SAM 3 | 自动通过里的坏框(<0.75) | 其中大错(<0.5) | 自动通过平均 IoU | 人工改完后的平均 IoU |",
          "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for t_keep in (1.01, 0.95, 0.90, 0.85, 0.80):
        for t_low in (0.0, 0.3, 0.4, 0.5):
            for amb in (False, True):
                r = score_rule(items, t_keep=t_keep, t_low=t_low, ambiguous_to_review=amb)
                L.append(f"| {'不保留' if t_keep > 1 else t_keep} | {t_low} | {'是' if amb else '否'} | {r['review']:.0%} | {r['keep']} | "
                         f"{r['replace']} | {r['auto_bad']} | {r['auto_gross']} | {r['auto_mean']:.3f} | {r['final_if_review_fixed']:.3f} |")
    (V10 / "results").mkdir(exist_ok=True)
    (V10 / "results" / "dev_explore.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
