"""Round 4b (PLAN.md): confirm the frozen propeller-disc rule on the fresh DUT TEST-split set (drone2).

Inputs : results/frozen_rule.json (from 05_explore_rules.py), results/sam_outputs_cpu_drone2.json (CPU, multimask +
         M0x prompts), data/drone2/_eval/gt_key.json (read only here), optional runs/drone2_v5x4/run.sqlite
Outputs: results/drone2_confirm.md, results/drone2_confirm.csv
Primary decision (pre-registered): X* - M0 >= +0.01 and bootstrap 95% CI low > 0 on the 30 refine boxes.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

V7 = Path(__file__).resolve().parent.parent
REPO = V7.parent
sys.path.insert(0, str(V7))
import sam_refine  # noqa: E402,F401
from sam_refine.postprocess import guarded  # noqa: E402


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = load(V7 / "scripts" / "05_explore_rules.py", "v7_explore")
iou, boot_ci, mean, apply_rule, RULES, DESC = ex.iou, ex.boot_ci, ex.mean, ex.apply_rule, ex.RULES, ex.DESC


def main():
    frozen = json.loads((V7 / "results" / "frozen_rule.json").read_text(encoding="utf-8"))
    xs = frozen["rule"]
    data = json.loads((V7 / "results" / "sam_outputs_cpu_drone2.json").read_text(encoding="utf-8"))
    gt = json.loads((V7 / "data" / "drone2" / "_eval" / "gt_key.json").read_text(encoding="utf-8"))
    recs = []
    for it in data["items"]:
        k = gt[Path(it["image"]).name]
        g = k["gt_bbox"]
        rec = {"image": it["image"], "case": k["case"], "stratum": k["stratum"], "defect": k["defect_type"],
               "r1_action": it.get("r1_action", ""), "r1_conf": it.get("r1_confidence", ""),
               "iou_INPUT": iou(it["results"]["INPUT"]["prompt"], g), "iou_M0": iou(it["results"]["M0"]["prompt"], g),
               "iou_SI": iou(guarded(it["results"]["INPUT"]["prompt"], it["results"]["INPUT"]["sam_box"])[0], g)}
        for rule in RULES:
            rec[f"iou_{rule}"] = iou(apply_rule(rule, it), g)
        rec["agree_X"] = round(guarded(it["results"]["M0"]["prompt"], it["results"]["M0x"]["sam_box"])[2], 4)
        recs.append(rec)
    with (V7 / "results" / "drone2_confirm.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)

    ref = [r for r in recs if r["case"] == "refine"]
    zb = [r for r in recs if r["case"] == "zero_box"]
    n = len(ref)
    L = [f"# 第四轮 4b：桨盘口径规则确认（DUT Anti-UAV test 划分，全新 {n} 个精修框 + {len(zb)} 个零框；CPU）", "",
         f"冻结规则：**{xs}**（{frozen['description']}），在第三轮无人机集上选出。", "",
         f"R1 判 refine {sum(r['r1_action'] == 'refine' for r in ref)} 框、keep {sum(r['r1_action'] == 'keep' for r in ref)} 框。", "",
         "| 方案 | 均值 IoU | IoU≥0.90 | IoU≥0.75 |", "|---|---:|---:|---:|"]
    for tag, col in [("输入缺陷粗框", "iou_INPUT"), ("M0 R1", "iou_M0")] + \
                    [((f"**{r}（冻结）**" if r == xs else r) + f" {DESC[r]}", f"iou_{r}") for r in RULES] + \
                    [("SI 只用 SAM，不用大模型", "iou_SI")]:
        v = [r[col] for r in ref]
        L.append(f"| {tag} | {mean(v):.4f} | {sum(x >= 0.9 for x in v)}/{n} | {sum(x >= 0.75 for x in v)}/{n} |")
    L += ["", "| 对比 | 均值差 | 95% CI | 变好/变差/不变 |", "|---|---:|---|---:|"]
    res = {}
    for a, b in ((xs, "M0"), (xs, "E1"), ("E1", "M0")):
        d = [r[f"iou_{a}"] - r[f"iou_{b}"] for r in ref]
        lo, hi = boot_ci(d)
        res[(a, b)] = (round(mean(d), 4), lo, hi)
        L.append(f"| {a} − {b} | {mean(d):+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
                 f"{sum(x > 0.005 for x in d)}/{sum(x < -0.005 for x in d)}/{sum(abs(x) <= 0.005 for x in d)} |")
    md, lo, _ = res[(xs, "M0")]
    ok = md >= 0.01 and lo > 0
    L.append(f"\n**预注册主判定（{xs}−M0 ≥ +0.01 且 CI 下界 > 0）**：{md:+.4f}，下界 {lo:+.4f} → "
             + (f"**满足：{xs} 在全新无人机数据上得到确认**" if ok else f"**不满足：{xs} 未得到确认**"))
    L.append(f"\n次要·非劣（CI 下界 > −0.02）：下界 {lo:+.4f} → " + ("满足" if lo > -0.02 else "不满足"))

    L += ["", "### 分组", "", f"| 分组 | n | 输入 | M0 | E1 | {xs} |", "|---|---:|---:|---:|---:|---:|"]
    groups = {}
    for r in ref:
        for key in (f"尺寸={r['stratum']}", f"缺陷={r['defect']}", f"R1={r['r1_action']}"):
            groups.setdefault(key, []).append(r)
    for gname in sorted(groups):
        g = groups[gname]
        L.append(f"| {gname} | {len(g)} | {mean([x['iou_INPUT'] for x in g]):.3f} | {mean([x['iou_M0'] for x in g]):.3f} | "
                 f"{mean([x['iou_E1'] for x in g]):.3f} | {mean([x[f'iou_{xs}'] for x in g]):.3f} |")
    if zb:
        L += ["", f"### 零框（{len(zb)} 个，描述）", "", f"| 图片 | 尺寸 | S1 粗框 | R1 | E1 | {xs} |", "|---|---|---:|---:|---:|---:|"]
        for r in zb:
            L.append(f"| {r['image']} | {r['stratum']} | {r['iou_INPUT']:.3f} | {r['iou_M0']:.3f} | {r['iou_E1']:.3f} | {r[f'iou_{xs}']:.3f} |")
        L.append(f"| 均值 | | {mean([r['iou_INPUT'] for r in zb]):.3f} | {mean([r['iou_M0'] for r in zb]):.3f} | "
                 f"{mean([r['iou_E1'] for r in zb]):.3f} | {mean([r[f'iou_{xs}'] for r in zb]):.3f} |")
    seen = {Path(r["image"]).name for r in recs}
    abstained = [n for n, k in gt.items() if k["case"] == "zero_box" and n not in seen]
    if abstained:
        L.append(f"\n另有 {len(abstained)} 个零框在 S1 拒答（未找到目标，不进入 SAM，也不计入上面的均值）：{', '.join(abstained)}")

    for tag, v5db in (("x4（实验分支，未合入）", V7 / "runs" / "drone2_v5x4" / "run.sqlite"),
                      ("e1（v5 现有路径）", V7 / "runs" / "drone2_v5e1" / "run.sqlite")):
        if not v5db.is_file():
            continue
        col = "iou_X4" if tag.startswith("x4") else "iou_E1"
        conn = sqlite3.connect(f"{v5db.resolve().as_uri()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT b.*, i.rel_path FROM boxes b JOIN images i ON i.image_id=b.image_id "
                            "WHERE b.route='vlm' AND b.final_bbox_json != ''").fetchall()
        conn.close()
        by = {r["image"]: r for r in recs}
        diffs, auto, review, reasons = [], [], [], {}
        for row in rows:
            name = Path(row["rel_path"]).name
            final = json.loads(row["final_bbox_json"])
            v = iou(final, gt[name]["gt_bbox"])
            if name in by:
                diffs.append(abs(v - by[name][col]))
            (review if row["needs_review"] else auto).append((name, v))
            for x in json.loads(row["review_reasons_json"] or "[]"):
                reasons[x] = reasons.get(x, 0) + 1
        L += ["", f"### v5 集成运行：策略 {tag}，GPU，抽检关闭（事后描述）", "",
              f"- 与本脚本同一规则的 IoU 逐框对比：{len(diffs)} 框，最大差 {max(diffs):.4f}" if diffs else "- 无可比框"]
        for label, pool in (("自动通过", auto), ("进人工", review)):
            if pool:
                bad = [f"{nm}({v:.2f})" for nm, v in pool if v < 0.75]
                L.append(f"- {label}：{len(pool)}/{len(rows)} 框，均值 IoU {mean([v for _, v in pool]):.4f}，"
                         f"bad(<0.75) {len(bad)} 个" + (f"：{', '.join(bad)}" if bad else ""))
        L.append(f"- 触发原因计数：{dict(sorted(reasons.items(), key=lambda kv: -kv[1]))}")

    L += ["", "### 逐框（精修）", "", f"| 图片 | 尺寸 | 缺陷 | R1 | 输入 | M0 | E1 | {xs} |", "|---|---|---|---|---:|---:|---:|---:|"]
    for r in ref:
        L.append(f"| {r['image']} | {r['stratum']} | {r['defect']} | {r['r1_action']} | {r['iou_INPUT']:.3f} | "
                 f"{r['iou_M0']:.3f} | {r['iou_E1']:.3f} | {r[f'iou_{xs}']:.3f} |")
    (V7 / "results" / "drone2_confirm.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
