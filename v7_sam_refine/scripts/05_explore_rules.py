"""Round 4a (PLAN.md): choose a propeller-disc-friendly SAM rule on the EXISTING round-3 drone set, then freeze it.

Inputs : results/sam_outputs_cpu_r4explore.json (sets drone + heldout3, multimask + M0x prompts, CPU)
         GT keys of the round-3 drone set and of COCO held-out set 3 (read here only)
Outputs: results/drone_rules_explore.md, results/frozen_rule.json
All rules act only on boxes the VLM refined in R1 (r1_action == refine); keep boxes stay as R1.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

V7 = Path(__file__).resolve().parent.parent
REPO = V7.parent
sys.path.insert(0, str(V7))
import sam_refine  # noqa: E402,F401
from sam_refine.postprocess import guarded  # noqa: E402

spec = importlib.util.spec_from_file_location("v6_eval", REPO / "v6_precision_lab" / "scripts" / "03_eval_heldout.py")
v6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v6)
iou, boot_ci = v6.iou, v6.boot_ci

RULES = ["E1", "X1", "X4", "X2", "X3"]  # simplicity order (PLAN.md round 4)
DESC = {"E1": "现行：SAM 单掩码框", "X1": "外扩合并：并集(R1, SAM)", "X4": "放大 10% 提示框后的 SAM 单掩码框",
        "X2": "多掩码取面积最大", "X3": "多掩码最大 + 外扩合并"}


def union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def largest_multi(res):
    cands = [m for m in res.get("multi", []) if m["box"]]
    return max(cands, key=lambda m: m["area"])["box"] if cands else None


def apply_rule(rule: str, item: dict):
    """Final box for one item under a rule. item carries results for prompts M0 / M0x and r1_action."""
    r = item["results"]
    m0 = r["M0"]["prompt"]
    if item.get("r1_action") != "refine":
        return m0
    if rule == "E1":
        return guarded(m0, r["M0"]["sam_box"])[0]
    if rule == "X1":
        box, acc, _ = guarded(m0, r["M0"]["sam_box"])
        return union(m0, box) if acc else m0
    if rule == "X2":
        return guarded(m0, largest_multi(r["M0"]))[0]
    if rule == "X3":
        box, acc, _ = guarded(m0, largest_multi(r["M0"]))
        return union(m0, box) if acc else m0
    if rule == "X4":
        return guarded(m0, r["M0x"]["sam_box"])[0]  # guard against the R1 box, not the grown prompt
    raise ValueError(rule)


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    data = json.loads((V7 / "results" / "sam_outputs_cpu_r4explore.json").read_text(encoding="utf-8"))
    gt_drone = json.loads((V7 / "data" / "drone" / "_eval" / "gt_key.json").read_text(encoding="utf-8"))
    gt_coco = json.loads((REPO / "v6_precision_lab" / "data" / "heldout3" / "_eval" / "gt_key.json").read_text(encoding="utf-8"))
    prev = json.loads((V7 / "results" / "sam_outputs_cpu_drone.json").read_text(encoding="utf-8"))
    prev_boxes = {it["box_id"]: it["results"]["M0"]["sam_box"] for it in prev["items"]}

    sets = {"drone": [], "drone_zb": [], "heldout3": []}
    same = 0
    for it in data["items"]:
        if it["set"] == "drone":
            k = gt_drone[Path(it["image"]).name]
            same += int(prev_boxes.get(it["box_id"]) == it["results"]["M0"]["sam_box"])
            sets["drone" if k["case"] == "refine" else "drone_zb"].append((it, k["gt_bbox"]))
        elif it["set"] == "heldout3":
            sets["heldout3"].append((it, gt_coco[Path(it["image"]).name]["gt_bbox"]))

    L = ["# 第四轮 4a：桨盘口径规则探索（已有无人机集，CPU；仅用于选规则，不作确认）", "",
         f"单掩码结果与第三轮完全一致：{same}/{len(sets['drone']) + len(sets['drone_zb'])} 个框（确定性检查）。", ""]
    scores = {}
    for name, rows in (("drone", sets["drone"]), ("drone_zb", sets["drone_zb"]), ("heldout3", sets["heldout3"])):
        title = {"drone": "无人机 30 个精修框（选择依据）", "drone_zb": "无人机 6 个零框（描述）",
                 "heldout3": "COCO 留出集 3 的 30 框（描述：判断规则能否通用）"}[name]
        L += [f"## {title}", "", "| 规则 | 说明 | 均值 IoU | IoU≥0.90 | IoU≥0.75 | 相对 R1 均值差 [95% CI] |", "|---|---|---:|---:|---:|---|"]
        r1 = [iou(it["results"]["M0"]["prompt"], g) for it, g in rows]
        L.append(f"| R1 | 大模型 R1 框 | {mean(r1):.4f} | {sum(x >= 0.9 for x in r1)}/{len(r1)} | {sum(x >= 0.75 for x in r1)}/{len(r1)} | – |")
        for rule in RULES:
            v = [iou(apply_rule(rule, it), g) for it, g in rows]
            d = [a - b for a, b in zip(v, r1)]
            lo, hi = boot_ci(d)
            L.append(f"| {rule} | {DESC[rule]} | {mean(v):.4f} | {sum(x >= 0.9 for x in v)}/{len(v)} | "
                     f"{sum(x >= 0.75 for x in v)}/{len(v)} | {mean(d):+.4f} [{lo:+.4f}, {hi:+.4f}] |")
            if name == "drone":
                scores[rule] = round(mean(v), 4)
        L.append("")

    ranked = sorted(RULES, key=lambda r: -scores[r])
    best = ranked[0]
    # tie rule: among rules within 0.005 of the best score, take the simplest (RULES order)
    near = [r for r in RULES if scores[best] - scores[r] < 0.005]
    chosen = near[0]
    L += ["## 选择", "", f"按无人机 30 框均值 IoU 排序：{', '.join(f'{r}={scores[r]:.4f}' for r in ranked)}",
          f"与最高分相差 < 0.005 的规则：{near}；按简单程度选出 **{chosen}**（{DESC[chosen]}）。", ""]
    frozen = {"rule": chosen, "description": DESC[chosen], "guard_min_iou": 0.70, "expand_prompt": 0.10 if chosen == "X4" else None,
              "multimask": chosen in ("X2", "X3"), "applies_to": "boxes with r1_action == refine; keep boxes unchanged",
              "selected_on": "round-3 drone set (DUT validation rows 400-2599), 30 refine boxes",
              "explore_scores": scores}
    (V7 / "results" / "frozen_rule.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    (V7 / "results" / "drone_rules_explore.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
