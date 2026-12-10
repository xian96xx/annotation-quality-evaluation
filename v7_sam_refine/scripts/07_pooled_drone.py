"""Descriptive pooling of the two drone sets (round 3 + round 4, 60 refine boxes). NOT a pre-registered decision.

Uses only rules that existed before either drone set was scored (R1 = M0, E1) plus X4 for reference, so the
pooled numbers answer "how large is the drone effect overall", while the per-set decisions stay as reported.
Output: results/drone_pooled.md
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

V7 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V7))
spec = importlib.util.spec_from_file_location("v7_explore", V7 / "scripts" / "05_explore_rules.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)


def rows(sam_file: str, name: str):
    data = json.loads((V7 / "results" / sam_file).read_text(encoding="utf-8"))
    gt = json.loads((V7 / "data" / name / "_eval" / "gt_key.json").read_text(encoding="utf-8"))
    out = []
    for it in data["items"]:
        if it["set"] != name:  # the round-4 exploration file also holds COCO held-out set 3
            continue
        k = gt[Path(it["image"]).name]
        if k["case"] != "refine":
            continue
        g = k["gt_bbox"]
        out.append({"set": name, "stratum": k["stratum"], "M0": ex.iou(it["results"]["M0"]["prompt"], g),
                    "E1": ex.iou(ex.apply_rule("E1", it), g), "X4": ex.iou(ex.apply_rule("X4", it), g)})
    return out


def main():
    recs = rows("sam_outputs_cpu_r4explore.json", "drone") + rows("sam_outputs_cpu_drone2.json", "drone2")
    n = len(recs)
    L = [f"# 两个无人机集合并描述（{n} 个精修框；不是预注册判定）", "",
         "| 方案 | 均值 IoU | IoU≥0.90 | IoU≥0.75 |", "|---|---:|---:|---:|"]
    for m in ("M0", "E1", "X4"):
        v = [r[m] for r in recs]
        L.append(f"| {m} | {ex.mean(v):.4f} | {sum(x >= 0.9 for x in v)}/{n} | {sum(x >= 0.75 for x in v)}/{n} |")
    L += ["", "| 对比 | 均值差 | 95% CI |", "|---|---:|---|"]
    for a, b in (("E1", "M0"), ("X4", "M0"), ("X4", "E1")):
        d = [r[a] - r[b] for r in recs]
        lo, hi = ex.boot_ci(d)
        L.append(f"| {a} − {b} | {ex.mean(d):+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    L += ["", "| 尺寸层 | n | M0 | E1 | X4 |", "|---|---:|---:|---:|---:|"]
    for s in ("tiny", "small", "medium", "large"):
        g = [r for r in recs if r["stratum"] == s]
        if g:
            L.append(f"| {s} | {len(g)} | {ex.mean([r['M0'] for r in g]):.3f} | {ex.mean([r['E1'] for r in g]):.3f} | "
                     f"{ex.mean([r['X4'] for r in g]):.3f} |")
    L.append("\nX4 是在第三轮数据上选出来的，所以合并后的 X4 数字包含选择偏差，只能作参考。")
    (V7 / "results" / "drone_pooled.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
