"""Score v9 (SAM 3 text prompt + rule selection, no LLM) on the v8 exam, as pre-registered in ../PREREG.md.
GT is read only here.

    D:\\dev\\python\\python.exe -I v9_sam3_geometry/scripts/02_eval.py

Reads results/sam3_outputs.json (01_run_sam3.py), the committed v8 per-item table for Claude and the coarse
boxes' scores (v8_local_vlm/results/gemma4-12b-it-q4_K_M_think-off_e1_vs_claude.csv: only its Claude / INPUT
columns are used), each set's gt_key.json and the SAM 2.1 outputs v7 computed for the coarse-box prompt.
Writes results/v9_eval.md and results/v9_eval.csv.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

V9 = Path(__file__).resolve().parent.parent
REPO = V9.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "v8_local_vlm" / "scripts"))
from lvlm_common import DAMAGE_IOU, GOOD_IOU, NI_MARGIN, boot_ci, gt_path, iou, mean, non_inferior  # noqa: E402
from v9_select import TAU, ambiguous, final_box, kept, select  # noqa: E402

V8_CSV = REPO / "v8_local_vlm" / "results" / "gemma4-12b-it-q4_K_M_think-off_e1_vs_claude.csv"
SAM2_FILES = {"heldout": "sam_outputs_cpu.json", "heldout2": "sam_outputs_cpu.json", "heldout3": "sam_outputs_cpu_heldout3.json",
              "drone": "sam_outputs_cpu_drone.json", "drone2": "sam_outputs_cpu_drone2.json"}


def load_sam2():
    out = {}
    for s, f in SAM2_FILES.items():
        for it in json.loads((REPO / "v7_sam_refine" / "results" / f).read_text(encoding="utf-8"))["items"]:
            if it["set"] == s:
                out[(s, Path(it["image"]).name)] = it["results"]["INPUT"].get("sam_box")
    return out


def diff_row(rs, label, a, b):
    d = [r[a] - r[b] for r in rs]
    lo, hi = boot_ci(d)
    up, dn = sum(x > 0.005 for x in d), sum(x < -0.005 for x in d)
    return f"| {label} | {mean(d):+.4f} | [{lo:+.4f}, {hi:+.4f}] | {up}/{dn}/{len(d) - up - dn} |", mean(d), lo


def build(sam3, v8rows, gts, sam2, tau=TAU):
    recs = []
    for r in v8rows:
        key = (r["set"], r["image"])
        if key not in sam3:
            continue
        it, g = sam3[key], gts[r["set"]][r["image"]]["gt_bbox"]
        inst = it["instances"]
        box = final_box(inst, it["coarse"], tau)
        oracle = max((iou(i["box"], g) for i in kept(inst, tau)), default=0.0)
        rec = {"set": r["set"], "image": r["image"], "domain": r["domain"], "mode": r["mode"], "defect": r["defect"],
               "label": it["label"], "n_kept": len(kept(inst, tau)), "selected": select(inst, it["coarse"], tau) is not None,
               "ambiguous": ambiguous(inst, it["coarse"], tau), "v9": iou(box, g) if box else 0.0,
               "oracle": max(oracle, iou(it["coarse"], g)) if it["coarse"] is not None else oracle,
               "c_r1": float(r["c_iou_r1"]), "c_e1": float(r["c_iou_e1"]), "seconds": it["seconds"]}
        if r["mode"] == "refine":
            rec["input"] = float(r["iou_input"])
            sb = sam2.get(key)
            rec["sam2"] = iou(sb, g) if sb else rec["input"]
        recs.append(rec)
    return recs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    data = json.loads((V9 / "results" / "sam3_outputs.json").read_text(encoding="utf-8"))
    sam3 = {(it["set"], it["image"]): it for it in data["items"]}
    with V8_CSV.open(encoding="utf-8-sig") as f:
        v8rows = [r for r in csv.DictReader(f) if r.get("mode") and r["nontiny"] == "True" and r["view_same_claude"] == "True"]
    gts = {s: json.loads(gt_path(s).read_text(encoding="utf-8")) for s in SAM2_FILES}
    recs = build(sam3, v8rows, gts, load_sam2())
    prim = [r for r in recs if r["mode"] == "refine"]
    zb = [r for r in recs if r["mode"] == "zero_box"]
    n = len(prim)

    with (V9 / "results" / "v9_eval.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in recs for k in r}))
        w.writeheader()
        w.writerows(recs)

    m = data["meta"]
    L = ["# v9：SAM 3 文字提示 + 规则选择（不用大模型）vs Claude，同一张卷", "",
         "预注册：`v9_sam3_geometry/PREREG.md`。IoU 是与公开数据集真值框的一致度（代理指标）。", "",
         f"SAM 3：`{m['model']}`，{m['device']} {m['gpu']}，{m['dtype']}；transformers {m['transformers']}，torch {m['torch']}。"
         f"保留分数 ≥ {TAU} 的实例；refine 题选与粗框 IoU 最大的实例，没有重叠就保留粗框；zero-box 题选分数最高的实例。", "",
         f"## 1. 主判定（非超小 refine 题，n = {n}）", "", "| 方法 | 均值 IoU | IoU≥0.90 | IoU≥0.75 |", "|---|---:|---:|---:|"]
    for label, k in (("INPUT（合成缺陷粗框）", "input"), ("SAM 2.1 直接修粗框（不用大模型，参照）", "sam2"),
                     ("**SAM 3 文字提示 + 规则选择（不用大模型）**", "v9"), ("Claude R1", "c_r1"), ("Claude E1（R1 + SAM 2.1）", "c_e1"),
                     ("（上限）从候选里挑最接近真值的，用到了真值", "oracle")):
        v = [r[k] for r in prim]
        L.append(f"| {label} | {mean(v):.4f} | {sum(x >= 0.9 for x in v)}/{n} | {sum(x >= GOOD_IOU for x in v)}/{n} |")
    L += ["", "| 配对差 | 均值 | 95% CI（按题 bootstrap） | 变好/变差/不变 |", "|---|---:|---|---:|"]
    r1, d1, lo1 = diff_row(prim, "**SAM 3 − Claude E1（主判定）**", "v9", "c_e1")
    r2, d2, lo2 = diff_row(prim, "SAM 3 − INPUT", "v9", "input")
    L += [r1, diff_row(prim, "SAM 3 − Claude R1", "v9", "c_r1")[0], r2,
          diff_row(prim, "SAM 3 − SAM 2.1 直接修粗框", "v9", "sam2")[0]]
    ni, useful = non_inferior(lo1), lo2 > 0
    L += ["", f"- 预注册判定一（几何能否不靠 Claude）：SAM 3 − Claude E1 的 CI 下界 {lo1:+.4f}，"
              f"{'高于' if ni else '没有高于'} −{NI_MARGIN} → **{'可以替代' if ni else '不能替代'}**。",
          f"- 预注册判定二（有没有用）：SAM 3 − INPUT 的 CI 下界 {lo2:+.4f} → **{'有用' if useful else '没有可靠增益'}**。", ""]

    L += ["## 2. 分组（均值 IoU，描述性）", "", "| 分组 | n | INPUT | SAM 2.1 修粗框 | SAM 3 | Claude R1 | Claude E1 | 上限 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    groups = defaultdict(list)
    for r in prim:
        groups[f"缺陷={r['defect']}"].append(r)
        groups[f"领域={r['domain']}"].append(r)
        groups["有歧义（≥2 个候选与粗框 IoU≥0.3）" if r["ambiguous"] else "无歧义"].append(r)
    for g in sorted(groups):
        rs = groups[g]
        L.append(f"| {g} | {len(rs)} | " + " | ".join(f"{mean(x[k] for x in rs):.3f}"
                                                      for k in ("input", "sam2", "v9", "c_r1", "c_e1", "oracle")) + " |")
    clean = [r for r in prim if r["defect"] == "clean_gt"]
    L += ["", f"- 好框被改坏（IoU < {DAMAGE_IOU}）：SAM 3 {sum(r['v9'] < DAMAGE_IOU for r in clean)}/{len(clean)}，"
              f"Claude E1 {sum(r['c_e1'] < DAMAGE_IOU for r in clean)}/{len(clean)}。",
          f"- 没有任何候选与粗框重叠、保留粗框：{sum(not r['selected'] for r in prim)}/{n}。",
          f"- 有歧义的题：{sum(r['ambiguous'] for r in prim)}/{n}；规则选的和上限差 ≥ 0.2 的题："
          f"{sum(r['oracle'] - r['v9'] >= 0.2 for r in prim)}/{n}（这部分是「换一个更会挑的选择器」最多能挽回的）。", ""]

    L += [f"## 3. 零框自动标框（非超小 zero-box 题，n = {len(zb)}，描述性）", "",
          "| 方法 | 找到 | 均值 IoU |", "|---|---:|---:|",
          f"| SAM 3（分数最高的实例） | {sum(r['selected'] for r in zb)}/{len(zb)} | {mean(r['v9'] for r in zb):.3f} |",
          f"| Claude（S1 → R1 → SAM） | — | {mean(r['c_e1'] for r in zb):.3f} |",
          f"| （上限）候选里最接近真值的 | — | {mean(r['oracle'] for r in zb):.3f} |", ""]

    sens = []
    for t in (0.3, 0.5, 0.7):
        rr = build(sam3, [r for r in v8rows if r["mode"] == "refine"], gts, load_sam2(), tau=t)
        sens.append(f"τ={t}: {mean(r['v9'] for r in rr):.4f}")
    secs = [r["seconds"] for r in recs]
    L += ["## 4. 速度与敏感性（描述性）", "",
          f"- 每张图 {mean(secs):.2f} s（不含加载 {m['load_s']} s），显存峰值 {m['peak_mem_gb']} GB，共 {len(data['items'])} 张。",
          "- 分数阈值敏感性（refine 题均值 IoU）：" + "；".join(sens) + "。只作描述，判定用预注册的 τ=0.5。"]
    (V9 / "results" / "v9_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nprimary: n={n} diff={d1:+.4f} ci_low={lo1:+.4f} non_inferior={ni}; vs input {d2:+.4f} ci_low={lo2:+.4f}")


if __name__ == "__main__":
    main()
