"""Pre-registered evaluation of SAM 2.1 boundary snapping (see PLAN.md). GT is read only here.

Inputs : results/sam_outputs_cpu.json (primary), results/sam_outputs_cuda.json (timing / consistency, optional),
         v6 held-out GT keys, v5 demo GT key.
Outputs: results/sam_eval.md, results/sam_eval.csv
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

V7 = Path(__file__).resolve().parent.parent
REPO = V7.parent
sys.path.insert(0, str(V7))
import sam_refine  # noqa: E402,F401
from sam_refine.postprocess import AUTO_ACCEPT_AGREEMENT, guarded  # noqa: E402

spec = importlib.util.spec_from_file_location("v6_eval", REPO / "v6_precision_lab" / "scripts" / "03_eval_heldout.py")
v6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v6)
iou, boot_ci, spearman = v6.iou, v6.boot_ci, v6.spearman


def load_gt():
    gt = {}
    for name in ("heldout", "heldout2"):
        for img, k in json.loads((REPO / "v6_precision_lab" / "data" / name / "_eval" / "gt_key.json").read_text(encoding="utf-8")).items():
            gt[(name, img)] = k
    for img, k in json.loads((REPO / "v5_prod_pipeline" / "demo_data" / "coco" / "_eval" / "gt_key.json").read_text(encoding="utf-8")).items():
        gt[("v5_demo", img)] = k
    return gt


def main():
    data = json.loads((V7 / "results" / "sam_outputs_cpu.json").read_text(encoding="utf-8"))
    gt = load_gt()
    recs = []
    for it in data["items"]:
        k = gt[(it["set"], Path(it["image"]).name)]
        g = k["gt_bbox"]
        res = it["results"]
        rec = {"set": it["set"], "image": it["image"], "label": it["label"], "case": k["case"], "defect": k["defect_type"],
               "size": k["size_bucket"]}
        for name, r in res.items():
            if name == "_timing":
                continue
            final, acc, agree = guarded(r["prompt"], r["sam_box"])
            rec[f"iou_{name}"] = iou(r["prompt"], g)
            rec[f"iou_S{name}"] = iou(final, g)
            rec[f"iou_S{name}u"] = iou(r["sam_box"], g) if r["sam_box"] else 0.0
            rec[f"acc_S{name}"] = int(acc)
            rec[f"agree_{name}"] = round(agree, 4)
            rec[f"score_{name}"] = r["score"]
        recs.append(rec)

    out = V7 / "results"
    with (out / "sam_eval.csv").open("w", encoding="utf-8-sig", newline="") as f:
        cols = sorted({c for r in recs for c in r}, key=lambda c: (c not in ("set", "image", "label", "case", "defect", "size"), c))
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(recs)

    main_set = [r for r in recs if r["set"] in ("heldout", "heldout2")]
    demo = [r for r in recs if r["set"] == "v5_demo"]
    n = len(main_set)
    L = ["# v7 SAM 2.1 边界吸附评测（CPU 运行结果为准；GT 只在本脚本读取）", "",
         f"## 主集：v6 两个留出集 {n} 框", "", "| 方案 | 说明 | 均值 IoU | IoU≥0.90 | IoU≥0.95 | IoU≥0.75 | 守卫采纳 SAM |",
         "|---|---|---:|---:|---:|---:|---:|"]
    rows = [("INPUT", "iou_INPUT", "输入缺陷粗框", None), ("M0", "iou_M0", "R1（1 次 VLM）", None),
            ("H", "iou_H", "v6 最佳规则（2 次 VLM）", None), ("M1", "iou_M1", "P2", None),
            ("S0", "iou_SM0", "**SAM(M0) 守卫（主方法）**", "acc_SM0"), ("S1", "iou_SM1", "SAM(P2) 守卫", "acc_SM1"),
            ("SH", "iou_SH", "SAM(H) 守卫", "acc_SH"), ("SI", "iou_SINPUT", "SAM(输入粗框) 守卫，不用 VLM", "acc_SINPUT"),
            ("S0u", "iou_SM0u", "SAM(M0) 无守卫", None), ("SIu", "iou_SINPUTu", "SAM(输入粗框) 无守卫", None)]
    for tag, col, desc, acc in rows:
        v = [r[col] for r in main_set]
        a = f"{sum(r[acc] for r in main_set)}/{n}" if acc else "-"
        L.append(f"| {tag} | {desc} | {sum(v) / n:.4f} | {sum(x >= 0.9 for x in v)}/{n} | {sum(x >= 0.95 for x in v)}/{n} | "
                 f"{sum(x >= 0.75 for x in v)}/{n} | {a} |")
    L += ["", "| 对比 | 均值差 | 95% CI | 变好/变差/不变 |", "|---|---:|---|---:|"]
    verdict = {}
    for a, b in (("iou_SM0", "iou_M0"), ("iou_SM0", "iou_H"), ("iou_SH", "iou_H"), ("iou_SINPUT", "iou_SM0"),
                 ("iou_SM0u", "iou_SM0"), ("iou_SINPUT", "iou_M0")):
        d = [r[a] - r[b] for r in main_set]
        lo, hi = boot_ci(d)
        md = round(sum(d) / n, 4)
        verdict[(a, b)] = (md, lo, hi)
        L.append(f"| {a[4:]} − {b[4:]} | {md:+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
                 f"{sum(x > 0.005 for x in d)}/{sum(x < -0.005 for x in d)}/{sum(abs(x) <= 0.005 for x in d)} |")
    md, lo, _ = verdict[("iou_SM0", "iou_M0")]
    L.append(f"\n**预注册主判定（S0−M0 ≥ +0.01 且 CI 下界 > 0）**：{md:+.4f}，下界 {lo:+.4f} → "
             + ("**满足：采纳 S0，作为 v5 可选阶段接入**" if md >= 0.01 and lo > 0 else "**不满足：不采纳**"))

    y = [r["iou_SM0"] for r in main_set]
    L += ["", "### 无 GT 信号（主集）", "",
          f"- 一致度 A = IoU(SAM 原始框, M0) vs IoU(S0, GT)：Spearman ρ = {spearman([r['agree_M0'] for r in main_set], y)}",
          f"- SAM 自报分数 vs IoU(S0, GT)：ρ = {spearman([r['score_M0'] for r in main_set], y)}"]
    acc_pool = [r for r in main_set if r["agree_M0"] >= AUTO_ACCEPT_AGREEMENT]
    rej_pool = [r for r in main_set if r["agree_M0"] < AUTO_ACCEPT_AGREEMENT]
    for label, pool in ((f"A ≥ {AUTO_ACCEPT_AGREEMENT} 自动通过", acc_pool), (f"A < {AUTO_ACCEPT_AGREEMENT} 进人工", rej_pool)):
        if pool:
            v = [r["iou_SM0"] for r in pool]
            L.append(f"- {label}：{len(pool)}/{n} 框，S0 均值 IoU {sum(v) / len(v):.4f}，最低 {min(v):.4f}，"
                     f"IoU<0.75 共 {sum(x < 0.75 for x in v)} 个，IoU≥0.90 共 {sum(x >= 0.9 for x in v)} 个")

    L += ["", "### 主集分组（S0 vs M0）", "", "| 分组 | n | 输入 | M0 | H | S0 | SI |", "|---|---:|---:|---:|---:|---:|---:|"]
    groups = {}
    for r in main_set:
        for key in (f"case={r['case']}", f"defect={r['defect']}", f"size={r['size']}"):
            groups.setdefault(key, []).append(r)
    for gname in sorted(groups):
        xs = groups[gname]
        m = lambda c: sum(x[c] for x in xs) / len(xs)  # noqa: E731
        L.append(f"| {gname} | {len(xs)} | {m('iou_INPUT'):.3f} | {m('iou_M0'):.3f} | {m('iou_H'):.3f} | {m('iou_SM0'):.3f} | {m('iou_SINPUT'):.3f} |")

    if demo:
        nd = len(demo)
        L += ["", f"## 次集：v5 演示 {nd} 个 VLM 框（最终框 = R2 结果，含零框）", "",
              "| 方案 | 均值 IoU | IoU≥0.90 | IoU≥0.75 |", "|---|---:|---:|---:|"]
        for tag, col in (("输入框 / S1 粗框", "iou_INPUT"), ("VLM 最终框", "iou_FINAL"), ("SAM(最终框) 守卫", "iou_SFINAL"),
                         ("SAM(输入框) 守卫，不用 VLM", "iou_SINPUT")):
            v = [r[col] for r in demo]
            L.append(f"| {tag} | {sum(v) / nd:.4f} | {sum(x >= 0.9 for x in v)}/{nd} | {sum(x >= 0.75 for x in v)}/{nd} |")
        d = [r["iou_SFINAL"] - r["iou_FINAL"] for r in demo]
        lo, hi = boot_ci(d)
        L.append(f"\nSAM(最终框) − 最终框：{sum(d) / nd:+.4f} [{lo:+.4f}, {hi:+.4f}]（仅描述）")

    meta = data["meta"]
    L += ["", "## 运行环境与耗时", "",
          f"- CPU：torch {meta['torch']}，sam2 {meta['sam2']}；模型加载 {meta['model_load_s']} s；{meta['images']} 张图 / "
          f"{meta['prompts']} 个提示框，总耗时 {meta['wall_s']} s；每图编码中位数 {meta['embed_ms_median']} ms，每框解码中位数 {meta['predict_ms_median']} ms"]
    L += gpu_consistency(data["items"], V7 / "results" / "sam_outputs_cuda.json")
    L += ["", "## 逐框（主集）", "", "| 集 | 图片 | 类别 | 缺陷 | 输入 | M0 | H | S0 | SI | 一致度 A | SAM 分数 |",
          "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in main_set:
        L.append(f"| {r['set']} | {r['image']} | {r['label']} | {r['defect']} | {r['iou_INPUT']:.3f} | {r['iou_M0']:.3f} | "
                 f"{r['iou_H']:.3f} | {r['iou_SM0']:.3f} | {r['iou_SINPUT']:.3f} | {r['agree_M0']:.3f} | {r['score_M0']:.3f} |")
    L += confirm_set3()
    (out / "sam_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


def gpu_consistency(cpu_items, gpu_path: Path):
    if not gpu_path.is_file():
        return []
    gd = json.loads(gpu_path.read_text(encoding="utf-8"))
    cpu_map = {(it["set"], it["box_id"]): it["results"] for it in cpu_items}
    diffs, ious = [], []
    for it in gd["items"]:
        c = cpu_map.get((it["set"], it["box_id"]))
        for name, r in it["results"].items():
            if name == "_timing" or not c or not r["sam_box"] or not c[name]["sam_box"]:
                continue
            diffs.append(max(abs(a - b) for a, b in zip(r["sam_box"], c[name]["sam_box"])))
            ious.append(iou(r["sam_box"], c[name]["sam_box"]))
    gm = gd["meta"]
    return [f"- GPU（{gm['gpu']}，torch {gm['torch']}）：{gm['images']} 张图 / {gm['prompts']} 个提示框总耗时 {gm['wall_s']} s，"
            f"每图编码中位数 {gm['embed_ms_median']} ms；与 CPU 输出比较：{len(diffs)} 个框，"
            f"{sum(x == 0 for x in diffs)} 个完全相同，坐标最大差 {max(diffs):.1f} px，最低 IoU {min(ious):.4f}"]


def confirm_set3():
    """Pre-registered confirmation of rule E1 on held-out set 3 (PLAN.md, round 2)."""
    p = V7 / "results" / "sam_outputs_cpu_heldout3.json"
    if not p.is_file():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    gt = json.loads((REPO / "v6_precision_lab" / "data" / "heldout3" / "_eval" / "gt_key.json").read_text(encoding="utf-8"))
    recs = []
    for it in data["items"]:
        k = gt[Path(it["image"]).name]
        g = k["gt_bbox"]
        r = it["results"]["M0"]
        s0, acc, agree = guarded(r["prompt"], r["sam_box"])
        e1 = s0 if it["r1_action"] == "refine" else r["prompt"]
        si, _, _ = guarded(it["results"]["INPUT"]["prompt"], it["results"]["INPUT"]["sam_box"])
        recs.append({"image": it["image"], "label": it["label"], "case": k["case"], "defect": k["defect_type"],
                     "r1_action": it["r1_action"], "iou_INPUT": round(k["iou_before"], 4), "iou_M0": iou(r["prompt"], g),
                     "iou_S0": iou(s0, g), "iou_E1": iou(e1, g), "iou_SI": iou(si, g), "agree": round(agree, 4),
                     "sam_accepted": int(acc), "score": r["score"]})
    with (V7 / "results" / "sam_confirm_heldout3.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    n = len(recs)
    L = ["", f"## 第二轮：E1 确认实验（留出集 3，{n} 框，全新数据，CPU 结果为准）", "",
         f"R1 判 refine {sum(r['r1_action'] == 'refine' for r in recs)} 框、keep {sum(r['r1_action'] == 'keep' for r in recs)} 框。", "",
         "| 方案 | 均值 IoU | IoU≥0.90 | IoU≥0.75 |", "|---|---:|---:|---:|"]
    for tag, col in (("输入缺陷粗框", "iou_INPUT"), ("M0 R1", "iou_M0"), ("S0 SAM(M0) 守卫（全部）", "iou_S0"),
                     ("**E1：R1 refine 用 SAM，keep 保持**", "iou_E1"), ("SI SAM(输入框)，不用 VLM", "iou_SI")):
        v = [r[col] for r in recs]
        L.append(f"| {tag} | {sum(v) / n:.4f} | {sum(x >= 0.9 for x in v)}/{n} | {sum(x >= 0.75 for x in v)}/{n} |")
    L += ["", "| 对比 | 均值差 | 95% CI | 变好/变差/不变 |", "|---|---:|---|---:|"]
    res = {}
    for a, b in (("iou_E1", "iou_M0"), ("iou_S0", "iou_M0"), ("iou_E1", "iou_S0")):
        d = [r[a] - r[b] for r in recs]
        lo, hi = boot_ci(d)
        md = round(sum(d) / n, 4)
        res[(a, b)] = (md, lo)
        L.append(f"| {a[4:]} − {b[4:]} | {md:+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
                 f"{sum(x > 0.005 for x in d)}/{sum(x < -0.005 for x in d)}/{sum(abs(x) <= 0.005 for x in d)} |")
    md, lo = res[("iou_E1", "iou_M0")]
    L.append(f"\n**预注册确认判定（E1−M0 ≥ +0.01 且 CI 下界 > 0）**：{md:+.4f}，下界 {lo:+.4f} → "
             + ("**满足：采纳 E1，作为 v5 可选阶段接入（仅 R1 判 refine 的框做 SAM 贴边，默认关闭）**"
                if md >= 0.01 and lo > 0 else "**不满足：不采纳 E1**"))
    acc_pool = [r for r in recs if r["agree"] >= AUTO_ACCEPT_AGREEMENT]
    rej_pool = [r for r in recs if r["agree"] < AUTO_ACCEPT_AGREEMENT]
    L += ["", "一致度检查（次要，最终框按 E1）："]
    for label, pool in ((f"A ≥ {AUTO_ACCEPT_AGREEMENT} 自动通过", acc_pool), (f"A < {AUTO_ACCEPT_AGREEMENT} 进人工", rej_pool)):
        if pool:
            v = [r["iou_E1"] for r in pool]
            L.append(f"- {label}：{len(pool)}/{n} 框，均值 IoU {sum(v) / len(v):.4f}，最低 {min(v):.4f}，"
                     f"IoU<0.75 共 {sum(x < 0.75 for x in v)} 个，IoU≥0.90 共 {sum(x >= 0.9 for x in v)} 个")
    L += gpu_consistency(data["items"], V7 / "results" / "sam_outputs_cuda_heldout3.json")
    L += ["", "| 图片 | 类别 | 类型 | 缺陷 | R1 | 输入 | M0 | E1 | 一致度 A |", "|---|---|---|---|---|---:|---:|---:|---:|"]
    for r in recs:
        L.append(f"| {r['image']} | {r['label']} | {r['case']} | {r['defect']} | {r['r1_action']} | {r['iou_INPUT']:.3f} | "
                 f"{r['iou_M0']:.3f} | {r['iou_E1']:.3f} | {r['agree']:.3f} |")
    return L


if __name__ == "__main__":
    main()
