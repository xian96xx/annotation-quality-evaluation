"""Pre-registered evaluation of the v6 held-out benchmarks (see PLAN.md). GT is read only here.

Methods
  M0  R1 box (v4 ruler protocol)                      M2  M0 + v5-estimated per-edge bias shrink (refine answers only)
  M1  R1 + P2 precision pass                          M3  M1 + GrabCut snap, accepted only if every edge moves <= 8%
  H   rule fixed after set 1: P2 if P2 confidence == high, else M2
  (exploratory: INPUT = injected coarse box, M0g = M0 + GrabCut snap)
Pre-registered decisions
  set heldout : adopt P2 if mean(M1-M0) >= +0.01 and bootstrap CI low > 0
  set heldout2: adopt H if mean(H-M2) >= +0.01 and CI low > 0 ; report whether M2-M0 CI low > 0 replicates
Statistics: paired mean differences, bootstrap 95% CI (2000 resamples, fixed seed). The combined 40-box
section is descriptive only.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import precision_lab  # noqa: E402,F401
from aqe_pipeline.render import load_image  # noqa: E402
from precision_lab.snap import accept_snap, apply_bias, grabcut_snap  # noqa: E402

V6 = Path(__file__).resolve().parent.parent
METHODS = ["M0", "M2", "M1", "H", "M3", "M0g"]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return round(inter / u, 4) if u > 0 else 0.0


def edge_mae(a, g):
    gw, gh = g[2] - g[0], g[3] - g[1]
    return (abs(a[0] - g[0]) / gw + abs(a[2] - g[2]) / gw + abs(a[1] - g[1]) / gh + abs(a[3] - g[3]) / gh) / 4


def boot_ci(diffs, n=2000, seed=7):
    rng = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(k)) / k for _ in range(n))
    return round(means[int(0.025 * n)], 4), round(means[int(0.975 * n) - 1], 4)


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return round(num / den, 3) if den else 0.0


def score_set(name: str, shrink: dict) -> list[dict]:
    gt = json.loads((V6 / "data" / name / "_eval" / "gt_key.json").read_text(encoding="utf-8"))
    p2 = json.loads((V6 / "runs" / f"{name}_p2" / "p2_results.json").read_text(encoding="utf-8"))
    db = (V6 / "runs" / f"{name}_r1" / "run.sqlite").resolve()
    conn = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT b.*, i.path, i.rel_path FROM boxes b JOIN images i ON i.image_id=b.image_id "
                        "WHERE b.mode='refine' AND b.route='vlm' AND b.r1_bbox_json != ''").fetchall()
    conn.close()
    recs = []
    for r in rows:
        k = gt[Path(r["rel_path"]).name]
        g = k["gt_bbox"]
        m0 = json.loads(r["r1_bbox_json"])
        m2 = apply_bias(m0, shrink) if r["r1_action"] == "refine" else list(m0)
        pr = p2[r["box_id"]]
        m1 = pr["p2_bbox"]
        h = m1 if pr["confidence"] == "high" else m2
        img = load_image(Path(r["path"]))
        snap1 = grabcut_snap(img, m1)
        m3, acc3 = accept_snap(m1, snap1)
        m0g, acc0 = accept_snap(m0, grabcut_snap(img, m0))
        rec = {"set": name, "image": r["rel_path"], "case": k["case"], "label": k["label"], "defect": k["defect_type"],
               "size": k["size_bucket"], "r1_action": r["r1_action"], "r1_conf": r["r1_confidence"],
               "p2_conf": pr["confidence"], "p2_guardrail": pr["guardrail"], "enhance": pr["enhance"],
               "iou_INPUT": round(k["iou_before"], 4)}
        for mname, box in (("M0", m0), ("M2", m2), ("M1", m1), ("H", h), ("M3", m3), ("M0g", m0g)):
            rec[f"iou_{mname}"] = iou(box, g)
            rec[f"mae_{mname}"] = round(edge_mae(box, g), 4)
        rec.update(snap_accepted_M3=int(acc3), snap_accepted_M0g=int(acc0),
                   sig_r1_p2=iou(m0, m1), sig_snap=iou(m1, snap1) if snap1 else 0.0)
        recs.append(rec)
    return sorted(recs, key=lambda x: x["image"])


def table(recs, title):
    n = len(recs)
    L = [title, "", "| 方案 | 均值 IoU | IoU≥0.90 | IoU≥0.75 | 边平均绝对误差 |", "|---|---:|---:|---:|---:|"]
    labels = {"INPUT": "INPUT 注入缺陷粗框", "M0": "M0 R1（v4 协议）", "M2": "M2 R1+偏差校准", "M1": "M1 R1+P2",
              "H": "H：P2 high 则 P2，否则 M2", "M3": "M3 P2+GrabCut", "M0g": "M0g R1+GrabCut*"}
    for m in ["INPUT"] + METHODS:
        vals = [x[f"iou_{m}"] for x in recs]
        mae = f"{sum(x[f'mae_{m}'] for x in recs) / n:.4f}" if f"mae_{m}" in recs[0] else "-"
        L.append(f"| {labels[m]} | {sum(vals) / n:.4f} | {sum(v >= 0.9 for v in vals)}/{n} | {sum(v >= 0.75 for v in vals)}/{n} | {mae} |")
    return L


def diffs_table(recs, pairs):
    n = len(recs)
    L = ["| 对比 | 均值差 | 95% CI | 变好/变差/不变 |", "|---|---:|---|---:|"]
    out = {}
    for a, b in pairs:
        d = [x[f"iou_{a}"] - x[f"iou_{b}"] for x in recs]
        lo, hi = boot_ci(d)
        md = round(sum(d) / n, 4)
        out[(a, b)] = (md, lo, hi)
        L.append(f"| {a} − {b} | {md:+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
                 f"{sum(v > 0.005 for v in d)}/{sum(v < -0.005 for v in d)}/{sum(abs(v) <= 0.005 for v in d)} |")
    return L, out


def groups(recs, keyfn_list):
    L = ["| 分组 | n | INPUT | M0 | M2 | M1 | H |", "|---|---:|---:|---:|---:|---:|---:|"]
    gs = {}
    for x in recs:
        for kf in keyfn_list:
            gs.setdefault(kf(x), []).append(x)
    for g in sorted(gs):
        xs = gs[g]
        m = lambda c: sum(x[c] for x in xs) / len(xs)  # noqa: E731
        L.append(f"| {g} | {len(xs)} | {m('iou_INPUT'):.3f} | {m('iou_M0'):.3f} | {m('iou_M2'):.3f} | {m('iou_M1'):.3f} | {m('iou_H'):.3f} |")
    return L


def signals(recs, bad_iou):
    y = [x["iou_M1"] for x in recs]
    conf = [{"high": 2, "medium": 1, "low": 0}[x["p2_conf"]] for x in recs]
    L = [f"- IoU(R1, P2) 两遍一致度 vs IoU(M1)：ρ = {spearman([x['sig_r1_p2'] for x in recs], y)}",
         f"- IoU(P2, GrabCut) vs IoU(M1)：ρ = {spearman([x['sig_snap'] for x in recs], y)}",
         f"- P2 置信度 vs IoU(M1)：ρ = {spearman(conf, y)}；vs IoU(H)：ρ = {spearman(conf, [x['iou_H'] for x in recs])}"]
    for lvl in ("high", "medium", "low"):
        xs = [x for x in recs if x["p2_conf"] == lvl]
        if xs:
            L.append(f"- P2 置信={lvl}：{len(xs)} 框，H 均值 IoU {sum(x['iou_H'] for x in xs) / len(xs):.4f}，"
                     f"最低 {min(x['iou_H'] for x in xs):.4f}，bad(<{bad_iou}) {sum(x['iou_H'] < bad_iou for x in xs)} 个")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--anatomy", default=str(V6 / "results" / "v5_error_anatomy.json"))
    ap.add_argument("--bad-iou", type=float, default=0.75)
    args = ap.parse_args()
    bias = json.loads(Path(args.anatomy).read_text(encoding="utf-8"))["bias_positive_means_too_tight"]
    shrink = {k: -v for k, v in bias.items()}  # anatomy: negative = AI too loose -> shrink inward

    out = V6 / "results"
    out.mkdir(parents=True, exist_ok=True)
    all_recs = []
    report = ["# v6 精度实验评测（自动生成；GT 只在本脚本读取）", ""]
    for name, title, pairs in (
        ("heldout", "## 留出集 1（24 框，探索 + P2 预注册判定）",
         [("M1", "M0"), ("M2", "M0"), ("M1", "M2"), ("H", "M2"), ("M3", "M1"), ("M0g", "M0")]),
        ("heldout2", "## 留出集 2（16 框，确认实验：方法全部冻结）",
         [("H", "M2"), ("M2", "M0"), ("M1", "M0"), ("H", "M0")]),
    ):
        if not (V6 / "runs" / f"{name}_p2" / "p2_results.json").is_file():
            continue
        recs = score_set(name, shrink)
        all_recs += recs
        with (out / f"{name}_eval.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0]))
            w.writeheader()
            w.writerows(recs)
        report += table(recs, title) + ["", "\\* 探索性，未预注册。", ""]
        dl, d = diffs_table(recs, pairs)
        report += dl + [""]
        if name == "heldout":
            md, lo, _ = d[("M1", "M0")]
            report.append(f"**预注册判定 1（P2：M1−M0 ≥ +0.01 且 CI 下界 > 0）**：{md:+.4f}，下界 {lo:+.4f} → "
                          + ("满足" if md >= 0.01 and lo > 0 else "**不满足，P2 单独使用的收益未证实**"))
            md2, lo2, _ = d[("M2", "M0")]
            report.append(f"\n**校准（M2−M0）**：{md2:+.4f}，CI 下界 {lo2:+.4f} → " + ("证实" if lo2 > 0 else "未证实"))
        else:
            md, lo, _ = d[("H", "M2")]
            report.append(f"**预注册判定 2（H：H−M2 ≥ +0.01 且 CI 下界 > 0）**：{md:+.4f}，下界 {lo:+.4f} → "
                          + ("**满足，采纳 H 作为精度模式**" if md >= 0.01 and lo > 0 else "**不满足，H 未得到确认**"))
            md2, lo2, _ = d[("M2", "M0")]
            report.append(f"\n**校准复现（M2−M0 CI 下界 > 0）**：{md2:+.4f}，下界 {lo2:+.4f} → " + ("复现" if lo2 > 0 else "未复现"))
        report += ["", "### 分组", ""] + groups(recs, [lambda x: f"case={x['case']}", lambda x: f"defect={x['defect']}",
                                                     lambda x: f"P2置信={x['p2_conf']}"])
        report += ["", "### 无 GT 信号", ""] + signals(recs, args.bad_iou) + [""]
        report += ["### 逐框", "", "| 图片 | 类型 | 类别 | 缺陷 | INPUT | M0 | M2 | M1 | H | P2置信 |",
                   "|---|---|---|---|---:|---:|---:|---:|---:|---|"]
        for x in recs:
            report.append(f"| {x['image']} | {x['case']} | {x['label']} | {x['defect']} | {x['iou_INPUT']:.3f} | "
                          f"{x['iou_M0']:.3f} | {x['iou_M2']:.3f} | {x['iou_M1']:.3f} | {x['iou_H']:.3f} | {x['p2_conf']} |")
        report.append("")
    if len({x["set"] for x in all_recs}) == 2:
        report += table(all_recs, f"## 两集合并（{len(all_recs)} 框，仅描述，不作判定）") + [""]
        dl, _ = diffs_table(all_recs, [("M2", "M0"), ("M1", "M0"), ("H", "M2"), ("H", "M0")])
        report += dl + ["", "### 合并信号", ""] + signals(all_recs, args.bad_iou) + [""]
        report += ["### 合并分组", ""] + groups(all_recs, [lambda x: f"case={x['case']}", lambda x: f"P2置信={x['p2_conf']}"]) + [""]
    (out / "precision_eval.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
