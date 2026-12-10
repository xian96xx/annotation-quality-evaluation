"""Fast, no-training look at whether the label gap would matter for a detector trained on these boxes (descriptive).

    D:\\dev\\python\\python.exe -I v9_sam3_geometry/scripts/03_label_quality.py

For the 98 scored refine items it compares the boxes of INPUT, SAM 3 (v9 rule), Claude R1 and Claude E1 with GT:
  1. pass rates at IoU 0.5 ... 0.95 and their mean (the box-quality analogue of COCO AP@[.5:.95]);
  2. per-side signed errors as a fraction of GT width / height (+ = box edge inside GT, i.e. tighter), split into
     systematic bias (mean) and random scatter (std). A detector trained on the labels learns the bias; scatter
     mostly averages out over many boxes. This is a proxy, not a measured training effect.
Claude boxes come from the local v8 replay runs (runs/<set>__claude_e1). Writes results/label_quality.md.
"""

from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

V9 = Path(__file__).resolve().parent.parent
REPO = V9.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "v8_local_vlm" / "scripts"))
from lvlm_common import gt_path, iou, ro  # noqa: E402
from v9_select import final_box  # noqa: E402

V8 = REPO / "v8_local_vlm"
THRESH = [round(0.5 + 0.05 * i, 2) for i in range(10)]
SIDES = ("left", "top", "right", "bottom")


def signed(b, g):
    gw, gh = g[2] - g[0], g[3] - g[1]
    return {"left": (b[0] - g[0]) / gw, "top": (b[1] - g[1]) / gh, "right": (g[2] - b[2]) / gw, "bottom": (g[3] - b[3]) / gh}


def claude_boxes(name):
    conn = ro(V8 / "runs" / f"{name}__claude_e1" / "run.sqlite")
    try:
        rows = conn.execute("SELECT b.r1_bbox_json, b.final_bbox_json, i.rel_path FROM boxes b JOIN images i "
                            "ON i.image_id = b.image_id WHERE b.route = 'vlm'").fetchall()
    finally:
        conn.close()
    return {Path(r["rel_path"]).name: (json.loads(r["r1_bbox_json"]), json.loads(r["final_bbox_json"]))
            for r in rows if r["r1_bbox_json"] and r["final_bbox_json"]}  # zero-box items never found have no box


def summarize(pairs):
    """pairs: list of (box, gt). Returns pass rates, mean pass rate, per-side bias/scatter and log2 area ratio."""
    ious = [iou(b, g) for b, g in pairs]
    rates = {t: sum(x >= t for x in ious) / len(ious) for t in THRESH}
    errs = [signed(b, g) for b, g in pairs]
    sides = {s: (st.mean(e[s] for e in errs), st.pstdev(e[s] for e in errs)) for s in SIDES}
    area = [math.log2(((b[2] - b[0]) * (b[3] - b[1])) / ((g[2] - g[0]) * (g[3] - g[1]))) for b, g in pairs]
    return {"rates": rates, "map": sum(rates.values()) / len(rates), "sides": sides,
            "area_bias": st.mean(area), "area_scatter": st.pstdev(area)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sam3 = {(it["set"], it["image"]): it for it in json.loads((V9 / "results" / "sam3_outputs.json").read_text(encoding="utf-8"))["items"]}
    with (V8 / "results" / "gemma4-12b-it-q4_K_M_think-off_e1_vs_claude.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("mode") == "refine" and r["nontiny"] == "True" and r["view_same_claude"] == "True"]
    gts, cl = {}, {}
    data = {m: [] for m in ("INPUT", "SAM 3", "Claude R1", "Claude E1")}
    dom = {m: {"coco": [], "drone": []} for m in data}
    for r in rows:
        s = r["set"]
        if s not in gts:
            gts[s] = json.loads(gt_path(s).read_text(encoding="utf-8"))
            cl[s] = claude_boxes(s)
        g = gts[s][r["image"]]["gt_bbox"]
        it = sam3[(s, r["image"])]
        c_r1, c_e1 = cl[s][r["image"]]
        for m, b in (("INPUT", it["coarse"]), ("SAM 3", final_box(it["instances"], it["coarse"])), ("Claude R1", c_r1), ("Claude E1", c_e1)):
            data[m].append((b, g))
            dom[m][r["domain"]].append((b, g))

    n = len(rows)
    L = ["# 快速分析：这些框拿去训练检测器，差距要不要紧（不训练，描述性）", "",
         f"范围：v9 打分的 {n} 道非超小 refine 题。只是代理分析，不是实测的训练效果。", "",
         "## 1. 按检测 mAP 的口径看框的质量（IoU 达到阈值的比例）", "",
         "| 方法 | IoU≥0.5 | IoU≥0.75 | IoU≥0.9 | 0.5–0.95 平均（类 AP@[.5:.95]） |", "|---|---:|---:|---:|---:|"]
    S = {m: summarize(p) for m, p in data.items()}
    for m, s in S.items():
        L.append(f"| {m} | {s['rates'][0.5]:.0%} | {s['rates'][0.75]:.0%} | {s['rates'][0.9]:.0%} | {s['map']:.3f} |")
    L += ["", "## 2. 系统偏差 vs 随机抖动（每条边的有符号误差，占真值宽/高的比例；+ 表示比真值更紧）", "",
          "| 方法 | 左 偏差/抖动 | 上 偏差/抖动 | 右 偏差/抖动 | 下 偏差/抖动 | 面积 log2 偏差/抖动 |", "|---|---|---|---|---|---|"]
    for m, s in S.items():
        L.append(f"| {m} | " + " | ".join(f"{s['sides'][k][0]:+.1%} / {s['sides'][k][1]:.1%}" for k in SIDES)
                 + f" | {s['area_bias']:+.2f} / {s['area_scatter']:.2f} |")
    L += ["", "### 分领域（SAM 3 与 Claude E1）", "",
          "| 领域 | 方法 | n | 类 AP@[.5:.95] | 左 | 上 | 右 | 下 | 面积 log2 偏差 |", "|---|---|---:|---:|---|---|---|---|---:|"]
    for d in ("coco", "drone"):
        for m in ("SAM 3", "Claude E1"):
            s = summarize(dom[m][d])
            L.append(f"| {d} | {m} | {len(dom[m][d])} | {s['map']:.3f} | " +
                     " | ".join(f"{s['sides'][k][0]:+.1%}" for k in SIDES) + f" | {s['area_bias']:+.2f} |")
    L += ["", "## 3. 去掉粗大错误（IoU < 0.5）之后的抖动（看误差是不是集中在少数几个框上）", "",
          "| 方法 | 粗大错误数 | 剩下的框数 | 左 抖动 | 上 抖动 | 右 抖动 | 下 抖动 | 剩下框的平均 IoU |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ("SAM 3", "Claude R1", "Claude E1"):
        keep = [(b, g) for b, g in data[m] if iou(b, g) >= 0.5]
        s = summarize(keep)
        L.append(f"| {m} | {n - len(keep)} | {len(keep)} | " + " | ".join(f"{s['sides'][k][1]:.1%}" for k in SIDES)
                 + f" | {sum(iou(b, g) for b, g in keep) / len(keep):.3f} |")
    (V9 / "results" / "label_quality.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
