"""Round-2 development: does a SAM 2.1 second opinion catch the bad boxes the round-1 rule lets through?

    python -I v10_triage/scripts/04_dev_crosscheck.py

Development data (both already seen): the old exam (98 non-tiny refine items) and fresh1 (181 items).
Round-2 rule = round-1 rule, plus: a REPLACE item goes to REVIEW when c = IoU(SAM 2.1 box, SAM 3 box) < t.
KEEP items are left alone (round 1 kept only correct boxes on both sets). Signals: SAM 2.1 prompted with the
SAM 3 box ("box"), the box grown 25 % per side ("box125"), or its centre point (highest-score mask, "point").
Writes results/dev_crosscheck.md.
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

V10 = Path(__file__).resolve().parent.parent
REPO = V10.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "v9_sam3_geometry" / "scripts"))
sys.path.insert(0, str(REPO / "v8_local_vlm" / "scripts"))
from lvlm_common import gt_path, iou  # noqa: E402
from triage_rule import FROZEN, decide  # noqa: E402

SIGNALS = ("box", "box125", "point")
THRESH = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9)


def cross_signal(rec, name):
    r = rec["results"].get(name)
    if not r or rec["sam3_box"] is None:
        return None
    b = max(r, key=lambda m: m["score"])["box"] if name == "point" else r["sam_box"]
    return iou(b, rec["sam3_box"]) if b else 0.0


def load(sam3_file, cross_file, gt_of, keep_item):
    sam3 = {(i["set"], i["image"]): i for i in json.loads(sam3_file.read_text(encoding="utf-8"))["items"]}
    cross = {(i["set"], i["image"]): i for i in json.loads(cross_file.read_text(encoding="utf-8"))["items"]}
    out = []
    for key, it in sam3.items():
        if it.get("coarse") is None or not keep_item(key):
            continue
        g = gt_of(key)
        d, box = decide(it["instances"], it["coarse"], **{k: FROZEN[k] for k in ("t_keep", "t_low", "ambiguous_to_review", "tau")})
        out.append({"key": key, "decision": d, "iou": iou(box, g),
                    **{f"c_{s}": cross_signal(cross[key], s) for s in SIGNALS}})
    return out


def apply_r2(recs, sig, t):
    res = []
    for r in recs:
        d = r["decision"]
        if d == "REPLACE" and (r[f"c_{sig}"] is None or r[f"c_{sig}"] < t):
            d = "REVIEW"
        res.append((d, r["iou"]))
    n = len(res)
    auto = [x for d, x in res if d != "REVIEW"]
    return (n - len(auto)) / n, sum(x < 0.75 for x in auto), len(auto), sum(x < 0.5 for x in auto)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with (REPO / "v8_local_vlm" / "results" / "gemma4-12b-it-q4_K_M_think-off_e1_vs_claude.csv").open(encoding="utf-8-sig") as f:
        scored = {(r["set"], r["image"]) for r in csv.DictReader(f)
                  if r.get("mode") == "refine" and r["nontiny"] == "True" and r["view_same_claude"] == "True"}
    gts = {}

    def exam_gt(key):
        if key[0] not in gts:
            gts[key[0]] = json.loads(gt_path(key[0]).read_text(encoding="utf-8"))
        return gts[key[0]][key[1]]["gt_bbox"]

    fresh_gt = json.loads((V10 / "data" / "fresh1" / "_eval" / "gt_key.json").read_text(encoding="utf-8"))
    sets = {"旧卷": load(REPO / "v9_sam3_geometry" / "results" / "sam3_outputs.json", V10 / "results" / "sam2_cross_exam.json",
                       exam_gt, lambda k: k in scored),
            "fresh1": load(V10 / "results" / "sam3_outputs_fresh1.json", V10 / "results" / "sam2_cross_fresh1.json",
                           lambda k: fresh_gt[k[1]]["gt_bbox"], lambda k: True)}
    sets["合并"] = sets["旧卷"] + sets["fresh1"]

    L = ["# v10 第二轮开发：SAM 2.1 交叉核对（只用已看过的旧卷和 fresh1）", "",
         "第一轮规则判为「换成 SAM 3 的框」的题，若 c = IoU(SAM 2.1 框, SAM 3 框) < t 就改为送人工。", "",
         "## 1. 第一轮放过的坏框 vs 好框，在三个信号上的中位数", "",
         "| 数据 | 信号 | 好框（IoU≥0.75）中位数 | 坏框（<0.75）中位数 | 坏框个数 |", "|---|---|---:|---:|---:|"]
    for name, recs in sets.items():
        rep = [r for r in recs if r["decision"] == "REPLACE"]
        for s in SIGNALS:
            good = [r[f"c_{s}"] for r in rep if r["iou"] >= 0.75 and r[f"c_{s}"] is not None]
            bad = [r[f"c_{s}"] for r in rep if r["iou"] < 0.75 and r[f"c_{s}"] is not None]
            if good and bad:
                L.append(f"| {name} | {s} | {st.median(good):.2f} | {st.median(bad):.2f} | {len(bad)} |")
    L += ["", "## 2. 规则网格", "", "| 数据 | 信号 | t | 送人工 | 自动通过坏框 | 坏框比例 | 大错 |", "|---|---|---:|---:|---:|---:|---:|"]
    for name, recs in sets.items():
        r0 = apply_r2(recs, "box", -1)
        L.append(f"| {name} | 第一轮（无核对） | — | {r0[0]:.1%} | {r0[1]}/{r0[2]} | {r0[1] / r0[2]:.1%} | {r0[3]} |")
        for s in SIGNALS:
            for t in THRESH:
                r = apply_r2(recs, s, t)
                L.append(f"| {name} | {s} | {t} | {r[0]:.1%} | {r[1]}/{r[2]} | {r[1] / r[2]:.1%} | {r[3]} |")
    (V10 / "results" / "dev_crosscheck.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
