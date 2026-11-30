"""Round 5 evaluation on the tiny-drone video sets (PLAN.md round 5). GT at frame t is read only here.

  --set track_explore : score the candidate rules, pick one per family, write results/frozen_rule_r5.json
  --set track_confirm : evaluate the frozen rule(s) on the fresh confirmation videos (fixed-sequence decision)

Rules act only on tiny boxes (short side of the R1 box < 35 px; non-tiny boxes get E1):
  E1  current v5 rule: R1 refine -> guarded native SAM (IoU with R1 >= 0.70); keep -> R1 box
  B1  (no keyframes) E1, then width/height = median over SAM boxes of frames t, t+-2, t+-4 (neighbours prompted
      with the frame-t R1 box, counted only if IoU(neighbour SAM, R1) >= 0.5); centre from frame t
  A1  (keyframes) E1, then SAM boxes E1 accepted get the per-side offsets human - SAM measured on the keyframes
      t-16 / t+16 (relative to the SAM box size, averaged; a keyframe counts if IoU(SAM, human) >= 0.5)
  A2  (keyframes) for keep and refine alike: frame-t SAM(R1) box accepted if IoU with R1 >= 0.3 and its width and
      height are within [2/3, 1.5] x the mean keyframe SAM box size, then A1 offsets; otherwise R1 box
Descriptive: INPUT, R1, INTERP (linear interpolation of the two keyframe boxes).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import sys
from pathlib import Path

V7 = Path(__file__).resolve().parent.parent
REPO = V7.parent
sys.path.insert(0, str(V7))
import sam_refine  # noqa: E402,F401
from sam_refine.postprocess import guarded  # noqa: E402
from sam_refine.temporal import (apply_offsets, interp_box, mean_offsets, median_size_box,  # noqa: E402
                                 side_offsets, size_ratio_ok, wh)

spec = importlib.util.spec_from_file_location("v6_eval", REPO / "v6_precision_lab" / "scripts" / "03_eval_heldout.py")
v6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v6)
iou, boot_ci = v6.iou, v6.boot_ci

TINY_PX = 35
FAMILIES = {"no_keyframe": ["B1"], "keyframe": ["A1", "A2"]}   # simplicity order inside a family
RULES = ["E1", "B1", "A1", "A2"]
DESC = {"E1": "现行 v5：R1 refine 用守卫 SAM，keep 不动", "B1": "E1 + 前后帧（±2、±4）SAM 宽高中位数",
        "A1": "E1 + 关键帧（±16）测得的 SAM 各边偏差校正", "A2": "关键帧锚定：keep 也用 SAM（尺寸与关键帧一致才采纳）+ 偏差校正"}


def is_tiny(b):
    return min(wh(b)) < TINY_PX


def kf_offsets(it):
    offs, sizes = [], []
    for k in it["keyframes"].values():
        sb = k["sam_box"]
        if sb and iou(sb, k["human_box"]) >= 0.5:
            offs.append(side_offsets(k["human_box"], sb))
            sizes.append(wh(sb))
    if not offs:
        return None, None
    ref = [0.0, 0.0, sum(w for w, _ in sizes) / len(sizes), sum(h for _, h in sizes) / len(sizes)]
    return mean_offsets(offs), ref


def apply_rule(rule: str, it: dict):
    m0 = it["results"]["M0"]["prompt"]
    sb = it["results"]["M0"]["sam_box"]
    box, acc, _ = guarded(m0, sb)
    e1 = box if it.get("r1_action") == "refine" else m0
    e1_sam = it.get("r1_action") == "refine" and acc
    if rule == "E1" or not is_tiny(m0):
        return e1
    if rule == "B1":
        if not e1_sam:
            return e1
        boxes = [e1] + [n["sam_box"] for n in it["neighbours"].values() if n["sam_box"] and iou(n["sam_box"], m0) >= 0.5]
        return median_size_box(e1, boxes)
    offs, ref = kf_offsets(it)
    if rule == "A1":
        return apply_offsets(e1, offs) if (e1_sam and offs) else e1
    if rule == "A2":
        if offs is None:
            return e1
        if sb and iou(sb, m0) >= 0.3 and size_ratio_ok(sb, ref):
            return apply_offsets(sb, offs)
        return m0
    raise ValueError(rule)


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def cluster_ci(diffs, groups, n=2000, seed=7):
    """Bootstrap over videos (clusters) instead of frames."""
    by = {}
    for d, g in zip(diffs, groups):
        by.setdefault(g, []).append(d)
    keys = sorted(by)
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        pick = [by[rng.choice(keys)] for _ in keys]
        flat = [x for grp in pick for x in grp]
        stats.append(sum(flat) / len(flat))
    stats.sort()
    return round(stats[int(0.025 * n)], 4), round(stats[int(0.975 * n) - 1], 4)


def records(set_name: str):
    data = json.loads((V7 / "results" / f"sam_outputs_cpu_{set_name}.json").read_text(encoding="utf-8"))
    gt = json.loads((V7 / "data" / set_name / "_eval" / "gt_key.json").read_text(encoding="utf-8"))
    kf = json.loads((V7 / "data" / set_name / "keyframes.json").read_text(encoding="utf-8"))
    recs = []
    for it in data["items"]:
        name = Path(it["image"]).name
        k, g = gt[name], gt[name]["gt_bbox"]
        rec = {"image": name, "video": k["video"], "frame": k["frame"], "defect": k["defect_type"],
               "r1_action": it.get("r1_action", ""), "r1_conf": it.get("r1_confidence", ""),
               "gt_w": round(g[2] - g[0], 1), "gt_h": round(g[3] - g[1], 1),
               "iou_INPUT": iou(it["results"]["INPUT"]["prompt"], g), "iou_R1": iou(it["results"]["M0"]["prompt"], g),
               "iou_INTERP": iou(interp_box(kf[name]["-16"]["box"], kf[name]["16"]["box"], 0.5), g)}
        short = min(g[2] - g[0], g[3] - g[1])
        cerr = lambda b: round((((b[0] + b[2]) - (g[0] + g[2])) ** 2 + ((b[1] + b[3]) - (g[1] + g[3])) ** 2) ** 0.5 / 2 / short, 4)  # noqa: E731
        rec["cerr_INPUT"], rec["cerr_R1"] = cerr(it["results"]["INPUT"]["prompt"]), cerr(it["results"]["M0"]["prompt"])
        for r in RULES:
            b = apply_rule(r, it)
            rec[f"iou_{r}"] = iou(b, g)
            rec[f"cerr_{r}"] = cerr(b)
        recs.append(rec)
    return recs


def table(recs, cols):
    n = len(recs)
    L = ["| 方案 | 均值 IoU | IoU≥0.90 | IoU≥0.75 |", "|---|---:|---:|---:|"]
    for tag, col in cols:
        v = [r[col] for r in recs]
        L.append(f"| {tag} | {mean(v):.4f} | {sum(x >= 0.9 for x in v)}/{n} | {sum(x >= 0.75 for x in v)}/{n} |")
    return L


def diff_row(recs, a, b):
    d = [r[f"iou_{a}"] - r[f"iou_{b}"] for r in recs]
    lo, hi = boot_ci(d)
    clo, chi = cluster_ci(d, [r["video"] for r in recs])
    return mean(d), lo, hi, clo, chi, (f"| {a} − {b} | {mean(d):+.4f} | [{lo:+.4f}, {hi:+.4f}] | [{clo:+.4f}, {chi:+.4f}] | "
                                      f"{sum(x > 0.005 for x in d)}/{sum(x < -0.005 for x in d)}/{sum(abs(x) <= 0.005 for x in d)} |")


def write_csv(recs, path):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)


def explore():
    recs = records("track_explore")
    write_csv(recs, V7 / "results" / "track_explore.csv")
    cols = [("输入缺陷粗框", "iou_INPUT"), ("R1", "iou_R1")] + [(f"{r} {DESC[r]}", f"iou_{r}") for r in RULES] + \
           [("INTERP 两关键帧线性插值（参照）", "iou_INTERP")]
    L = [f"# 第五轮探索：超小无人机 + 视频前后帧（探索组视频 {len({r['video'] for r in recs})} 段，{len(recs)} 个中心帧；CPU）", "",
         "仅用于选规则，不作确认。", ""] + table(recs, cols)
    L += ["", "| 对比 | 均值差 | 95% CI（按帧） | 95% CI（按视频） | 变好/变差/不变 |", "|---|---:|---|---|---:|"]
    scores = {r: round(mean([x[f"iou_{r}"] for x in recs]), 4) for r in RULES}
    for r in RULES[1:]:
        L.append(diff_row(recs, r, "E1")[-1])
    frozen = {}
    for fam, rules in FAMILIES.items():
        best = max(rules, key=lambda r: scores[r])
        near = [r for r in rules if scores[best] - scores[r] < 0.005]
        pick = near[0]
        gain = round(scores[pick] - scores["E1"], 4)
        frozen[fam] = {"rule": pick, "explore_gain_vs_E1": gain, "carried": gain >= 0.005}
        L.append(f"\n族 {fam}：{', '.join(f'{r}={scores[r]:.4f}' for r in rules)}；选 **{pick}**，相对 E1 {gain:+.4f} → "
                 + ("进入确认" if gain >= 0.005 else "增益 < +0.005，不进入确认"))
    order = sorted([f for f in frozen if frozen[f]["carried"]], key=lambda f: -frozen[f]["explore_gain_vs_E1"])
    out = {"families": frozen, "test_order": [frozen[f]["rule"] for f in order], "tiny_px": TINY_PX, "key_gap": 16,
           "neighbours": [-4, -2, 2, 4], "selected_on": "track_explore", "explore_scores": scores}
    (V7 / "results" / "frozen_rule_r5.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    L += ["", f"冻结：确认顺序 {out['test_order'] or '（无规则进入确认）'}", "", "### 逐帧", "",
          "| 帧 | 缺陷 | R1 | 输入 | R1 | E1 | B1 | A1 | A2 | INTERP |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in recs:
        L.append(f"| {r['image']} | {r['defect']} | {r['r1_action']} | {r['iou_INPUT']:.3f} | {r['iou_R1']:.3f} | {r['iou_E1']:.3f} | "
                 f"{r['iou_B1']:.3f} | {r['iou_A1']:.3f} | {r['iou_A2']:.3f} | {r['iou_INTERP']:.3f} |")
    (V7 / "results" / "track_explore.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def confirm():
    frozen = json.loads((V7 / "results" / "frozen_rule_r5.json").read_text(encoding="utf-8"))
    recs = records("track_confirm")
    write_csv(recs, V7 / "results" / "track_confirm.csv")
    cols = [("输入缺陷粗框", "iou_INPUT"), ("R1", "iou_R1")] + [(f"{r} {DESC[r]}", f"iou_{r}") for r in RULES] + \
           [("INTERP 两关键帧线性插值（参照）", "iou_INTERP")]
    L = [f"# 第五轮确认：超小无人机 + 视频前后帧（确认组视频 {len({r['video'] for r in recs})} 段，全新 {len(recs)} 个中心帧；CPU）", "",
         f"冻结的检验顺序：{frozen['test_order']}（固定顺序：前一个通过才检验下一个）", ""] + table(recs, cols)
    L += ["", "| 对比 | 均值差 | 95% CI（按帧） | 95% CI（按视频，次要） | 变好/变差/不变 |", "|---|---:|---|---|---:|"]
    for r in RULES[1:]:
        L.append(diff_row(recs, r, "E1")[-1])
    L.append(diff_row(recs, "E1", "R1")[-1])
    L.append("")
    for rule in frozen["test_order"]:
        md, lo, _, _, _, _ = diff_row(recs, rule, "E1")
        ok = md >= 0.01 and lo > 0
        L.append(f"**预注册主判定 {rule} − E1 ≥ +0.01 且按帧 CI 下界 > 0**：{md:+.4f}，下界 {lo:+.4f} → "
                 + ("**满足（确认）**" if ok else "**不满足**"))
        if not ok:
            break
    L += ["", "### 中心误差（补充描述指标，确认数据生成前加入：框中心到 GT 中心的距离 / GT 短边，基本不受框宽松程度影响）", "",
          "| 方案 | 均值 | 中位数 | ≤0.25 的帧数 |", "|---|---:|---:|---:|"]
    for tag in ["INPUT", "R1"] + RULES:
        v = sorted(r[f"cerr_{tag}"] for r in recs)
        L.append(f"| {tag} | {mean(v):.3f} | {v[len(v) // 2]:.3f} | {sum(x <= 0.25 for x in v)}/{len(v)} |")
    L += ["", "### 分组", "", "| 分组 | n | R1 | E1 | B1 | A1 | A2 |", "|---|---:|---:|---:|---:|---:|---:|"]
    groups = {}
    for r in recs:
        for key in (f"缺陷={r['defect']}", f"R1={r['r1_action']}", f"视频={r['video']}"):
            groups.setdefault(key, []).append(r)
    for gname in sorted(groups):
        g = groups[gname]
        L.append(f"| {gname} | {len(g)} | " + " | ".join(f"{mean([x[c] for x in g]):.3f}" for c in
                                                       ("iou_R1", "iou_E1", "iou_B1", "iou_A1", "iou_A2")) + " |")
    L += ["", "### 逐帧", "", "| 帧 | 缺陷 | R1 | 输入 | R1 | E1 | B1 | A1 | A2 | INTERP |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in recs:
        L.append(f"| {r['image']} | {r['defect']} | {r['r1_action']} | {r['iou_INPUT']:.3f} | {r['iou_R1']:.3f} | {r['iou_E1']:.3f} | "
                 f"{r['iou_B1']:.3f} | {r['iou_A1']:.3f} | {r['iou_A2']:.3f} | {r['iou_INTERP']:.3f} |")
    (V7 / "results" / "track_confirm.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:30]))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", choices=["track_explore", "track_confirm"], required=True)
    args = ap.parse_args()
    explore() if args.set == "track_explore" else confirm()


if __name__ == "__main__":
    main()
