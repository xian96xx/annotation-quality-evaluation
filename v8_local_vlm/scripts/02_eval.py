"""Score a local model against Claude on the same exam, as pre-registered in ../PREREG.md. GT is read only here.

    D:\\dev\\python\\python.exe -I v8_local_vlm/scripts/02_eval.py --model-tag gemma4-12b-it-q4_K_M_think-off_e1

Reads (all read-only): runs/<set>__claude_e1 and runs/<set>__<model-tag> (made by 01_run_sets.py), the original
Claude runs <module>/runs/<set>_r1 (rendered views and R1 boxes) and <module>/data/<set>/_eval/gt_key.json.
Writes results/<model-tag>_vs_claude.md and results/<model-tag>_vs_claude.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lvlm_common import (DAMAGE_IOU, DOMAIN, GOOD_IOU, NI_MARGIN, SETS, TINY_PX, V8, boot_ci, claude_run,  # noqa: E402
                         decision_correct, gt_path, iou, is_fallback, mean, median, non_inferior, ro, sha256_file,
                         short_side)

WHO = {"c": "Claude", "l": "本地模型"}


def load_run(workdir: Path) -> dict[str, dict]:
    """image file name -> the VLM-routed box of that image (one target per image in these sets)."""
    conn = ro(workdir / "run.sqlite")
    try:
        rows = conn.execute("SELECT b.*, i.rel_path FROM boxes b JOIN images i ON i.image_id = b.image_id "
                            "WHERE b.route = 'vlm' ORDER BY b.box_id").fetchall()
        calls = conn.execute("SELECT box_id, stage, status, latency_ms FROM vlm_calls").fetchall()
    finally:
        conn.close()
    lat, errors = {}, Counter()
    for c in calls:
        if c["status"] == "done" and c["stage"] in ("S1", "R1") and c["latency_ms"]:
            lat.setdefault(c["box_id"], []).append(float(c["latency_ms"]))
        elif c["status"] != "done":
            errors[c["status"]] += 1
    out = {}
    for r in rows:
        def jb(col):  # older run databases (v6 heldout / heldout2) predate the sam_json column
            return json.loads(r[col]) if col in r.keys() and r[col] else None
        name = Path(r["rel_path"]).name
        if name in out:
            raise ValueError(f"{workdir}: more than one VLM box on {name}")
        sam = jb("sam_json")
        out[name] = {"stem": r["file_stem"], "mode": r["mode"],
                     "input": jb("work_bbox_json") if r["mode"] == "refine" else jb("s1_bbox_json"),
                     "r1": jb("r1_bbox_json"), "e1": jb("final_bbox_json"), "action": r["r1_action"] or "",
                     "conf": r["r1_confidence"] or "", "note": r["guardrail_note"] or "",
                     "reason": r["r1_reason"] or "", "s1_found": r["s1_found"], "review": r["needs_review"],
                     "sam_accepted": bool(sam and sam.get("accepted")), "latency_ms": lat.get(r["box_id"], [])}
    out["__errors__"] = dict(errors)
    return out


def view_hash(run_dir: Path, stage: str, stem: str) -> str | None:
    return sha256_file(run_dir / "views" / stage / f"{stem}.jpg")


def build_records(model_tag: str):
    recs, checks = [], {}
    for name in SETS:
        gt = json.loads(gt_path(name).read_text(encoding="utf-8"))
        orig_dir, c_dir, l_dir = claude_run(name), V8 / "runs" / f"{name}__claude_e1", V8 / "runs" / f"{name}__{model_tag}"
        orig, cl, lm = load_run(orig_dir), load_run(c_dir), load_run(l_dir)
        checks[name] = {"errors_claude": cl.pop("__errors__"), "errors_local": lm.pop("__errors__")}
        orig.pop("__errors__")
        for img, g in gt.items():
            o, c, m = orig.get(img), cl.get(img), lm.get(img)
            gb = g["gt_bbox"]
            rec = {"set": name, "domain": DOMAIN[name], "image": img, "gt_short": round(short_side(gb), 1),
                   "nontiny": short_side(gb) >= TINY_PX, "missing": not (o and c and m)}
            if rec["missing"]:
                recs.append(rec)
                continue
            rec["mode"] = o["mode"]
            rec["defect"] = g.get("defect_type") or ("zero_box" if o["mode"] == "zero_box" else "")
            # same exam: the request images both answerers saw (R1 view for refine items, S1 view for zero-box ones)
            stage = "R1" if o["mode"] == "refine" else "S1"
            h0 = view_hash(orig_dir, stage, o["stem"])
            rec["view_same_claude"] = h0 is not None and h0 == view_hash(c_dir, stage, c["stem"])
            rec["view_same_local"] = h0 is not None and h0 == view_hash(l_dir, stage, m["stem"])
            rec["claude_r1_reproduced"] = c["r1"] == o["r1"]
            if o["mode"] == "refine":
                rec["iou_input"] = iou(o["input"], gb)
            for p, x in (("c", c), ("l", m)):
                rec[f"{p}_action"], rec[f"{p}_conf"], rec[f"{p}_note"] = x["action"], x["conf"], x["note"]
                rec[f"{p}_iou_r1"] = iou(x["r1"], gb) if x["r1"] else 0.0
                rec[f"{p}_iou_e1"] = iou(x["e1"], gb) if x["e1"] else 0.0
                rec[f"{p}_auto"] = x["review"] == 0 and bool(x["e1"])
                rec[f"{p}_sam_accepted"] = x["sam_accepted"]
                rec[f"{p}_s1_found"] = x["s1_found"]
                rec[f"{p}_latency_s"] = round(sum(x["latency_ms"]) / 1000.0, 1)
                rec[f"{p}_reason"] = x["reason"]
                if o["mode"] == "zero_box":
                    rec[f"{p}_iou_s1"] = iou(x["input"], gb) if x["input"] else 0.0
            recs.append(rec)
    return recs, checks


def pct(a, b):
    return f"{a}/{b}" + (f"（{100 * a / b:.0f}%）" if b else "")


def method_rows(rs, cols):
    n = len(rs)
    out = []
    for label, key in cols:
        v = [r[key] for r in rs]
        out.append(f"| {label} | {mean(v):.4f} | {sum(x >= 0.9 for x in v)}/{n} | {sum(x >= GOOD_IOU for x in v)}/{n} |")
    return out


def diff_row(rs, label, a, b):
    d = [r[a] - r[b] for r in rs]
    lo, hi = boot_ci(d)
    better, worse = sum(x > 0.005 for x in d), sum(x < -0.005 for x in d)
    return (f"| {label} | {mean(d):+.4f} | [{lo:+.4f}, {hi:+.4f}] | {better}/{worse}/{len(d) - better - worse} |",
            mean(d), lo)


def fmt_reason(s: str, n: int = 60) -> str:
    s = " ".join(str(s).split()).replace("|", "/")
    return s if len(s) <= n else s[: n - 1] + "…"


def receipts_wall(model_tag: str) -> tuple[float, list]:
    total, rows = 0.0, []
    for name in SETS:
        p = V8 / "runs" / f"{name}__{model_tag}" / "v8_receipt.json"
        if p.is_file():
            rr = json.loads(p.read_text(encoding="utf-8"))
            total += sum(r["wall_s"] for r in rr)
            rows.append((name, len(rr), sum(r["wall_s"] for r in rr), rr[-1]["exit_code"]))
    return total, rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", required=True)
    args = ap.parse_args()
    tag = args.model_tag
    recs, checks = build_records(tag)
    ok = [r for r in recs if not r["missing"]]
    ref = [r for r in ok if r["mode"] == "refine"]
    same = [r for r in ref if r["view_same_claude"] and r["view_same_local"]]
    prim = [r for r in same if r["nontiny"]]
    zb = [r for r in ok if r["mode"] == "zero_box" and r["nontiny"] and r["view_same_claude"] and r["view_same_local"]]

    out_dir = V8 / "results"
    out_dir.mkdir(exist_ok=True)
    fields = sorted({k for r in recs for k in r}, key=lambda k: (k[:2] in ("c_", "l_"), k))
    with (out_dir / f"{tag}_vs_claude.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(recs)

    L = [f"# 本地模型 vs Claude：同一张卷（{tag}）", "",
         "预注册：`v8_local_vlm/PREREG.md`。IoU 是与公开数据集真值框的一致度（代理指标），不是人工验收的准确率。", "",
         "## 1. 同卷核对", "",
         f"- 真值条目 {len(recs)} 个，三个运行里都找到的 {len(ok)} 个，缺失 {sum(r['missing'] for r in recs)} 个。",
         f"- refine 题：本地模型看到的 R1 请求图与 Claude 原运行逐字节相同 {sum(r['view_same_local'] for r in ref)}/{len(ref)}；"
         f"Claude 缓存复跑相同 {sum(r['view_same_claude'] for r in ref)}/{len(ref)}。",
         f"- zero-box 题：S1 请求图相同（本地 / Claude 复跑） {sum(r['view_same_local'] for r in ok if r['mode'] == 'zero_box')}"
         f" / {sum(r['view_same_claude'] for r in ok if r['mode'] == 'zero_box')}，"
         f"共 {sum(r['mode'] == 'zero_box' for r in ok)} 题（R1 请求图取决于各自的 S1 框，本来就不同）。",
         f"- Claude 缓存复跑得到的 R1 框与原运行一致 {sum(r['claude_r1_reproduced'] for r in ok)}/{len(ok)}。",
         f"- 未完成的调用（Claude 复跑 / 本地）：" + "；".join(f"{k} {v['errors_claude'] or 0} / {v['errors_local'] or 0}"
                                                  for k, v in checks.items()), "",
         f"## 2. 主判定（非超小 refine 题，真值短边 ≥ {TINY_PX:.0f} px，同卷：n = {len(prim)}）", "",
         "| 方法 | 均值 IoU | IoU≥0.90 | IoU≥0.75 |", "|---|---:|---:|---:|"]
    L += method_rows(prim, [("INPUT（合成缺陷粗框）", "iou_input"), ("Claude R1", "c_iou_r1"), ("本地 R1", "l_iou_r1"),
                            ("Claude E1（R1 + SAM）", "c_iou_e1"), ("本地 E1（R1 + SAM）", "l_iou_e1")])
    L += ["", "| 配对差 | 均值 | 95% CI（按题 bootstrap） | 变好/变差/不变 |", "|---|---:|---|---:|"]
    r_prim, d_prim, lo_prim = diff_row(prim, "**本地 R1 − Claude R1（主判定）**", "l_iou_r1", "c_iou_r1")
    r_use, d_use, lo_use = diff_row(prim, "本地 R1 − INPUT", "l_iou_r1", "iou_input")
    L += [r_prim, r_use,
          diff_row(prim, "Claude R1 − INPUT", "c_iou_r1", "iou_input")[0],
          diff_row(prim, "本地 E1 − Claude E1", "l_iou_e1", "c_iou_e1")[0],
          diff_row(prim, "本地 E1 − 本地 R1（SAM 的作用）", "l_iou_e1", "l_iou_r1")[0],
          diff_row(prim, "Claude E1 − Claude R1", "c_iou_e1", "c_iou_r1")[0]]
    ni, useful = non_inferior(lo_prim), lo_use > 0
    L += ["", f"- 预注册判定一（能否替代）：本地 R1 − Claude R1 的 CI 下界 {lo_prim:+.4f}，"
              f"{'高于' if ni else '没有高于'} −{NI_MARGIN} → **{'可以替代 Claude 作答 R1' if ni else '不能替代 Claude 作答 R1'}**。",
          f"- 预注册判定二（有没有用）：本地 R1 − INPUT 的 CI 下界 {lo_use:+.4f} → "
          f"**{'本地模型的修框有用' if useful else '本地模型的修框没有可靠的增益'}**。", ""]

    L += ["## 3. 该改的改了没有、好框改坏没有（同一批题）", "",
          "| 作答 | 判断正确 | 好框误判 refine | 坏框漏判 keep | 好框被改坏（E1 IoU < 0.90） | 回退（解析失败/非法框） |",
          "|---|---:|---:|---:|---:|---:|"]
    clean = [r for r in prim if r["defect"] == "clean_gt"]
    bad = [r for r in prim if r["defect"] != "clean_gt"]
    for p in ("c", "l"):
        L.append(f"| {WHO[p]} | {pct(sum(decision_correct(r[f'{p}_action'], r['defect']) for r in prim), len(prim))} | "
                 f"{sum(r[f'{p}_action'] == 'refine' for r in clean)}/{len(clean)} | "
                 f"{sum(r[f'{p}_action'] != 'refine' for r in bad)}/{len(bad)} | "
                 f"{sum(r[f'{p}_iou_e1'] < DAMAGE_IOU for r in clean)}/{len(clean)} | "
                 f"{sum(is_fallback(r[f'{p}_note']) for r in prim)}/{len(prim)} |")
    L += ["", "置信度分布：" + "；".join(f"{WHO[p]} " + ", ".join(f"{k or '空'} {v}" for k, v in
                                                       sorted(Counter(r[f'{p}_conf'] for r in prim).items()))
                                        for p in ("c", "l")), ""]

    L += ["## 4. 分流（v5 triage，审核置信度 low、抽检 0）", "",
          f"| 作答 | 自动通过 | 自动通过里的坏框（E1 IoU < {GOOD_IOU}） | 送人工 |", "|---|---:|---:|---:|"]
    for p in ("c", "l"):
        auto = [r for r in prim if r[f"{p}_auto"]]
        L.append(f"| {WHO[p]} | {pct(len(auto), len(prim))} | {sum(r[f'{p}_iou_e1'] < GOOD_IOU for r in auto)}/{len(auto)} | "
                 f"{len(prim) - len(auto)} |")
    L.append("")

    L += ["## 5. 分组（均值 IoU，描述性）", "", "| 分组 | n | INPUT | Claude R1 | 本地 R1 | Claude E1 | 本地 E1 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    groups = {}
    for r in prim:
        for key in (f"领域={r['domain']}", f"缺陷={r['defect']}", f"集={r['set']}"):
            groups.setdefault(key, []).append(r)
    for gname in sorted(groups):
        g = groups[gname]
        L.append(f"| {gname} | {len(g)} | " + " | ".join(
            f"{mean([x[k] for x in g]):.3f}" for k in ("iou_input", "c_iou_r1", "l_iou_r1", "c_iou_e1", "l_iou_e1")) + " |")
    L.append("")

    L += [f"## 6. 零框自动标框（非超小 zero-box 题，n = {len(zb)}，描述性）", "",
          "| 作答 | S1 找到 | S1 均值 IoU | R1 均值 IoU | E1 均值 IoU |", "|---|---:|---:|---:|---:|"]
    for p in ("c", "l"):
        L.append(f"| {WHO[p]} | {sum(bool(r[f'{p}_s1_found']) for r in zb)}/{len(zb)} | "
                 f"{mean([r[f'{p}_iou_s1'] for r in zb]):.3f} | {mean([r[f'{p}_iou_r1'] for r in zb]):.3f} | "
                 f"{mean([r[f'{p}_iou_e1'] for r in zb]):.3f} |")
    L.append("")

    lat = [r["l_latency_s"] for r in ok if r["l_latency_s"]]
    total, rows = receipts_wall(tag)
    L += ["## 7. 速度（本地模型）", "",
          f"- 每题模型耗时（S1 + R1）：均值 {mean(lat):.1f} s，中位数 {median(lat):.1f} s，共 {len(lat)} 题。",
          f"- 五个集整体墙钟（含 SAM 和渲染）：{total / 60:.1f} 分钟；" + "；".join(
              f"{n} {w / 60:.1f} 分钟（{k} 次，退出码 {rc}）" for n, k, w, rc in rows), ""]

    worst = sorted(prim, key=lambda r: r["l_iou_r1"] - r["c_iou_r1"])[:10]
    L += ["## 8. 本地模型比 Claude 差得最多的 10 题（R1）", "",
          "| 集 | 图 | 缺陷 | INPUT | Claude R1 | 本地 R1 | 本地动作/置信度 | 本地给的理由 |", "|---|---|---|---:|---:|---:|---|---|"]
    for r in worst:
        L.append(f"| {r['set']} | {r['image']} | {r['defect']} | {r['iou_input']:.3f} | {r['c_iou_r1']:.3f} | "
                 f"{r['l_iou_r1']:.3f} | {r['l_action']}/{r['l_conf']} | {fmt_reason(r['l_reason'])} |")
    L += ["", f"排除：超小目标（真值短边 < {TINY_PX:.0f} px）refine 题 {sum(not r['nontiny'] for r in ref)} 个；"
              f"请求图不一致的 refine 题 {len(ref) - len(same)} 个。逐题明细见 `{tag}_vs_claude.csv`。"]
    (out_dir / f"{tag}_vs_claude.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nprimary: n={len(prim)} diff={d_prim:+.4f} ci_low={lo_prim:+.4f} non_inferior={ni}; "
          f"vs input diff={d_use:+.4f} ci_low={lo_use:+.4f}")


if __name__ == "__main__":
    main()
