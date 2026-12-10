"""Pre-registered round 3: does rule E1 hold on drones (DUT Anti-UAV)? GT is read only here.

Inputs : results/sam_outputs_cpu_drone.json (primary), results/sam_outputs_cuda_drone.json (timing / consistency),
         runs/drone_v5sam/run.sqlite (optional: the integrated v5 --sam-env run), data/drone/_eval/gt_key.json
Outputs: results/drone_eval.md, results/drone_eval.csv, runs/drone_audit/*.jpg (overlays for visual review, local only)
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
from aqe_pipeline import geometry as geo  # noqa: E402
from aqe_pipeline.render import draw_dashed_rect, draw_dotted_rect, load_font, load_image  # noqa: E402
from sam_refine.postprocess import AUTO_ACCEPT_AGREEMENT, guarded  # noqa: E402

spec = importlib.util.spec_from_file_location("v6_eval", REPO / "v6_precision_lab" / "scripts" / "03_eval_heldout.py")
v6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v6)
iou, boot_ci = v6.iou, v6.boot_ci


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def audit_overlay(img_path: Path, boxes: dict, out: Path, title: str):
    from PIL import Image, ImageDraw

    im = load_image(img_path)
    bs = [b for b in boxes.values() if b]
    union = [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]
    crop = geo.compute_square_crop(union, im.width, im.height)
    tile = im.crop(tuple(crop)).resize((512, 512), Image.Resampling.BICUBIC)
    d = ImageDraw.Draw(tile)

    def t(b):
        return tuple(v / 100.0 * 511 for v in geo.bbox_px_to_100(b, crop))

    draw_dotted_rect(d, t(boxes["GT"]), (0, 225, 255))
    draw_dashed_rect(d, t(boxes["R1"]), (255, 72, 72))
    d.rectangle([int(round(v)) for v in t(boxes["E1"])], outline=(40, 255, 120), width=2)
    canvas = Image.new("RGB", (512, 540), (20, 24, 30))
    canvas.paste(tile, (0, 28))
    ImageDraw.Draw(canvas).text((6, 6), title + " | cyan=GT red=R1 green=E1", fill=(235, 240, 245), font=load_font(12))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=92)


def gpu_consistency(cpu_items, gpu_path: Path):
    if not gpu_path.is_file():
        return []
    gd = json.loads(gpu_path.read_text(encoding="utf-8"))
    cpu = {it["box_id"]: it["results"] for it in cpu_items}
    diffs = []
    for it in gd["items"]:
        for name, r in it["results"].items():
            c = cpu.get(it["box_id"], {}).get(name)
            if name == "_timing" or not c or not r["sam_box"] or not c["sam_box"]:
                continue
            diffs.append(max(abs(a - b) for a, b in zip(r["sam_box"], c["sam_box"])))
    gm = gd["meta"]
    return [f"- GPU（{gm['gpu']}，torch {gm['torch']}）：{gm['images']} 张图 / {gm['prompts']} 个提示框共 {gm['wall_s']} s，"
            f"每图编码中位数 {gm['embed_ms_median']} ms；与 CPU 比较 {len(diffs)} 个框，{sum(x == 0 for x in diffs)} 个完全相同，"
            f"坐标最大差 {max(diffs):.1f} px"]


def v5_triage_vs_gt(v5db: Path, gt: dict, bad_iou: float = 0.75):
    """Full v5 GT-free triage (all signals, audit off) of the integrated --sam-env run, scored against GT."""
    conn = sqlite3.connect(f"{v5db.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT b.*, i.rel_path FROM boxes b JOIN images i ON i.image_id=b.image_id "
                        "WHERE b.route='vlm' AND b.final_bbox_json != ''").fetchall()
    conn.close()
    auto, review = [], []
    reasons: dict[str, int] = {}
    for r in rows:
        k = gt[Path(r["rel_path"]).name]
        v = iou(json.loads(r["final_bbox_json"]), k["gt_bbox"])
        (review if r["needs_review"] else auto).append((Path(r["rel_path"]).name, v))
        for x in json.loads(r["review_reasons_json"] or "[]"):
            reasons[x] = reasons.get(x, 0) + 1
    L = ["", f"### v5 完整分流（集成运行，所有无 GT 信号，抽检关闭）对照 GT（bad = IoU<{bad_iou}）", ""]
    for label, pool in (("自动通过", auto), ("进人工", review)):
        if pool:
            vals = [v for _, v in pool]
            bad = [f"{n}({v:.2f})" for n, v in pool if v < bad_iou]
            L.append(f"- {label}：{len(pool)}/{len(rows)} 框，均值 IoU {mean(vals):.4f}，最低 {min(vals):.4f}，"
                     f"bad {len(bad)} 个" + (f"：{', '.join(bad)}" if bad else ""))
    L.append(f"- 触发原因计数：{dict(sorted(reasons.items(), key=lambda kv: -kv[1]))}")
    return L


def main():
    data = json.loads((V7 / "results" / "sam_outputs_cpu_drone.json").read_text(encoding="utf-8"))
    gt = json.loads((V7 / "data" / "drone" / "_eval" / "gt_key.json").read_text(encoding="utf-8"))
    recs = []
    for it in data["items"]:
        k = gt[Path(it["image"]).name]
        g = k["gt_bbox"]
        m0 = it["results"]["M0"]
        s0, acc, agree = guarded(m0["prompt"], m0["sam_box"])
        e1 = s0 if it["r1_action"] == "refine" else m0["prompt"]
        inp = it["results"]["INPUT"]
        si, _, _ = guarded(inp["prompt"], inp["sam_box"])
        recs.append({"image": it["image"], "case": k["case"], "stratum": k["stratum"], "defect": k["defect_type"],
                     "size": k["size_bucket"], "r1_action": it["r1_action"], "r1_conf": it.get("r1_confidence", ""),
                     "iou_INPUT": iou(inp["prompt"], g), "iou_M0": iou(m0["prompt"], g), "iou_S0": iou(s0, g),
                     "iou_E1": iou(e1, g), "iou_SI": iou(si, g), "agree": round(agree, 4), "sam_accepted": int(acc),
                     "score": m0["score"], "_boxes": {"GT": g, "R1": m0["prompt"], "E1": e1}, "_path": None})
    imgs = {Path(p).name: p for p in (V7 / "data" / "drone" / "input" / "images").glob("*.jpg")}
    out = V7 / "results"
    cols = [c for c in recs[0] if not c.startswith("_")]
    with (out / "drone_eval.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows([{c: r[c] for c in cols} for r in recs])

    ref = [r for r in recs if r["case"] == "refine"]
    zb = [r for r in recs if r["case"] == "zero_box"]
    n = len(ref)
    L = [f"# v7 第三轮：无人机外部验证（DUT Anti-UAV，{n} 个粗框精修 + {len(zb)} 个零框；CPU 结果为准）", "",
         f"R1 判 refine {sum(r['r1_action'] == 'refine' for r in ref)} 框、keep {sum(r['r1_action'] == 'keep' for r in ref)} 框。", "",
         "| 方案 | 均值 IoU | IoU≥0.90 | IoU≥0.75 |", "|---|---:|---:|---:|"]
    for tag, col in (("输入缺陷粗框", "iou_INPUT"), ("M0 R1", "iou_M0"), ("S0 SAM(R1) 守卫（全部）", "iou_S0"),
                     ("**E1**", "iou_E1"), ("SI SAM(输入框)，不用 VLM", "iou_SI")):
        v = [r[col] for r in ref]
        L.append(f"| {tag} | {mean(v):.4f} | {sum(x >= 0.9 for x in v)}/{n} | {sum(x >= 0.75 for x in v)}/{n} |")
    L += ["", "| 对比 | 均值差 | 95% CI | 变好/变差/不变 |", "|---|---:|---|---:|"]
    res = {}
    for a, b in (("iou_E1", "iou_M0"), ("iou_S0", "iou_M0"), ("iou_SI", "iou_M0")):
        d = [r[a] - r[b] for r in ref]
        lo, hi = boot_ci(d)
        res[(a, b)] = (round(mean(d), 4), lo, hi)
        L.append(f"| {a[4:]} − {b[4:]} | {mean(d):+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
                 f"{sum(x > 0.005 for x in d)}/{sum(x < -0.005 for x in d)}/{sum(abs(x) <= 0.005 for x in d)} |")
    md, lo, _ = res[("iou_E1", "iou_M0")]
    sup = md >= 0.01 and lo > 0
    L.append(f"\n**预注册主判定（E1−M0 ≥ +0.01 且 CI 下界 > 0）**：{md:+.4f}，下界 {lo:+.4f} → "
             + ("**满足：E1 在无人机上成立**" if sup else "**不满足：未证实 E1 在无人机上有提升**"))
    L.append(f"\n**次要·非劣判定（CI 下界 > −0.02）**：下界 {lo:+.4f} → " + ("满足：E1 不伤害无人机框" if lo > -0.02 else "不满足：不能排除伤害"))

    L += ["", "### 分组", "", "| 分组 | n | 输入 | M0 | E1 | SI |", "|---|---:|---:|---:|---:|---:|"]
    groups = {}
    for r in ref:
        for key in (f"尺寸={r['stratum']}", f"缺陷={r['defect']}", f"R1={r['r1_action']}"):
            groups.setdefault(key, []).append(r)
    for gname in sorted(groups):
        xs = groups[gname]
        L.append(f"| {gname} | {len(xs)} | {mean([x['iou_INPUT'] for x in xs]):.3f} | {mean([x['iou_M0'] for x in xs]):.3f} | "
                 f"{mean([x['iou_E1'] for x in xs]):.3f} | {mean([x['iou_SI'] for x in xs]):.3f} |")

    if zb:
        L += ["", f"### 零框（{len(zb)} 个单机图片，描述）", "", "| 图片 | 尺寸 | S1 粗框 | R1 | E1 |", "|---|---|---:|---:|---:|"]
        for r in zb:
            L.append(f"| {r['image']} | {r['stratum']} | {r['iou_INPUT']:.3f} | {r['iou_M0']:.3f} | {r['iou_E1']:.3f} |")
        L.append(f"| 均值 | | {mean([r['iou_INPUT'] for r in zb]):.3f} | {mean([r['iou_M0'] for r in zb]):.3f} | {mean([r['iou_E1'] for r in zb]):.3f} |")

    L += ["", "### 一致度检查（最终框按 E1，含零框）", ""]
    allr = ref + zb
    for label, pool in ((f"A ≥ {AUTO_ACCEPT_AGREEMENT} 自动通过", [r for r in allr if r["agree"] >= AUTO_ACCEPT_AGREEMENT]),
                        (f"A < {AUTO_ACCEPT_AGREEMENT} 进人工", [r for r in allr if r["agree"] < AUTO_ACCEPT_AGREEMENT])):
        if pool:
            v = [r["iou_E1"] for r in pool]
            L.append(f"- {label}：{len(pool)}/{len(allr)} 框，均值 IoU {mean(v):.4f}，最低 {min(v):.4f}，"
                     f"IoU<0.75 共 {sum(x < 0.75 for x in v)} 个")

    meta = data["meta"]
    L += ["", "### 运行与一致性", "",
          f"- CPU（torch {meta['torch']}）：{meta['images']} 张图 / {meta['prompts']} 个提示框共 {meta['wall_s']} s，每图编码中位数 {meta['embed_ms_median']} ms"]
    L += gpu_consistency(data["items"], V7 / "results" / "sam_outputs_cuda_drone.json")
    v5db = V7 / "runs" / "drone_v5sam" / "run.sqlite"
    if v5db.is_file():
        conn = sqlite3.connect(f"{v5db.resolve().as_uri()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        fin = {Path(r["rel_path"]).name: json.loads(r["final_bbox_json"]) for r in conn.execute(
            "SELECT b.final_bbox_json, i.rel_path FROM boxes b JOIN images i ON i.image_id=b.image_id "
            "WHERE b.route='vlm' AND b.final_bbox_json != ''")}
        conn.close()
        diffs = [max(abs(a - b) for a, b in zip(fin[Path(r['image']).name], r["_boxes"]["E1"])) for r in allr
                 if Path(r["image"]).name in fin]
        L.append(f"- v5 集成运行（`--sam-env`，GPU）与本脚本 E1 结果比较：{len(diffs)} 个框，"
                 f"{sum(x == 0 for x in diffs)} 个完全相同，坐标最大差 {max(diffs):.1f} px" if diffs else "- v5 集成运行：无可比框")

        L += v5_triage_vs_gt(v5db, gt)

    L += ["", "### 逐框（精修）", "", "| 图片 | 尺寸 | 缺陷 | R1 | 置信 | 输入 | M0 | E1 | SI | A |", "|---|---|---|---|---|---:|---:|---:|---:|---:|"]
    for r in ref:
        L.append(f"| {r['image']} | {r['stratum']} | {r['defect']} | {r['r1_action']} | {r['r1_conf']} | {r['iou_INPUT']:.3f} | "
                 f"{r['iou_M0']:.3f} | {r['iou_E1']:.3f} | {r['iou_SI']:.3f} | {r['agree']:.3f} |")
    (out / "drone_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    audit = [r for r in allr if abs(r["iou_E1"] - r["iou_M0"]) > 0.05 or r["iou_E1"] < 0.75]
    for r in audit:
        name = Path(r["image"]).stem
        audit_overlay(Path(imgs[Path(r["image"]).name]), r["_boxes"], V7 / "runs" / "drone_audit" / f"{name}.jpg",
                      f"{name} {r['stratum']} {r['defect']} M0={r['iou_M0']:.2f} E1={r['iou_E1']:.2f}")
    print("\n".join(L[:36]))
    print(f"audit overlays: {len(audit)} -> {V7 / 'runs' / 'drone_audit'}")


if __name__ == "__main__":
    main()
