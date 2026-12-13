"""Track B Step 4: Evaluate trained YOLO11m on untouched v11 bench40, YOLO11m x Qwen4 cascade, and v8 DUT cross-domain."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any

from PIL import Image
from ultralytics import YOLO

V11 = Path(__file__).resolve().parents[1]
REPO = V11.parent

sys.path.insert(0, str(V11))
sys.path.insert(0, str(REPO / "v11_panouav_qa" / "scripts"))
sys.path.insert(0, str(REPO / "v5_prod_pipeline"))
sys.path.insert(0, str(REPO / "v8_local_vlm" / "scripts"))

from aqe_pipeline import geometry as geo  # noqa: E402
from aqe_pipeline import render  # noqa: E402
from lvlm_common import SETS, TINY_PX, gt_path, iou, mean, short_side  # noqa: E402

_SPEC_08 = importlib.util.spec_from_file_location("score_08", V11 / "scripts/08_score_and_report.py")
_MOD_08 = importlib.util.module_from_spec(_SPEC_08)
_SPEC_08.loader.exec_module(_MOD_08)
score_binary_predictions = _MOD_08.score_binary_predictions

_SPEC_05 = importlib.util.spec_from_file_location("run_basalt_r1_05", REPO / "v8_local_vlm/scripts/05_run_basalt_r1.py")
_MOD_05 = importlib.util.module_from_spec(_SPEC_05)
_SPEC_05.loader.exec_module(_MOD_05)
load_exam_items = _MOD_05.load_exam_items

DEFAULT_WEIGHTS = Path(r"D:\GPU-Workspace\Models\panouav_yolo_track_b\runs\yolo11m_pano448\weights\best.pt")


def run_yolo_on_crops(model: YOLO, image_paths: list[Path], conf: float = 0.05) -> tuple[dict[str, list[dict[str, Any]]], float]:
    # Warmup once on first image so timing reflects steady-state GPU inference
    _ = model.predict(source=str(image_paths[0]), imgsz=448, conf=conf, device=0, verbose=False)
    preds: dict[str, list[dict[str, Any]]] = {}
    t0 = time.perf_counter()
    for p in image_paths:
        res = model.predict(source=str(p), imgsz=448, conf=conf, device=0, verbose=False)[0]
        dets = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            for b, c in zip(xyxy, confs):
                dets.append({"box": [float(v) for v in b], "conf": float(c)})
        dets.sort(key=lambda d: d["conf"], reverse=True)
        preds[str(p)] = dets
    ms_per_frame = (time.perf_counter() - t0) * 1000.0 / max(1, len(image_paths))
    return preds, ms_per_frame


def select_best_det(dets: list[dict[str, Any]], cand_box: list[float] | None, conf_thresh: float) -> tuple[dict[str, Any] | None, int]:
    kept = [d for d in dets if d["conf"] >= conf_thresh]
    if not kept:
        return None, 0
    if not cand_box:
        return kept[0], len(kept)
    overlaps = [d for d in kept if geo.box_iou(d["box"], cand_box) > 0.0]
    if overlaps:
        best = max(overlaps, key=lambda d: (geo.box_iou(d["box"], cand_box), d["conf"]))
        return best, len(overlaps)
    return kept[0], 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = ap.parse_args()

    out_dir = V11 / "results" / "bench40"
    manifest = json.loads((out_dir / "bench40_manifest.json").read_text(encoding="utf-8"))
    human_gt = json.loads((out_dir / "human_gt.json").read_text(encoding="utf-8"))
    d4_data = json.loads((out_dir / "track_d4_native_bbox.json").read_text(encoding="utf-8"))
    d4_by_id = {r["sample_id"]: r for r in d4_data["records"]}

    model = YOLO(str(args.weights))

    # Eval A: bench40 inference
    crop_paths = [Path(m["local_clean_path"]) for m in manifest]
    raw_dets, ms_per_frame = run_yolo_on_crops(model, crop_paths, conf=0.05)

    L = [
        "# 路线 B 实测报告：PanoUAV 448×448 专用 YOLO11m 检测器（零泄漏基准 bench40）",
        "",
        f"- 权重：`{args.weights}`",
        f"- `bench40` 稳态推理速度：**{ms_per_frame:.2f} ms/帧**（~{1000.0 / ms_per_frame:.0f} FPS，对比 Qwen4 `840 ms/帧`）",
        "",
        "## Eval A：YOLO11m 单模型在 `bench40` 客观质检表现（n_eval = 32）",
        "",
        "| conf 阈值 | IoU 阈值 | accuracy | defect_recall | false_alarm | F1 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]

    best_cfg = None
    best_acc = -1.0
    for conf_t in (0.15, 0.25, 0.35):
        for iou_t in (0.40, 0.50, 0.60, 0.70):
            preds: dict[str, bool] = {}
            for m in manifest:
                sid = m["sample_id"]
                dets = raw_dets[str(Path(m["local_clean_path"]))]
                cand = m.get("candidate_crop_box_448")
                best_d, _ = select_best_det(dets, cand, conf_t)
                if m["is_empty"]:
                    preds[sid] = best_d is None
                else:
                    preds[sid] = bool(best_d is not None and cand and geo.box_iou(best_d["box"], cand) >= iou_t)
            sc = score_binary_predictions(preds, human_gt)
            L.append(
                f"| {conf_t:.2f} | {iou_t:.2f} | {sc['accuracy']:.1%} | "
                f"{sc['defect_recall']:.1%} ({sc['tp_defect']}/{sc['tp_defect']+sc['fn_missed_defect']}) | "
                f"{sc['false_alarm_rate']:.1%} ({sc['fp_false_alarm']}/{sc['fp_false_alarm']+sc['tn_valid']}) | {sc['f1']:.3f} |"
            )
            if sc["accuracy"] > best_acc or (sc["accuracy"] == best_acc and sc["f1"] > (best_cfg or {}).get("f1", 0)):
                best_acc = sc["accuracy"]
                best_cfg = {"conf": conf_t, "iou": iou_t, "preds": preds, **sc}

    # Per-stratum breakdown at conf=0.25, iou=0.50
    sample_cats = {m["sample_id"]: m["category"] for m in manifest}
    preds_std: dict[str, bool] = {}
    for m in manifest:
        sid = m["sample_id"]
        dets = raw_dets[str(Path(m["local_clean_path"]))]
        cand = m.get("candidate_crop_box_448")
        best_d, _ = select_best_det(dets, cand, 0.25)
        preds_std[sid] = (best_d is None) if m["is_empty"] else bool(best_d is not None and cand and geo.box_iou(best_d["box"], cand) >= 0.50)
    sc_std = score_binary_predictions(preds_std, human_gt)

    L += [
        "",
        f"### 标准配置 (`conf=0.25, IoU=0.50`) 分层对比（总 accuracy = **{sc_std['accuracy']:.1%}**, recall = {sc_std['defect_recall']:.1%}, false_alarm = {sc_std['false_alarm_rate']:.1%}, F1 = {sc_std['f1']:.3f}）",
        "",
        "| category | YOLO11m (`0.25/0.50`) | Qwen4 D4 原生 (`T=0.50`) | Gemma 4 12B baseline |",
        "|---|---:|---:|---:|",
    ]
    d4_preds = {
        r["sample_id"]: (not r["found"] if r["is_empty"] else bool(r["found"] and r["iou_vs_cand"] >= 0.50))
        for r in d4_data["records"]
    }
    gem_ref = {"empty_frame": "40.0% (2/5)", "manual_clean": "80.0% (8/10)", "review_segment": "72.7% (8/11)", "seam_or_high_elev": "100.0% (6/6)"}
    for cat in sorted(set(sample_cats.values())):
        sub_gt = {sid: rec for sid, rec in human_gt.items() if sample_cats.get(sid) == cat}
        sy = score_binary_predictions(preds_std, sub_gt)
        sd4 = score_binary_predictions(d4_preds, sub_gt)
        L.append(
            f"| `{cat}` | {sy['accuracy']:.1%} ({sy['tp_defect']+sy['tn_valid']}/{sy['n_eval']}) | "
            f"{sd4['accuracy']:.1%} ({sd4['tp_defect']+sd4['tn_valid']}/{sd4['n_eval']}) | {gem_ref.get(cat, '-')} |"
        )

    # Eval B: v10-style triage on bench40 (replacing SAM 3 local_crop)
    L += [
        "",
        "## Eval B：`v10` 分流规则对比（用 YOLO11m 替代 `SAM 3 local_crop`）",
        "",
        "规则：空帧无检测放行、有检测送人工；非空帧无重叠/`IoU<0.30`/≥2重叠送人工，`IoU≥0.85` 放行（其余 `0.30≤IoU<0.85` 暂列自动替换放行）。",
        "",
        "| 分流方案 | 送人工比例 | 自动放行坏框率（对照 human_valid=False） | 缺陷抓到率 |",
        "|---|---:|---:|---:|",
        "| `SAM 3 full_erp`（v11 历史） | 96.9% (31/32) | 0.0% (0/1) | 20/20 |",
        "| `SAM 3 local_crop`（v11 历史） | 78.1% (25/32) | 28.6% (2/7) | 18/20 |",
    ]
    eval_ids = [sid for sid, rec in human_gt.items() if rec.get("human_valid") is not None]
    defects = [sid for sid in eval_ids if human_gt[sid]["human_valid"] is False]
    manifest_by_id = {m["sample_id"]: m for m in manifest}

    for conf_t in (0.20, 0.25, 0.35):
        rev_ids, auto_ids = [], []
        for sid in eval_ids:
            m = manifest_by_id[sid]
            dets = raw_dets[str(Path(m["local_clean_path"]))]
            cand = m.get("candidate_crop_box_448")
            best_d, n_ov = select_best_det(dets, cand, conf_t)
            if m["is_empty"]:
                dec = "PASS" if best_d is None else "REVIEW"
            else:
                if best_d is None or n_ov >= 2 or not cand:
                    dec = "REVIEW"
                else:
                    a = geo.box_iou(best_d["box"], cand)
                    dec = "REVIEW" if a < 0.30 else ("KEEP" if a >= 0.85 else "REPLACE")
            (rev_ids if dec == "REVIEW" else auto_ids).append(sid)
        auto_bad = sum(1 for sid in auto_ids if human_gt[sid]["human_valid"] is False)
        caught = sum(1 for sid in defects if sid in rev_ids)
        L.append(
            f"| `YOLO11m local_crop (conf={conf_t:.2f})` | {len(rev_ids)/len(eval_ids):.1%} ({len(rev_ids)}/{len(eval_ids)}) | "
            f"{(auto_bad/len(auto_ids) if auto_ids else 0.0):.1%} ({auto_bad}/{len(auto_ids)}) | {caught}/{len(defects)} |"
        )

    # Eval C: YOLO11m x Qwen4 dual-model QA & cascade
    L += [
        "",
        "## Eval C：`YOLO11m × Qwen4` 无偏双模联合质检（独立定位融合）",
        "",
        "| 融合策略 | n_eval | accuracy | defect_recall | false_alarm | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    fusion_rules = {}
    for name, fn in [
        ("联合严审（任一模型判缺陷/漏检即报缺陷，IoU≥0.50）", lambda y_ok, q_ok, d_y, d_q, empty: (y_ok and q_ok) if not empty else (y_ok and q_ok)),
        ("联合严审（IoU≥0.60）", None),
        ("强信号并集（任一模型检出无人机且 IoU≥0.50 即判有效，专救夜间微弱目标）", lambda y_ok, q_ok, d_y, d_q, empty: (y_ok and q_ok) if empty else (y_ok or q_ok)),
        ("双模一致放行 / 分歧送审（仅测各自一致时）", None),
    ]:
        if fn is None:
            continue
        preds_f: dict[str, bool] = {}
        for m in manifest:
            sid = m["sample_id"]
            dets = raw_dets[str(Path(m["local_clean_path"]))]
            cand = m.get("candidate_crop_box_448")
            best_d, _ = select_best_det(dets, cand, 0.25)
            qr = d4_by_id[sid]
            if m["is_empty"]:
                y_ok = best_d is None
                q_ok = not qr["found"]
            else:
                y_ok = bool(best_d is not None and cand and geo.box_iou(best_d["box"], cand) >= 0.50)
                q_ok = bool(qr["found"] and qr["iou_vs_cand"] >= 0.50)
            preds_f[sid] = fn(y_ok, q_ok, best_d, qr, bool(m["is_empty"]))
        sc_f = score_binary_predictions(preds_f, human_gt)
        fusion_rules[name] = sc_f
        L.append(
            f"| {name} | {sc_f['n_eval']} | {sc_f['accuracy']:.1%} | "
            f"{sc_f['defect_recall']:.1%} ({sc_f['tp_defect']}/{sc_f['tp_defect']+sc_f['fn_missed_defect']}) | "
            f"{sc_f['false_alarm_rate']:.1%} ({sc_f['fp_false_alarm']}/{sc_f['fp_false_alarm']+sc_f['tn_valid']}) | {sc_f['f1']:.3f} |"
        )

    # Also compute dual-model triage (REVIEW unless both YOLO11m & Qwen4 agree with candidate at IoU >= T)
    L += ["", "### 双模极严分流：仅当 `YOLO11m` 与 `Qwen4` 各自独立定位都认同原框（或空帧都判空）时才自动放行", "",
          "| 放行条件 | 送人工比例 | 自动放行坏框率 | 缺陷抓到率 |", "|---|---:|---:|---:|"]
    for th in (0.40, 0.50, 0.60):
        rev_ids, auto_ids = [], []
        for sid in eval_ids:
            m = manifest_by_id[sid]
            dets = raw_dets[str(Path(m["local_clean_path"]))]
            cand = m.get("candidate_crop_box_448")
            best_d, _ = select_best_det(dets, cand, 0.25)
            qr = d4_by_id[sid]
            if m["is_empty"]:
                both_ok = (best_d is None) and (not qr["found"])
            else:
                y_ok = bool(best_d is not None and cand and geo.box_iou(best_d["box"], cand) >= th)
                q_ok = bool(qr["found"] and qr["iou_vs_cand"] >= th)
                both_ok = y_ok and q_ok
            (auto_ids if both_ok else rev_ids).append(sid)
        auto_bad = sum(1 for sid in auto_ids if human_gt[sid]["human_valid"] is False)
        caught = sum(1 for sid in defects if sid in rev_ids)
        L.append(
            f"| 双模一致 `IoU ≥ {th:.2f}` | {len(rev_ids)/len(eval_ids):.1%} ({len(rev_ids)}/{len(eval_ids)}) | "
            f"{(auto_bad/len(auto_ids) if auto_ids else 0.0):.1%} ({auto_bad}/{len(auto_ids)}) | {caught}/{len(defects)} |"
        )

    # Eval D: Cross-domain check on v8 DUT Anti-UAV 40 non-tiny items
    all_v8 = load_exam_items()
    dut_items = [it for it in all_v8 if it["domain"] == "drone"]
    dut_tmp_dir = Path(r"D:\GPU-Workspace\Models\panouav_yolo_track_b\dut_eval_crops")
    dut_tmp_dir.mkdir(parents=True, exist_ok=True)
    dut_crop_info = []
    for it in dut_items:
        crop = geo.compute_square_crop(it["work_bbox"], it["img_w"], it["img_h"])
        out_p = dut_tmp_dir / f"{it['set']}_{it['image']}"
        if not out_p.is_file():
            im = render.load_image(it["img_path"])
            tile = im.crop(tuple(crop)).resize((448, 448), Image.Resampling.BICUBIC)
            tile.save(out_p, quality=92)
        dut_crop_info.append((it, crop, out_p))

    dut_dets, dut_ms = run_yolo_on_crops(model, [x[2] for x in dut_crop_info], conf=0.15)
    found_cnt = 0
    dut_ious = []
    for it, crop, out_p in dut_crop_info:
        dets = dut_dets[str(out_p)]
        if dets:
            found_cnt += 1
            best = dets[0]["box"]
            b100 = [v / 448.0 * 100.0 for v in best]
            px_box = geo.bbox_100_to_px(b100, crop, it["img_w"], it["img_h"])
            dut_ious.append(iou(px_box, it["gt_bbox"]))
        else:
            dut_ious.append(it["iou_input"])

    L += [
        "",
        "## Eval D：跨域泛化检查（`v8` DUT Anti-UAV 40 题，零 DUT 微调直测）",
        "",
        f"- 检出率（`conf≥0.15`）：**{found_cnt}/{len(dut_items)}（{found_cnt/len(dut_items):.1%}）**，速度 **{dut_ms:.2f} ms/帧**",
        f"- 均值 IoU（未检出回退原框）：**{mean(dut_ious):.4f}**（对比：INPUT `0.645`，Qwen4 原生 `0.866`，Claude `0.891`）",
        "",
    ]

    rep_md = out_dir / "track_b_yolo11m_report.md"
    rep_md.write_text("\n".join(L) + "\n", encoding="utf-8")
    (out_dir / "track_b_yolo11m_report.json").write_text(
        json.dumps(
            {
                "ms_per_frame_bench40": round(ms_per_frame, 2),
                "best_standalone_cfg": {k: v for k, v in best_cfg.items() if k != "preds"} if best_cfg else None,
                "std_cfg_025_050": sc_std,
                "fusion_rules": fusion_rules,
                "dut_cross_domain": {"found": found_cnt, "total": len(dut_items), "mean_iou": round(mean(dut_ious), 4)},
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("\n" + "\n".join(L), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
