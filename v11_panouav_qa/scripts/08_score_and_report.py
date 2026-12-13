"""Score bench40 arms (SAM 3, local Ollama, strong VLM client, and Cascade) against human_gt.json."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from panouav_qa.store import QAStore


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test p-value for discordant pairs ``b`` and ``c``."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def score_binary_predictions(
    preds: dict[str, bool],
    human_gt: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate binary ``is_valid`` predictions against ``human_gt`` (excluding unrecognizable)."""
    tp = fp = tn = fn = 0
    unrec = 0
    missing = 0
    # Positive class = DEFECTIVE (human_valid == False, pred_valid == False)
    for sid, gt_rec in human_gt.items():
        hv = gt_rec.get("human_valid")
        if hv is None:
            unrec += 1
            continue
        if sid not in preds:
            missing += 1
            continue
        gt_defect = not bool(hv)
        pred_defect = not bool(preds[sid])
        if gt_defect and pred_defect:
            tp += 1
        elif (not gt_defect) and pred_defect:
            fp += 1
        elif (not gt_defect) and (not pred_defect):
            tn += 1
        else:
            fn += 1

    n_eval = tp + fp + tn + fn
    acc = (tp + tn) / n_eval if n_eval else 0.0
    defect_recall = tp / (tp + fn) if (tp + fn) else 0.0
    false_alarm = fp / (fp + tn) if (fp + tn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * prec * defect_recall / (prec + defect_recall)) if (prec + defect_recall) else 0.0
    return {
        "n_eval": n_eval,
        "n_unrecognizable": unrec,
        "n_missing": missing,
        "tp_defect": tp,
        "fp_false_alarm": fp,
        "tn_valid": tn,
        "fn_missed_defect": fn,
        "accuracy": round(acc, 4),
        "defect_recall": round(defect_recall, 4),
        "false_alarm_rate": round(false_alarm, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
    }


def score_sam3_and_cascade(
    sam3_samples: dict[str, dict[str, Any]],
    human_gt: dict[str, dict[str, Any]],
    vlm_preds: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Score standalone SAM 3 triage and SAM 3 -> VLM Cascade against ``human_gt``."""
    eval_ids = [sid for sid, rec in human_gt.items() if rec.get("human_valid") is not None and sid in sam3_samples]
    n = len(eval_ids)
    sam_review = [sid for sid in eval_ids if sam3_samples[sid]["decision"] == "REVIEW"]
    sam_auto = [sid for sid in eval_ids if sam3_samples[sid]["decision"] != "REVIEW"]
    defects = [sid for sid in eval_ids if human_gt[sid]["human_valid"] is False]

    sam_auto_bad = [sid for sid in sam_auto if human_gt[sid]["human_valid"] is False]
    sam_caught = [sid for sid in defects if sid in sam_review]

    out: dict[str, Any] = {
        "n_eval": n,
        "sam3_review_count": len(sam_review),
        "sam3_review_rate": round(len(sam_review) / n, 4) if n else 0.0,
        "sam3_auto_count": len(sam_auto),
        "sam3_auto_bad_count": len(sam_auto_bad),
        "sam3_auto_bad_rate": round(len(sam_auto_bad) / len(sam_auto), 4) if sam_auto else 0.0,
        "sam3_defect_catch": f"{len(sam_caught)}/{len(defects)}",
    }

    if vlm_preds is not None:
        cas_review: list[str] = []
        cas_auto: list[str] = []
        for sid in eval_ids:
            if sam3_samples[sid]["decision"] == "REVIEW":
                cas_review.append(sid)
            elif sid in vlm_preds and not vlm_preds[sid]:
                cas_review.append(sid)
            else:
                cas_auto.append(sid)
        cas_auto_bad = [sid for sid in cas_auto if human_gt[sid]["human_valid"] is False]
        cas_caught = [sid for sid in defects if sid in cas_review]
        out["cascade"] = {
            "review_count": len(cas_review),
            "review_rate": round(len(cas_review) / n, 4) if n else 0.0,
            "auto_count": len(cas_auto),
            "auto_bad_count": len(cas_auto_bad),
            "auto_bad_rate": round(len(cas_auto_bad) / len(cas_auto), 4) if cas_auto else 0.0,
            "defect_catch": f"{len(cas_caught)}/{len(defects)}",
        }
    return out


def build_report_markdown(
    samples: list[dict[str, Any]],
    verdicts: list[dict[str, Any]],
    human_gt: dict[str, dict[str, Any]],
    sam3_payload: dict[str, Any] | None,
) -> str:
    cat_counts = Counter(s["category"] for s in samples)
    seq_count = len({s["sequence"] for s in samples})
    lines: list[str] = [
        "# v11 报告：PanoUAV-AntiUAV-V1 真实漂移基准评测（SAM 3 + 本地 Gemma 4 + PVR/CTM/GTS）",
        "",
        f"- 总样本：**{len(samples)} 帧**，覆盖 **{seq_count} 条**不同实拍全景序列",
        f"- 分层构成：{dict(cat_counts)}",
        f"- 人工真值完成度：**{len(human_gt)} / {len(samples)}**",
        "",
    ]

    if human_gt:
        gt_counts = Counter(r["label"] for r in human_gt.values())
        lines.append("## 1. 人工盲审真值分布")
        lines.append("")
        lines.append(f"- 分布：{dict(gt_counts)}")
        lines.append("")

    # Group VLM verdicts by (provider, model, variant)
    grouped: dict[tuple[str, str, str], dict[str, bool]] = {}
    for v in verdicts:
        grouped.setdefault((v["provider"], v["model"], v["variant"]), {})[v["sample_id"]] = bool(v["is_valid"])

    if human_gt and grouped:
        lines.append("## 2. VLM 质检对比（对照人工真值，正类 = 检出缺陷）")
        lines.append("")
        lines.append("| provider | model | variant | n_eval | accuracy | defect_recall | false_alarm | F1 |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        metrics_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        for key, preds in sorted(grouped.items()):
            m = score_binary_predictions(preds, human_gt)
            metrics_by_key[key] = m
            lines.append(
                f"| `{key[0]}` | `{key[1]}` | `{key[2]}` | {m['n_eval']} | "
                f"{m['accuracy']:.1%} | {m['defect_recall']:.1%} ({m['tp_defect']}/{m['tp_defect']+m['fn_missed_defect']}) | "
                f"{m['false_alarm_rate']:.1%} ({m['fp_false_alarm']}/{m['fp_false_alarm']+m['tn_valid']}) | {m['f1']:.3f} |"
            )
        lines.append("")

        # Paired McNemar baseline vs pvr_ctm_gts per (provider, model)
        models = sorted({(k[0], k[1]) for k in grouped})
        mc_lines: list[str] = []
        for prov, mod in models:
            b_preds = grouped.get((prov, mod, "baseline"))
            p_preds = grouped.get((prov, mod, "pvr_ctm_gts"))
            if not b_preds or not p_preds:
                continue
            b_only = 0
            p_only = 0
            for sid, gt_rec in human_gt.items():
                hv = gt_rec.get("human_valid")
                if hv is None or sid not in b_preds or sid not in p_preds:
                    continue
                b_ok = (b_preds[sid] == bool(hv))
                p_ok = (p_preds[sid] == bool(hv))
                if b_ok and not p_ok:
                    b_only += 1
                elif p_ok and not b_ok:
                    p_only += 1
            pval = mcnemar_exact_p(b_only, p_only)
            mc_lines.append(
                f"- `{prov}/{mod}` (`baseline` vs `pvr_ctm_gts`): "
                f"pvr_better={p_only}, baseline_better={b_only}, exact McNemar p={pval:.4f}"
            )
        if mc_lines:
            lines.append("### 配对 McNemar 检验")
            lines.extend(mc_lines)
            lines.append("")

        # Per-stratum accuracy breakdown
        sample_map = {s["sample_id"]: s for s in samples}
        lines.append("### 按样本分层拆分（accuracy）")
        lines.append("")
        lines.append("| provider/model | variant | " + " | ".join(sorted(cat_counts)) + " |")
        lines.append("|---|---|" + "|".join(["---:"] * len(cat_counts)) + "|")
        for key, preds in sorted(grouped.items()):
            cells = []
            for cat in sorted(cat_counts):
                sub_gt = {
                    sid: rec
                    for sid, rec in human_gt.items()
                    if sample_map.get(sid, {}).get("category") == cat
                }
                sm = score_binary_predictions(preds, sub_gt)
                cells.append(f"{sm['accuracy']:.1%} ({sm['tp_defect']+sm['tn_valid']}/{sm['n_eval']})" if sm["n_eval"] else "-")
            lines.append(f"| `{key[0]}/{key[1]}` | `{key[2]}` | " + " | ".join(cells) + " |")
        lines.append("")

    if human_gt and grouped:
        pvr_arms = [(k, grouped[k]) for k in sorted(grouped) if k[2] == "pvr_ctm_gts"]
        if sam3_payload:
            lines.append("## 3. SAM 3 (`v5 --geometry sam3`) 与级联分流结果")
            lines.append("")
            for mode_name in ("full_erp", "local_crop"):
                block = sam3_payload.get(mode_name)
                if not block:
                    continue
                sc_base = score_sam3_and_cascade(block["samples"], human_gt, None)
                lines.append(f"### 模式：`{mode_name}`")
                lines.append(
                    f"- 单跑 `v5 --geometry sam3`：送人工 **{sc_base['sam3_review_rate']:.1%}** "
                    f"({sc_base['sam3_review_count']}/{sc_base['n_eval']})，自动通过里坏框 **{sc_base['sam3_auto_bad_rate']:.1%}** "
                    f"({sc_base['sam3_auto_bad_count']}/{sc_base['sam3_auto_count']})，缺陷抓到率 **{sc_base['sam3_defect_catch']}**"
                )
                for key, preds in pvr_arms:
                    sc_cas = score_sam3_and_cascade(block["samples"], human_gt, preds)
                    c = sc_cas["cascade"]
                    lines.append(
                        f"- 级联 `SAM 3 → {key[0]}/{key[1]} (PVR+CTM+GTS)`：总送人工 **{c['review_rate']:.1%}** "
                        f"({c['review_count']}/{sc_cas['n_eval']})，自动通过里坏框 **{c['auto_bad_rate']:.1%}** "
                        f"({c['auto_bad_count']}/{c['auto_count']})，缺陷抓到率 **{c['defect_catch']}**"
                    )
                lines.append("")
        else:
            lines.append("## 3. SAM 3 (`v5 --geometry sam3`) 与级联分流结果")
            lines.append("")
            lines.append("- 待运行：`sam3_results.json` 尚未生成（`facebook/sam3` 3.44 GB 权重拉取受限于代理单流速率）。")
            lines.append("")

        # Section 4: Pre-registered Pass/Fail Checklist
        lines.append("## 4. 预注册判定核对（对照 `PREREG.md`）")
        lines.append("")
        for prov, mod in sorted({(k[0], k[1]) for k in grouped}):
            bm = metrics_by_key.get((prov, mod, "baseline"))
            pm = metrics_by_key.get((prov, mod, "pvr_ctm_gts"))
            if not bm or not pm:
                continue
            c1_ok = (pm["defect_recall"] > bm["defect_recall"]) and (pm["false_alarm_rate"] <= 0.15)
            lines.append(
                f"- **判定 1（`{prov}/{mod}`：`pvr_ctm_gts` vs `baseline`）**："
                f"缺陷召回 `{bm['defect_recall']:.1%} → {pm['defect_recall']:.1%}`，误报率 `{pm['false_alarm_rate']:.1%}`（要求 ≤ 15%）"
                f" → **{'PASS' if c1_ok else 'FAIL'}**"
            )
            if prov == "ollama":
                c2_ok = (pm["accuracy"] >= 0.75) and (pm["accuracy"] > bm["accuracy"])
                lines.append(
                    f"- **判定 2（本地 `{mod}` 可用性）**："
                    f"准确率 `{bm['accuracy']:.1%} → {pm['accuracy']:.1%}`（要求 ≥ 75% 且高于 baseline）"
                    f" → **{'PASS' if c2_ok else 'FAIL'}**"
                )
        full_block = sam3_payload.get("full_erp") if sam3_payload else None
        if full_block:
            sc_base = score_sam3_and_cascade(full_block["samples"], human_gt, None)
            for key, preds in pvr_arms:
                sc_cas = score_sam3_and_cascade(full_block["samples"], human_gt, preds)
                c = sc_cas["cascade"]
                c3_ok = c["auto_bad_rate"] < sc_base["sam3_auto_bad_rate"]
                lines.append(
                    f"- **判定 3（级联 `SAM 3 full_erp → {key[0]}/{key[1]}`）**："
                    f"自动通过坏框率 `{sc_base['sam3_auto_bad_rate']:.1%} → {c['auto_bad_rate']:.1%}`（总送审 `{c['review_rate']:.1%}`）"
                    f" → **{'PASS' if c3_ok else 'FAIL'}**"
                )
        else:
            lines.append("- **判定 3（级联 `SAM 3 → PVR+CTM+GTS`）**：待 `sam3_results.json` 生成后判定。")
        lines.append("")

        # Section 5: Disagreement & Failure Anatomy
        lines.append("## 5. 分歧与失效案例解剖")
        lines.append("")
        ollama_base = next((grouped[k] for k in sorted(grouped) if k[0] == "ollama" and k[2] == "baseline"), {})
        ollama_pvr = next((grouped[k] for k in sorted(grouped) if k[0] == "ollama" and k[2] == "pvr_ctm_gts"), {})
        client_base = next((grouped[k] for k in sorted(grouped) if k[0] == "local_client" and k[2] == "baseline"), {})
        client_pvr = next((grouped[k] for k in sorted(grouped) if k[0] == "local_client" and k[2] == "pvr_ctm_gts"), {})
        sam_full = ((sam3_payload or {}).get("full_erp") or {}).get("samples", {})

        anatomy_rows: list[str] = []
        for s in samples:
            sid = s["sample_id"]
            gt_rec = human_gt.get(sid)
            if not gt_rec or gt_rec.get("human_valid") is None:
                continue
            hv = bool(gt_rec["human_valid"])
            sam_dec = sam_full.get(sid, {}).get("decision", "-")
            ob = ollama_base.get(sid)
            op = ollama_pvr.get(sid)
            cb = client_base.get(sid)
            cp = client_pvr.get(sid)
            sam_auto_err = sam_full and sam_dec != "REVIEW" and not hv
            any_err = (op is not None and op != hv) or (cp is not None and cp != hv) or (cb is not None and cb != hv) or sam_auto_err
            if any_err:
                note = gt_rec.get("note") or "-"
                anatomy_rows.append(
                    f"| `{sid}` | `{s['category']}` | `{gt_rec['label']}` | `{sam_dec}` | "
                    f"{'-' if ob is None else ob} / {'-' if op is None else op} | "
                    f"{'-' if cb is None else cb} / {'-' if cp is None else cp} | {note} |"
                )

        if anatomy_rows:
            lines.append("| sample_id | category | human_gt | SAM3_full | Gemma4 (base/pvr) | Client (base/pvr) | human_note |")
            lines.append("|---|---|---|---|---|---|---|")
            lines.extend(anatomy_rows[:30])
            lines.append("")

    if not human_gt:
        lines.append("## 状态提示")
        lines.append("")
        lines.append("`human_gt.json` 尚未完成。当前已入库模型作答数：")
        for key, preds in sorted(grouped.items()):
            lines.append(f"- `{key[0]}/{key[1]}` `{key[2]}`: {len(preds)} 条")
        if sam3_payload:
            lines.append("- `sam3_results.json`: 已生成")
        lines.append("")

    return "\n".join(lines) + "\n"


def export_eval_csv(
    samples: list[dict[str, Any]],
    verdicts: list[dict[str, Any]],
    human_gt: dict[str, dict[str, Any]],
    sam3_payload: dict[str, Any] | None,
    out_csv: Path,
) -> None:
    """Export auditable per-sample CSV (numeric/categorical only, no images)."""
    grouped: dict[tuple[str, str, str], dict[str, bool]] = {}
    for v in verdicts:
        grouped.setdefault((v["provider"], v["model"], v["variant"]), {})[v["sample_id"]] = bool(v["is_valid"])

    ollama_base = next((grouped[k] for k in sorted(grouped) if k[0] == "ollama" and k[2] == "baseline"), {})
    ollama_pvr = next((grouped[k] for k in sorted(grouped) if k[0] == "ollama" and k[2] == "pvr_ctm_gts"), {})
    client_base = next((grouped[k] for k in sorted(grouped) if k[0] == "local_client" and k[2] == "baseline"), {})
    client_pvr = next((grouped[k] for k in sorted(grouped) if k[0] == "local_client" and k[2] == "pvr_ctm_gts"), {})
    sam_full = ((sam3_payload or {}).get("full_erp") or {}).get("samples", {})
    sam_crop = ((sam3_payload or {}).get("local_crop") or {}).get("samples", {})

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "sample_id", "sequence", "frame_index", "category", "is_manual", "is_empty",
        "tracker_score", "next_anchor_iou", "elevation_deg", "is_seam_crossing", "projection_used",
        "human_label", "human_valid", "human_note",
        "sam3_full_decision", "sam3_crop_decision",
        "gemma4_baseline_valid", "gemma4_pvr_valid",
        "client_baseline_valid", "client_pvr_valid",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for s in samples:
            sid = s["sample_id"]
            gt_rec = human_gt.get(sid, {})
            writer.writerow(
                {
                    "sample_id": sid,
                    "sequence": s["sequence"],
                    "frame_index": s["frame_index"],
                    "category": s["category"],
                    "is_manual": s["is_manual"],
                    "is_empty": s["is_empty"],
                    "tracker_score": s["tracker_score"],
                    "next_anchor_iou": s["next_anchor_iou"],
                    "elevation_deg": s["elevation_deg"],
                    "is_seam_crossing": s["is_seam_crossing"],
                    "projection_used": s["projection_used"],
                    "human_label": gt_rec.get("label"),
                    "human_valid": gt_rec.get("human_valid"),
                    "human_note": gt_rec.get("note", ""),
                    "sam3_full_decision": sam_full.get(sid, {}).get("decision"),
                    "sam3_crop_decision": sam_crop.get(sid, {}).get("decision"),
                    "gemma4_baseline_valid": ollama_base.get(sid),
                    "gemma4_pvr_valid": ollama_pvr.get(sid),
                    "client_baseline_valid": client_base.get(sid),
                    "client_pvr_valid": client_pvr.get(sid),
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Score bench40 results against human_gt.json.")
    parser.add_argument("--write-report", action="store_true", help="Write final v11_panouav_qa/REPORT.md when GT is complete.")
    args = parser.parse_args()

    out_dir = MODULE_ROOT / "results" / "bench40"
    store = QAStore(out_dir / "bench40.sqlite")
    try:
        samples = store.list_samples()
        verdicts = store.list_verdicts()
    finally:
        store.close()

    gt_path = out_dir / "human_gt.json"
    human_gt = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.exists() else {}

    sam3_path = out_dir / "sam3_results.json"
    sam3_payload = json.loads(sam3_path.read_text(encoding="utf-8")) if sam3_path.exists() else None

    md = build_report_markdown(samples, verdicts, human_gt, sam3_payload)
    interim_path = out_dir / "interim_summary.md"
    interim_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"Wrote {interim_path}")

    if args.write_report:
        if len(human_gt) < len(samples) or len(samples) == 0:
            print(
                f"[WARN] human_gt.json incomplete ({len(human_gt)}/{len(samples)}); skipping final REPORT.md.",
                file=sys.stderr,
            )
            return 1
        csv_path = MODULE_ROOT / "results" / "bench40_eval.csv"
        export_eval_csv(samples, verdicts, human_gt, sam3_payload, csv_path)
        print(f"Wrote {csv_path}")
        rep_path = MODULE_ROOT / "REPORT.md"
        rep_path.write_text(md, encoding="utf-8")
        print(f"Wrote final {rep_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
