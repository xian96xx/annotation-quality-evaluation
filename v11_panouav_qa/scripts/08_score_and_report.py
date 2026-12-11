"""Score bench40 arms (SAM 3, local Ollama, strong VLM client, and Cascade) against human_gt.json."""

from __future__ import annotations

import argparse
from collections import Counter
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

    if sam3_payload and human_gt:
        lines.append("## 3. SAM 3 (`v5 --geometry sam3`) 与级联分流结果")
        lines.append("")
        # Pick best available pvr_ctm_gts preds (prefer local_client if present, else ollama)
        vlm_for_cascade = None
        for key in sorted(grouped):
            if key[2] == "pvr_ctm_gts":
                vlm_for_cascade = grouped[key]
                if key[0] == "local_client":
                    break

        for mode_name in ("full_erp", "local_crop"):
            block = sam3_payload.get(mode_name)
            if not block:
                continue
            sc = score_sam3_and_cascade(block["samples"], human_gt, vlm_for_cascade)
            lines.append(f"### 模式：`{mode_name}`")
            lines.append(
                f"- 单跑 `v5 --geometry sam3`：送人工 **{sc['sam3_review_rate']:.1%}** "
                f"({sc['sam3_review_count']}/{sc['n_eval']})，自动通过里坏框 **{sc['sam3_auto_bad_rate']:.1%}** "
                f"({sc['sam3_auto_bad_count']}/{sc['sam3_auto_count']})，缺陷抓到率 **{sc['sam3_defect_catch']}**"
            )
            if "cascade" in sc:
                c = sc["cascade"]
                lines.append(
                    f"- 级联 `SAM 3 → PVR+CTM+GTS`：总送人工 **{c['review_rate']:.1%}** "
                    f"({c['review_count']}/{sc['n_eval']})，自动通过里坏框 **{c['auto_bad_rate']:.1%}** "
                    f"({c['auto_bad_count']}/{c['auto_count']})，缺陷抓到率 **{c['defect_catch']}**"
                )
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
        rep_path = MODULE_ROOT / "REPORT.md"
        rep_path.write_text(md, encoding="utf-8")
        print(f"Wrote final {rep_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
