"""Ingest blind VLM QA verdicts into SQLite and generate objective Markdown reports."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from panouav_qa.store import QAStore


def _parse_verdicts_payload(payload: Any) -> list[tuple[str, dict[str, Any]]]:
    if isinstance(payload, list):
        out: list[tuple[str, dict[str, Any]]] = []
        for row in payload:
            sid = str(row["sample_id"])
            out.append((sid, row))
        return out
    if isinstance(payload, dict):
        if "results" in payload and isinstance(payload["results"], list):
            return _parse_verdicts_payload(payload["results"])
        return [(str(k), v) for k, v in payload.items() if isinstance(v, dict)]
    raise ValueError("Unsupported verdicts JSON structure")


def generate_report(store: QAStore, out_md: Path) -> str:
    samples = store.list_samples()
    verdicts = store.list_verdicts()

    cat_counts = Counter(s["category"] for s in samples)
    proj_counts = Counter(s["projection_used"] for s in samples)
    flag_counts: Counter[str] = Counter()
    for s in samples:
        for fl in json.loads(s["motion_flags_json"]):
            flag_counts[fl] += 1

    lines: list[str] = [
        "# v11 PanoUAV-AntiUAV-V1 标注质检评测快照",
        "",
        f"- 总样本数：**{len(samples)}**",
        f"- 分层分布：{dict(cat_counts)}",
        f"- 局部视图投影：{dict(proj_counts)}",
        f"- GTS/规则触发频次（盲审外隔离统计）：{dict(flag_counts)}",
        "",
        "## 样本明细（不含盲审外置答案）",
        "",
        "| sample_id | category | manual | empty | score | next_iou | el_deg | proj | flags |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for s in samples:
        flags = ", ".join(json.loads(s["motion_flags_json"])) or "-"
        score_s = f"{s['tracker_score']:.3f}" if s["tracker_score"] is not None else "-"
        iou_s = f"{s['next_anchor_iou']:.3f}" if s["next_anchor_iou"] is not None else "-"
        el_s = f"{s['elevation_deg']:+.1f}" if s["elevation_deg"] is not None else "-"
        lines.append(
            f"| `{s['sample_id']}` | `{s['category']}` | {s['is_manual']} | {s['is_empty']} | "
            f"{score_s} | {iou_s} | {el_s} | `{s['projection_used']}` | {flags} |"
        )

    lines.append("")
    if not verdicts:
        lines.append("## VLM 盲审结果")
        lines.append("")
        lines.append("尚无入库 VLM 判定记录。请先按 `results/queue/blind_queue_*.json` 完成盲审并使用 `--import-results` 导入。")
    else:
        by_variant: dict[str, list[dict[str, Any]]] = {}
        for v in verdicts:
            by_variant.setdefault(v["variant"], []).append(v)

        sample_map = {s["sample_id"]: s for s in samples}
        lines.append("## VLM 盲审汇总（按策略变体）")
        lines.append("")
        lines.append("| variant | count | recognized | flagged_invalid | defect_types |")
        lines.append("|---|---:|---:|---:|---|")
        for variant, rows in sorted(by_variant.items()):
            rec = sum(1 for r in rows if r["recognized"])
            inv = sum(1 for r in rows if not r["is_valid"])
            dtypes = dict(Counter(r["defect_type"] for r in rows))
            lines.append(f"| `{variant}` | {len(rows)} | {rec}/{len(rows)} | {inv}/{len(rows)} | `{dtypes}` |")

        lines.append("")
        lines.append("### 按样本分层统计（is_valid=False 比例）")
        lines.append("")
        lines.append("| variant | category | total | flagged_invalid | rate |")
        lines.append("|---|---|---:|---:|---:|")
        for variant, rows in sorted(by_variant.items()):
            per_cat: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                cat = sample_map.get(r["sample_id"], {}).get("category", "unknown")
                per_cat.setdefault(cat, []).append(r)
            for cat, crows in sorted(per_cat.items()):
                inv = sum(1 for r in crows if not r["is_valid"])
                rate = inv / max(1, len(crows))
                lines.append(f"| `{variant}` | `{cat}` | {len(crows)} | {inv} | {rate:.1%} |")

        if "baseline" in by_variant and "pvr_ctm_gts" in by_variant:
            base_map = {r["sample_id"]: r for r in by_variant["baseline"]}
            prop_map = {r["sample_id"]: r for r in by_variant["pvr_ctm_gts"]}
            common = sorted(set(base_map) & set(prop_map))
            disagree = [
                sid for sid in common if base_map[sid]["is_valid"] != prop_map[sid]["is_valid"]
            ]
            lines.append("")
            lines.append(f"### Baseline vs PVR+CTM+GTS 分歧样本（{len(disagree)} / {len(common)}）")
            lines.append("")
            if disagree:
                lines.append("| sample_id | category | baseline | pvr_ctm_gts |")
                lines.append("|---|---|---|---|")
                for sid in disagree:
                    cat = sample_map.get(sid, {}).get("category", "unknown")
                    b = base_map[sid]
                    p = prop_map[sid]
                    lines.append(
                        f"| `{sid}` | `{cat}` | valid={bool(b['is_valid'])} ({b['defect_type']}) | "
                        f"valid={bool(p['is_valid'])} ({p['defect_type']}) |"
                    )
            else:
                lines.append("双组在共同样本上的 `is_valid` 判定完全一致。")

    text = "\n".join(lines) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(text, encoding="utf-8")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description="Import VLM QA verdicts and generate objective Markdown report.")
    parser.add_argument(
        "--db",
        type=Path,
        default=MODULE_ROOT / "results" / "panouav_qa.sqlite",
        help="Path to SQLite database.",
    )
    parser.add_argument("--import-results", type=Path, help="Path to JSON file containing blind VLM verdicts.")
    parser.add_argument(
        "--variant",
        default="pvr_ctm_gts",
        help="Variant label (e.g. baseline, pvr_ctm_gts).",
    )
    parser.add_argument("--provider", default="local_client", help="Provider name.")
    parser.add_argument("--model", default="manual_client", help="Model name.")
    parser.add_argument("--report", action="store_true", help="Write Markdown summary report.")
    args = parser.parse_args()

    results_dir = args.db.parent
    store = QAStore(args.db)
    try:
        if args.import_results:
            payload = json.loads(args.import_results.read_text(encoding="utf-8"))
            pairs = _parse_verdicts_payload(payload)
            ingested = 0
            for sid, obj in pairs:
                store.upsert_verdict(
                    sample_id=sid,
                    variant=args.variant,
                    provider=args.provider,
                    model=args.model,
                    verdict=obj,
                )
                ingested += 1
            print(f"Ingested {ingested} verdicts for variant={args.variant} into {store.db_path}")

        if args.report or not args.import_results:
            out_md = results_dir / "panouav_qa_report.md"
            text = generate_report(store, out_md)
            print(text)
            print(f"Wrote report to {out_md}")
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
