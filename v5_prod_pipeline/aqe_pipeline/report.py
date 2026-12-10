"""Run summary: counts, VLM call/latency/token accounting, triage breakdown (no GT involved)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from . import store
from .triage import REASON_TEXT


def _pct(values, q):
    if not values:
        return None
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return round(s[k], 1)


def compute_stats(conn) -> dict:
    boxes = [dict(r) for r in conn.execute("SELECT * FROM boxes").fetchall()]
    calls = [dict(r) for r in conn.execute("SELECT * FROM vlm_calls").fetchall()]
    n_images = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    final = [b for b in boxes if b["state"] == "final"]
    vlm_final = [b for b in final if b["route"] == "vlm"]
    reasons = Counter()
    for b in final:
        for r in store.jl(b["review_reasons_json"], []):
            reasons[r] += 1
    l1 = Counter()
    for b in boxes:
        for f in store.jl(b["l1_flags_json"], []):
            l1[f] += 1
    lat = [c["latency_ms"] for c in calls if c["status"] == "done" and c["latency_ms"]]
    tok_in = sum((store.jl(c["usage_json"], {}) or {}).get("input_tokens") or 0 for c in calls if c["status"] == "done")
    tok_out = sum((store.jl(c["usage_json"], {}) or {}).get("output_tokens") or 0 for c in calls if c["status"] == "done")
    return {
        "images": n_images,
        "boxes_total": len(boxes),
        "boxes_by_mode": dict(Counter(b["mode"] for b in boxes)),
        "boxes_by_route": dict(Counter(b["route"] for b in boxes)),
        "boxes_by_state": dict(Counter(b["state"] for b in boxes)),
        "status": dict(Counter(b["status"] for b in final)),
        "needs_review": sum(1 for b in final if b["needs_review"]),
        "vlm_boxes_final": len(vlm_final),
        "vlm_auto_accepted": sum(1 for b in vlm_final if b["status"] == "auto_accepted"),
        "review_reasons": dict(reasons.most_common()),
        "l1_flags": dict(l1.most_common()),
        "guardrail_fallbacks": sum(1 for b in boxes if "guardrail_fallback" in (b["guardrail_note"] or "")),
        "vlm_calls": dict(Counter(f"{c['stage']}:{c['status']}" for c in calls)),
        "vlm_calls_retried": sum(1 for c in calls if (c["attempts"] or 0) > 1),
        "latency_ms_p50": _pct(lat, 0.5),
        "latency_ms_p90": _pct(lat, 0.9),
        "tokens_in": tok_in,
        "tokens_out": tok_out,
        "human_reviewed": sum(1 for b in boxes if b["human_verdict"]),
        "human_verdicts": dict(Counter(b["human_verdict"] for b in boxes if b["human_verdict"])),
    }


def write_report(conn, workdir: Path, provider_id: str = "") -> dict:
    out = workdir / "report"
    out.mkdir(parents=True, exist_ok=True)
    st = compute_stats(conn)
    st["provider"] = provider_id
    (out / "stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")

    cols = ["box_id", "label", "mode", "route", "state", "status", "needs_review", "review_reasons_json",
            "l1_flags_json", "orig_bbox_json", "s1_bbox_json", "r1_action", "r2_action", "final_bbox_json",
            "iou_with_ref", "area_ratio", "center_shift_px", "guardrail_note", "r1_confidence", "r2_confidence",
            "human_verdict", "human_note"]
    with (out / "boxes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in conn.execute("SELECT * FROM boxes ORDER BY box_id").fetchall():
            w.writerow({k: r[k] for k in cols})

    vf = st["vlm_boxes_final"]
    lines = [
        "# v5 流水线运行摘要（自动生成，不含 GT 评测）",
        "",
        f"- provider：`{provider_id}`",
        f"- 图片 {st['images']} 张；框任务 {st['boxes_total']} 个（{st['boxes_by_mode']}）；路由 {st['boxes_by_route']}",
        f"- 状态：{st['boxes_by_state']}",
        f"- VLM 精修/零框完成 {vf} 个，其中无分流信号自动通过 **{st['vlm_auto_accepted']}**，"
        f"进入人工队列（含随机抽检）**{st['needs_review']}** 个（含 P0 等非 VLM 项）",
        f"- 几何护栏回退：{st['guardrail_fallbacks']}；VLM 调用：{st['vlm_calls']}；重试过的调用：{st['vlm_calls_retried']}",
        f"- 延迟 p50/p90：{st['latency_ms_p50']} / {st['latency_ms_p90']} ms；tokens in/out：{st['tokens_in']} / {st['tokens_out']}",
        f"- 人工已验收：{st['human_reviewed']}（{st['human_verdicts']}）",
        "",
        "## 分流原因分布",
        "",
        "| 原因 | 次数 |",
        "|---|---:|",
    ]
    for k, v in st["review_reasons"].items():
        lines.append(f"| {REASON_TEXT.get(k, k)} (`{k}`) | {v} |")
    lines += ["", "## L1 规则标签", "", "| 标签 | 次数 |", "|---|---:|"]
    for k, v in st["l1_flags"].items():
        lines.append(f"| `{k}` | {v} |")
    lines += ["", "> 自动通过只表示没有触发 GT-free 分流信号，不等于已验证准确；准确率需在有 GT 的样本或人工抽检上另行评估。", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return st
