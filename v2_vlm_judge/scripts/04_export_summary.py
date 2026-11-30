"""Export a strictly factual, pure-count Markdown summary from review_log.sqlite.

Never fabricates human ground truth or unverified accuracy/recall numbers.
Automatically surfaces Full Frame vs Crop+Context divergences, v1 vs VLM blind-spot
candidates, human-review consistency conflicts, and ready-to-paste count tables.
"""

import argparse
import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

V2_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = V2_ROOT / "results" / "review_log.sqlite"
DEFAULT_OUT = V2_ROOT / "results" / "summary_snapshot.md"


def _expected_vlm_err(human_verdict: str, run: dict | None) -> str:
    if not run:
        return "未运行"
    if run.get("parse_failed"):
        return "解析失败"
    if not human_verdict:
        return ""
    hv = human_verdict == "合格"
    vv = bool(run.get("is_valid"))
    if hv == vv:
        return "一致"
    return "漏报FN" if (not hv and vv) else "误报FP"


def _has_conflict(row: dict, vf: dict | None, vc: dict | None) -> list[str]:
    issues = []
    hv = (row.get("human_verdict") or "").strip()
    hd = (row.get("human_defect_type") or "").strip()
    if not hv:
        return issues
    if hv == "合格" and hd and hd != "无缺陷":
        issues.append(f"终审合格但缺陷={hd}")
    if hv == "不合格" and hd == "无缺陷":
        issues.append("终审不合格但缺陷=无缺陷")
    ef = (row.get("vlm_full_error") or "").strip()
    ec = (row.get("vlm_crop_error") or "").strip()
    exp_f = _expected_vlm_err(hv, vf)
    exp_c = _expected_vlm_err(hv, vc)
    if ef and exp_f and ef != exp_f:
        issues.append(f"Full误差填'{ef}'(应为'{exp_f}')")
    if ec and exp_c and ec != exp_c:
        issues.append(f"Crop误差填'{ec}'(应为'{exp_c}')")
    return issues


def _box_dims(boxes_json: str) -> tuple[float, float] | None:
    try:
        items = json.loads(boxes_json or "[]")
        if items and "bbox" in items[0]:
            x1, y1, x2, y2 = items[0]["bbox"]
            return max(0.0, x2 - x1), max(0.0, y2 - y1)
    except Exception:
        pass
    return None


def _size_bucket(dims: tuple[float, float] | None) -> str:
    if dims is None:
        return "未知"
    short_side = min(dims)
    if short_side < 80:
        return "极小目标 (短边<80px)"
    if short_side < 140:
        return "中小目标 (80~140px)"
    return "常规目标 (短边≥140px)"


def build_summary_markdown(db_path: Path) -> str:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        frames = [dict(r) for r in conn.execute("SELECT * FROM frames ORDER BY frame_id").fetchall()]
        vlm_rows = conn.execute(
            """
            SELECT v.* FROM vlm_runs v
            INNER JOIN (
                SELECT frame_id, mode, MAX(id) AS max_id
                FROM vlm_runs
                GROUP BY frame_id, mode
            ) latest ON v.id = latest.max_id
            """
        ).fetchall()
    finally:
        conn.close()

    vlm_map = {(r["frame_id"], r["mode"]): dict(r) for r in vlm_rows}
    total = len(frames)
    reviewed_rows = [f for f in frames if (f.get("human_verdict") or "").strip()]
    reviewed = len(reviewed_rows)
    v1_alert = sum(1 for f in frames if f["v1_rule_alert"])
    v1_clean = total - v1_alert

    seq_counts = Counter(f.get("sequence") or "unknown" for f in frames)
    size_counts = Counter(_size_bucket(_box_dims(f.get("boxes_json", ""))) for f in frames)

    full_runs = [vlm_map[(f["frame_id"], "full_frame")] for f in frames if (f["frame_id"], "full_frame") in vlm_map]
    crop_runs = [vlm_map[(f["frame_id"], "crop_context")] for f in frames if (f["frame_id"], "crop_context") in vlm_map]

    def run_summary(runs: list[dict]) -> dict:
        return {
            "count": len(runs),
            "parse_failed": sum(1 for r in runs if r["parse_failed"]),
            "valid": sum(1 for r in runs if not r["parse_failed"] and r["is_valid"] == 1),
            "invalid": sum(1 for r in runs if not r["parse_failed"] and r["is_valid"] == 0),
            "defects": Counter(r["defect_type"] for r in runs if not r["parse_failed"]),
            "conf": Counter(r["confidence"] for r in runs if not r["parse_failed"]),
            "models": sorted({r["model"] for r in runs}),
        }

    fs = run_summary(full_runs)
    cs = run_summary(crop_runs)

    # Objective divergences: Full vs Crop (separated into Verdict Flips vs Confidence-only Shifts)
    fc_flips = []
    fc_conf_only = []
    v1_vlm_diffs = []
    conflicts = []
    for f in frames:
        fid = f["frame_id"]
        vf = vlm_map.get((fid, "full_frame"))
        vc = vlm_map.get((fid, "crop_context"))
        dims = _box_dims(f.get("boxes_json", ""))
        dim_str = f"{round(dims[0])}×{round(dims[1])}" if dims else "-"

        c_issues = _has_conflict(f, vf, vc)
        if c_issues:
            conflicts.append((fid, "; ".join(c_issues)))

        if vf and vc and not vf["parse_failed"] and not vc["parse_failed"]:
            changes = []
            flipped = False
            if vf["is_valid"] != vc["is_valid"]:
                changes.append("判定翻转")
                flipped = True
            if vf["defect_type"] != vc["defect_type"]:
                changes.append(f"缺陷变化({vf['defect_type']}→{vc['defect_type']})")
                flipped = True
            if vf["confidence"] != vc["confidence"]:
                changes.append(f"置信度({vf['confidence']}→{vc['confidence']})")
            if flipped:
                fc_flips.append((fid, dim_str, vf, vc, " / ".join(changes)))
            elif changes:
                fc_conf_only.append((fid, dim_str, vf, vc, " / ".join(changes)))

        # v1 vs VLM divergence (using crop_context if available, else full_frame)
        ref = vc or vf
        if ref and not ref["parse_failed"]:
            if not f["v1_rule_alert"] and ref["is_valid"] == 0:
                v1_vlm_diffs.append((fid, dim_str, "v1无告警 → VLM判缺陷", ref["defect_type"], ref["confidence"]))
            elif f["v1_rule_alert"] and ref["is_valid"] == 1:
                v1_vlm_diffs.append((fid, dim_str, "v1有告警 → VLM判合格", ref["defect_type"], ref["confidence"]))

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# v2_vlm_judge 客观统计快照（生成时间：{now_str}）",
        "",
        "> 本文档由 `scripts/04_export_summary.py` 直接读取 `results/review_log.sqlite` 生成，仅包含确定性计数与客观分歧清单，绝不编造未复审真值或结论。",
        "",
        "## 1. 数据集样本构成",
        "",
        f"- **总样本帧数**：{total} 帧（v1 规则有告警：**{v1_alert}**，v1 规则无告警：**{v1_clean}**）",
        f"- **人工终审进度**：**{reviewed} / {total}** 帧（未复审：{total - reviewed} 帧；字段冲突：{len(conflicts)} 帧）",
        "- **序列分布**：" + "、".join(f"`{k}` ({v})" for k, v in sorted(seq_counts.items())),
        "- **目标尺寸分桶**：" + "、".join(f"{k}: {v}" for k, v in size_counts.items()),
        "",
        "## 2. VLM 推理覆盖与自身输出分布（非真值）",
        "",
        "| 指标 | VLM Full Frame | VLM Crop+Context |",
        "|---|---:|---:|",
        f"| 已推理帧数 | {fs['count']} / {total} | {cs['count']} / {total} |",
        f"| JSON 解析失败数 | {fs['parse_failed']} | {cs['parse_failed']} |",
        f"| 模型判合格 (`is_valid=true`) | {fs['valid']} | {cs['valid']} |",
        f"| 模型判不合格 (`is_valid=false`) | {fs['invalid']} | {cs['invalid']} |",
        f"| 置信度分布 (`high` / `medium` / `low`) | {fs['conf'].get('high',0)} / {fs['conf'].get('medium',0)} / {fs['conf'].get('low',0)} | {cs['conf'].get('high',0)} / {cs['conf'].get('medium',0)} / {cs['conf'].get('low',0)} |",
        f"| 缺陷类型计数 | " + (", ".join(f"`{k}`:{v}" for k, v in fs["defects"].most_common()) or "-") + " | " + (", ".join(f"`{k}`:{v}" for k, v in cs["defects"].most_common()) or "-") + " |",
        f"| 使用模型 | " + (", ".join(fs["models"]) or "-") + " | " + (", ".join(cs["models"]) or "-") + " |",
        "",
        f"## 3. Full Frame vs Crop+Context 判定翻转核心清单（共 {len(fc_flips)} 帧，最优先复核）",
        "",
    ]

    if fc_flips:
        lines.extend(
            [
                "| `frame_id` | 框尺寸 (px) | Full Frame | Crop+Context | 变化摘要 | 人工终审 |",
                "|---|---|---|---|---|---|",
            ]
        )
        for fid, dim_str, vf, vc, summary in fc_flips:
            hv = next((x["human_verdict"] for x in frames if x["frame_id"] == fid), "") or "待人工"
            f_txt = f"{'合格' if vf['is_valid'] else '不合格'} (`{vf['defect_type']}`, {vf['confidence']})"
            c_txt = f"{'合格' if vc['is_valid'] else '不合格'} (`{vc['defect_type']}`, {vc['confidence']})"
            lines.append(f"| `{fid}` | {dim_str} | {f_txt} | {c_txt} | {summary} | {hv} |")
    else:
        lines.append("_暂无 Full Frame 与 Crop+Context 判定翻转样本。_")

    lines.extend(["", f"### 3.1 仅置信度变化清单（共 {len(fc_conf_only)} 帧）", ""])
    if fc_conf_only:
        lines.extend(
            [
                "| `frame_id` | 框尺寸 (px) | Full Frame | Crop+Context | 置信度变化 | 人工终审 |",
                "|---|---|---|---|---|---|",
            ]
        )
        for fid, dim_str, vf, vc, summary in fc_conf_only:
            hv = next((x["human_verdict"] for x in frames if x["frame_id"] == fid), "") or "待人工"
            f_txt = f"{'合格' if vf['is_valid'] else '不合格'} (`{vf['defect_type']}`, {vf['confidence']})"
            c_txt = f"{'合格' if vc['is_valid'] else '不合格'} (`{vc['defect_type']}`, {vc['confidence']})"
            lines.append(f"| `{fid}` | {dim_str} | {f_txt} | {c_txt} | {summary} | {hv} |")
    else:
        lines.append("_暂无仅置信度变化样本。_")

    lines.extend(["", f"## 4. v1 规则 vs VLM 分歧清单（共 {len(v1_vlm_diffs)} 帧）", ""])
    if v1_vlm_diffs:
        lines.extend(
            [
                "| `frame_id` | 框尺寸 (px) | 分歧类型 | VLM 缺陷类型 | VLM 置信度 | 人工终审 |",
                "|---|---|---|---|---|---|",
            ]
        )
        for fid, dim_str, dtype, vdef, vconf in v1_vlm_diffs:
            hv = next((x["human_verdict"] for x in frames if x["frame_id"] == fid), "") or "待人工"
            lines.append(f"| `{fid}` | {dim_str} | {dtype} | `{vdef}` | {vconf} | {hv} |")
    else:
        lines.append("_暂无 v1 规则与 VLM 分歧样本。_")

    lines.extend(["", "## 5. 人工终审纯计数汇总", ""])
    if reviewed < total:
        lines.append(
            f"> **进度提醒**：当前仅完成 **{reviewed} / {total}** 帧人工终审，以下计数仅反映已复审子集，不代表全量准确率/召回率。"
        )
        lines.append("")

    hv_cnt = Counter((f["human_verdict"] or "").strip() for f in reviewed_rows)
    sc_cnt = Counter((f["scene_type"] or "").strip() for f in reviewed_rows if (f["scene_type"] or "").strip())
    hd_cnt = Counter((f["human_defect_type"] or "").strip() for f in reviewed_rows if (f["human_defect_type"] or "").strip())
    ef_cnt = Counter((f["vlm_full_error"] or "").strip() for f in reviewed_rows if (f["vlm_full_error"] or "").strip())
    ec_cnt = Counter((f["vlm_crop_error"] or "").strip() for f in reviewed_rows if (f["vlm_crop_error"] or "").strip())

    # Also compute strict mathematical agreement on reviewed rows without modifying user fields
    math_full = Counter(_expected_vlm_err(f["human_verdict"], vlm_map.get((f["frame_id"], "full_frame"))) for f in reviewed_rows)
    math_crop = Counter(_expected_vlm_err(f["human_verdict"], vlm_map.get((f["frame_id"], "crop_context"))) for f in reviewed_rows)

    lines.extend(
        [
            "| 统计维度 | 计数明细 |",
            "|---|---|",
            f"| 人工终审 (`human_verdict`) | " + (", ".join(f"{k}: {v}" for k, v in hv_cnt.items()) or "暂无") + " |",
            f"| 场景分布 (`scene_type`) | " + (", ".join(f"{k}: {v}" for k, v in sc_cnt.items()) or "暂无") + " |",
            f"| 人工缺陷 (`human_defect_type`) | " + (", ".join(f"{k}: {v}" for k, v in hd_cnt.items()) or "暂无") + " |",
            f"| Full 误差（手填字段） | " + (", ".join(f"{k}: {v}" for k, v in ef_cnt.items()) or "暂无") + " |",
            f"| Full 误差（按二分类自动核对） | " + (", ".join(f"{k}: {v}" for k, v in math_full.items()) or "暂无") + " |",
            f"| Crop 误差（手填字段） | " + (", ".join(f"{k}: {v}" for k, v in ec_cnt.items()) or "暂无") + " |",
            f"| Crop 误差（按二分类自动核对） | " + (", ".join(f"{k}: {v}" for k, v in math_crop.items()) or "暂无") + " |",
            "",
        ]
    )

    if conflicts:
        lines.extend(["### 待修正的人工表单逻辑冲突", ""])
        for fid, msg in conflicts:
            lines.append(f"- `{fid}`：{msg}")
        lines.append("")

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Export pure-count Markdown summary from review_log.sqlite.")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to review_log.sqlite")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output Markdown path")
    args = ap.parse_args()

    if not args.db.exists():
        raise SystemExit(f"Error: SQLite database not found: {args.db}")

    md = build_summary_markdown(args.db)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(f"Summary exported to {args.out} ({len(md)} chars)")


if __name__ == "__main__":
    main()
