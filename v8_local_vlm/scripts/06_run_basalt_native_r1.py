"""Run Basalt (Qwen4-35B-A3B) on the 98 v8 non-tiny refine items using Qwen native 0-1000 single-crop bbox_2d."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

SCRIPTS_DIR = Path(__file__).resolve().parent
V8 = SCRIPTS_DIR.parent
REPO = V8.parent

sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(REPO / "v5_prod_pipeline"))

from lvlm_common import (  # noqa: E402
    DAMAGE_IOU,
    GOOD_IOU,
    NI_MARGIN,
    TINY_PX,
    boot_ci,
    decision_correct,
    iou,
    is_fallback,
    mean,
    median,
    non_inferior,
)
from aqe_pipeline import geometry as geo  # noqa: E402
from aqe_pipeline import render  # noqa: E402
from aqe_pipeline.engine import parse_json_obj  # noqa: E402

_SPEC_05 = importlib.util.spec_from_file_location("run_basalt_r1_05", SCRIPTS_DIR / "05_run_basalt_r1.py")
_MOD_05 = importlib.util.module_from_spec(_SPEC_05)
_SPEC_05.loader.exec_module(_MOD_05)

load_exam_items = _MOD_05.load_exam_items
_call_basalt = _MOD_05._call_basalt
_to_ruler = _MOD_05._to_ruler
_fit = _MOD_05._fit
_fmt_reason = _MOD_05._fmt_reason

TILE_SIZE = 512


def render_single_crop(orig_rgb: Image.Image, crop_box: list[int], box_px: list[float]) -> Image.Image:
    """Single 512x512 crop with only the 1px red dashed candidate box (no ruler, no side-by-side canvas)."""
    tile = orig_rgb.crop(tuple(crop_box)).resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BICUBIC)
    b100 = geo.bbox_px_to_100(box_px, crop_box)
    bx1 = b100[0] / 100.0 * (TILE_SIZE - 1)
    by1 = b100[1] / 100.0 * (TILE_SIZE - 1)
    bx2 = b100[2] / 100.0 * (TILE_SIZE - 1)
    by2 = b100[3] / 100.0 * (TILE_SIZE - 1)
    draw = ImageDraw.Draw(tile)
    render.draw_dashed_rect(draw, (bx1, by1, bx2, by2), color=(255, 72, 72))
    return tile


def build_native_prompt(label: str, cand_1000: list[int]) -> str:
    return (
        f"You are an annotation quality refinement reviewer inspecting a single 512x512 cropped image.\n"
        f"Target class: `{label}`\n"
        f"Current candidate box (1px red dashed rectangle) in 0-1000 normalized image coordinates [x1, y1, x2, y2]: {cand_1000}\n\n"
        f"Task:\n"
        f"1. Locate the exact `{label}` object indicated by the red dashed candidate box (ignore background or other nearby instances).\n"
        f"2. Decide whether the red dashed box already tightly encloses the visible target (\"keep\") or has clipping, loose margins, or offset drift and needs refinement (\"refine\").\n"
        f"3. If \"refine\", output the tight bounding box `bbox_2d` in standard 0-1000 normalized image coordinates [x1, y1, x2, y2] "
        f"(where 0 is top/left edge and 1000 is bottom/right edge of this 512x512 image). "
        f"If \"keep\", set `bbox_2d` to {cand_1000}.\n\n"
        f"Output strictly ONE valid JSON object with no extra text:\n"
        f"{{\"action\": \"keep\" | \"refine\", \"bbox_2d\": [x1, y1, x2, y2], \"confidence\": \"high\" | \"medium\" | \"low\", \"reason\": \"brief explanation\"}}"
    )


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="qwen4-35b-a3b_think-off_native")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "not-needed"))
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    items = load_exam_items()
    print(f"Parity verified: {len(items)}/98 non-tiny refine items match baseline CSV.", flush=True)

    views_dir = V8 / "runs" / "basalt_native_views"
    cache_path = V8 / "runs" / f"basalt_native_{args.tag}.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    cached: dict[tuple[str, str], dict[str, Any]] = {}
    if cache_path.is_file() and not args.force:
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[(rec["set"], rec["image"])] = rec

    results_rows: list[dict[str, Any]] = []
    ruler_pairs: list[tuple[list[float], list[float]]] = []

    with cache_path.open("a" if not args.force else "w", encoding="utf-8") as cfh:
        for idx, it in enumerate(items, start=1):
            view_path = views_dir / it["set"] / it["image"]
            crop = geo.compute_square_crop(it["work_bbox"], it["img_w"], it["img_h"])
            if not view_path.is_file():
                view_path.parent.mkdir(parents=True, exist_ok=True)
                im = render.load_image(it["img_path"])
                tile = render_single_crop(im, crop, it["work_bbox"])
                tile.save(view_path, quality=92)
            image_bytes = view_path.read_bytes()

            b100 = geo.bbox_px_to_100(it["work_bbox"], crop)
            cand_1000 = [int(round(v * 10.0)) for v in b100]
            prompt = build_native_prompt(it["label"], cand_1000)

            key = (it["set"], it["image"])
            if key in cached:
                rec = cached[key]
                raw_text = rec["raw_text"]
                elapsed = float(rec["seconds"])
                usage = rec.get("usage") or {}
            else:
                raw_text, elapsed, usage = _call_basalt(
                    args.base_url,
                    args.api_key,
                    args.model,
                    prompt,
                    image_bytes,
                    reasoning_effort=args.reasoning_effort,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                )
                rec = {
                    "set": it["set"],
                    "image": it["image"],
                    "seconds": round(elapsed, 3),
                    "usage": usage,
                    "raw_text": raw_text,
                }
                cfh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cfh.flush()

            cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
            obj, err = parse_json_obj(cleaned)
            fallback = it["work_bbox"]
            if obj is None:
                action, r1, note, conf, reason = "keep", fallback, f"parse_error({err})", "", ""
            else:
                conf = str(obj.get("confidence", "") or "").strip().lower()
                reason = str(obj.get("reason", "") or "").strip()
                action = str(obj.get("action", "keep")).strip().lower()
                if action not in ("keep", "refine"):
                    action, r1, note = "keep", fallback, f"parse_error(invalid action {action!r})"
                elif action == "keep":
                    r1, note = fallback, "ok(keep)"
                else:
                    raw_b2d = obj.get("bbox_2d")
                    if not (isinstance(raw_b2d, (list, tuple)) and len(raw_b2d) == 4):
                        r1, note = list(fallback), "guardrail_fallback:invalid_bbox_2d"
                    else:
                        try:
                            box_100 = [float(v) / 10.0 for v in raw_b2d]
                        except (TypeError, ValueError):
                            box_100 = None
                        if box_100 is None:
                            r1, note = list(fallback), "guardrail_fallback:non_numeric_bbox_2d"
                        else:
                            r1, note = geo.validate_and_map_box(box_100, crop, it["img_w"], it["img_h"], fallback)

            l_iou_r1 = iou(r1, it["gt_bbox"])
            if action == "refine" and not is_fallback(note):
                ruler_pairs.append((_to_ruler(r1, crop), _to_ruler(it["gt_bbox"], crop)))

            rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            print(
                f"[{idx}/{len(items)}] {it['set']}/{it['image']} ({it['defect']}): "
                f"in={it['iou_input']:.3f} claude={it['c_iou_r1']:.3f} qwen4={l_iou_r1:.3f} "
                f"({action}, {note}, {elapsed:.2f}s, rt={rt})",
                flush=True,
            )

            results_rows.append(
                {
                    "set": it["set"],
                    "domain": it["domain"],
                    "image": it["image"],
                    "defect": it["defect"],
                    "gt_short": it["gt_short"],
                    "iou_input": it["iou_input"],
                    "c_action": it["c_action"],
                    "c_conf": it["c_conf"],
                    "c_iou_r1": it["c_iou_r1"],
                    "l_action": action,
                    "l_conf": conf,
                    "l_iou_r1": l_iou_r1,
                    "l_note": note,
                    "l_latency_s": round(elapsed, 2),
                    "l_reasoning_tokens": rt,
                    "l_completion_tokens": usage.get("completion_tokens", 0),
                    "l_reason": reason,
                }
            )

    out_dir = V8 / "results"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / f"{args.tag}_vs_claude.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results_rows[0].keys()))
        w.writeheader()
        w.writerows(results_rows)

    n = len(results_rows)
    in_vals = [r["iou_input"] for r in results_rows]
    c_vals = [r["c_iou_r1"] for r in results_rows]
    l_vals = [r["l_iou_r1"] for r in results_rows]

    diff_c = [r["l_iou_r1"] - r["c_iou_r1"] for r in results_rows]
    lo_c, hi_c = boot_ci(diff_c)
    diff_in = [r["l_iou_r1"] - r["iou_input"] for r in results_rows]
    lo_in, hi_in = boot_ci(diff_in)
    diff_cin = [r["c_iou_r1"] - r["iou_input"] for r in results_rows]
    lo_cin, hi_cin = boot_ci(diff_cin)

    clean = [r for r in results_rows if r["defect"] == "clean_gt"]
    bad = [r for r in results_rows if r["defect"] != "clean_gt"]
    lats = [r["l_latency_s"] for r in results_rows]
    rts = [r["l_reasoning_tokens"] for r in results_rows]

    L = [
        f"# 本地模型 vs Claude：单图原生 0–1000 定位（{args.tag}）",
        "",
        "在相同的 98 道 `v8_local_vlm` 非超小 refine 题上，去掉左右拼图与 0–100 标尺，改用单张 512×512 裁剪图（保留 1px 红虚线粗框）+ Qwen 原生 0–1000 `bbox_2d` 定位。",
        "",
        f"## 1. 主判定（n = {n}）",
        "",
        "| 方法 | 均值 IoU | IoU≥0.90 | IoU≥0.75 |",
        "|---|---:|---:|---:|",
        f"| INPUT（合成缺陷粗框） | {mean(in_vals):.4f} | {sum(x >= 0.9 for x in in_vals)}/{n} | {sum(x >= GOOD_IOU for x in in_vals)}/{n} |",
        f"| Claude R1（标尺协议） | {mean(c_vals):.4f} | {sum(x >= 0.9 for x in c_vals)}/{n} | {sum(x >= GOOD_IOU for x in c_vals)}/{n} |",
        f"| 本地 R1（{args.tag}） | {mean(l_vals):.4f} | {sum(x >= 0.9 for x in l_vals)}/{n} | {sum(x >= GOOD_IOU for x in l_vals)}/{n} |",
        "",
        "| 配对差 | 均值 | 95% CI（按题 bootstrap） | 变好/变差/不变 |",
        "|---|---:|---|---:|",
        f"| **本地 R1 − Claude R1（主判定）** | {mean(diff_c):+.4f} | [{lo_c:+.4f}, {hi_c:+.4f}] | {sum(x > 0.005 for x in diff_c)}/{sum(x < -0.005 for x in diff_c)}/{sum(abs(x) <= 0.005 for x in diff_c)} |",
        f"| 本地 R1 − INPUT | {mean(diff_in):+.4f} | [{lo_in:+.4f}, {hi_in:+.4f}] | {sum(x > 0.005 for x in diff_in)}/{sum(x < -0.005 for x in diff_in)}/{sum(abs(x) <= 0.005 for x in diff_in)} |",
        f"| Claude R1 − INPUT | {mean(diff_cin):+.4f} | [{lo_cin:+.4f}, {hi_cin:+.4f}] | {sum(x > 0.005 for x in diff_cin)}/{sum(x < -0.005 for x in diff_cin)}/{sum(abs(x) <= 0.005 for x in diff_cin)} |",
        "",
        f"- 预注册判定一（能否替代 Claude，margin −{NI_MARGIN}）：CI 下界 {lo_c:+.4f} → **{'PASS' if non_inferior(lo_c) else 'FAIL'}**。",
        f"- 预注册判定二（是否显著优于 INPUT）：CI 下界 {lo_in:+.4f} → **{'PASS（有用）' if lo_in > 0 else 'FAIL（无可靠增益）'}**。",
        "",
        "## 2. 动作判断与护栏",
        "",
        "| 作答 | 判断正确 | 好框误判 refine | 坏框漏判 keep | 好框被改坏（R1 IoU < 0.90） | 回退（解析失败/非法框） |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Claude R1 | {sum(decision_correct(r['c_action'], r['defect']) for r in results_rows)}/{n} | "
        f"{sum(r['c_action'] == 'refine' for r in clean)}/{len(clean)} | "
        f"{sum(r['c_action'] != 'refine' for r in bad)}/{len(bad)} | "
        f"{sum(r['c_iou_r1'] < DAMAGE_IOU for r in clean)}/{len(clean)} | - |",
        f"| {args.tag} | {sum(decision_correct(r['l_action'], r['defect']) for r in results_rows)}/{n} | "
        f"{sum(r['l_action'] == 'refine' for r in clean)}/{len(clean)} | "
        f"{sum(r['l_action'] != 'refine' for r in bad)}/{len(bad)} | "
        f"{sum(r['l_iou_r1'] < DAMAGE_IOU for r in clean)}/{len(clean)} | "
        f"{sum(is_fallback(r['l_note']) for r in results_rows)}/{n} |",
        "",
        "置信度分布：" + ", ".join(f"{k or '空'} {v}" for k, v in sorted(Counter(r["l_conf"] for r in results_rows).items())),
        "",
        "## 3. 分组均值 IoU",
        "",
        "| 分组 | n | INPUT | Claude R1 | 本地 R1 |",
        "|---|---:|---:|---:|---:|",
    ]
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in results_rows:
        for gk in (f"领域={r['domain']}", f"缺陷={r['defect']}", f"集={r['set']}"):
            groups.setdefault(gk, []).append(r)
    for gk in sorted(groups):
        g = groups[gk]
        L.append(
            f"| {gk} | {len(g)} | {mean([x['iou_input'] for x in g]):.3f} | "
            f"{mean([x['c_iou_r1'] for x in g]):.3f} | {mean([x['l_iou_r1'] for x in g]):.3f} |"
        )

    L += [
        "",
        "## 4. 坐标回归（折算到 0–100 裁切坐标系）",
        "",
        "| 作答 | n | 中心 x 斜率 / 截距 / 平均误差 | 中心 y 斜率 / 截距 / 平均误差 | 宽度 斜率 / 平均误差 | 高度 斜率 / 平均误差 |",
        "|---|---:|---|---|---|---|",
    ]
    if ruler_pairs:
        cx = _fit([(g[0] + g[2]) / 2 for _, g in ruler_pairs], [(b[0] + b[2]) / 2 for b, _ in ruler_pairs])
        cy = _fit([(g[1] + g[3]) / 2 for _, g in ruler_pairs], [(b[1] + b[3]) / 2 for b, _ in ruler_pairs])
        w_fit = _fit([g[2] - g[0] for _, g in ruler_pairs], [b[2] - b[0] for b, _ in ruler_pairs])
        h_fit = _fit([g[3] - g[1] for _, g in ruler_pairs], [b[3] - b[1] for b, _ in ruler_pairs])
        L.append(
            f"| {args.tag} | {len(ruler_pairs)} | {cx[0]:.2f} / {cx[1]:+.1f} / {cx[2]:.1f} | "
            f"{cy[0]:.2f} / {cy[1]:+.1f} / {cy[2]:.1f} | {w_fit[0]:.2f} / {w_fit[2]:.1f} | {h_fit[0]:.2f} / {h_fit[2]:.1f} |"
        )

    L += [
        "",
        "## 5. 速度与思考开销",
        "",
        f"- 每题耗时：均值 {mean(lats):.2f} s，中位数 {median(lats):.2f} s，总耗时 {sum(lats):.1f} s（n = {n}）",
        f"- 思考 token：均值 {mean(rts):.0f}，中位数 {median(rts):.0f}",
        "",
        "## 6. 与 Claude R1 差距最大的 10 题",
        "",
        "| 集 | 图 | 缺陷 | INPUT | Claude R1 | 本地 R1 | 动作/置信度 | 理由 |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    for r in sorted(results_rows, key=lambda x: x["l_iou_r1"] - x["c_iou_r1"])[:10]:
        L.append(
            f"| {r['set']} | {r['image']} | {r['defect']} | {r['iou_input']:.3f} | {r['c_iou_r1']:.3f} | "
            f"{r['l_iou_r1']:.3f} | {r['l_action']}/{r['l_conf']} | {_fmt_reason(r['l_reason'])} |"
        )

    md_path = out_dir / f"{args.tag}_vs_claude.md"
    md_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
