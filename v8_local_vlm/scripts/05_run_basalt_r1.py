"""Run Basalt (OpenAI-compatible VLM) on the exact 98 non-tiny refine items of v8_local_vlm under the v5 0-100 ruler R1 protocol."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
V8 = SCRIPTS_DIR.parent
REPO = V8.parent

sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(REPO / "v5_prod_pipeline"))

from lvlm_common import (  # noqa: E402
    DAMAGE_IOU,
    DOMAIN,
    GOOD_IOU,
    NI_MARGIN,
    SETS,
    TINY_PX,
    boot_ci,
    decision_correct,
    gt_path,
    iou,
    is_fallback,
    mean,
    median,
    non_inferior,
    short_side,
)
from aqe_pipeline import geometry as geo  # noqa: E402
from aqe_pipeline import io_formats as iof  # noqa: E402
from aqe_pipeline import render  # noqa: E402
from aqe_pipeline.engine import build_prompt, parse_json_obj  # noqa: E402
from aqe_pipeline.rules import l1_box_flags  # noqa: E402

BASELINE_CSV = V8 / "results" / "gemma4-12b-it-q4_K_M_think-off_e1_vs_claude.csv"


def _to_ruler(b: list[float], crop: list[int]) -> list[float]:
    w, h = crop[2] - crop[0], crop[3] - crop[1]
    return [
        (b[0] - crop[0]) / w * 100.0,
        (b[1] - crop[1]) / h * 100.0,
        (b[2] - crop[0]) / w * 100.0,
        (b[3] - crop[1]) / h * 100.0,
    ]


def _fit(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else float("nan")
    return slope, my - slope * mx, mean([abs(y - x) for x, y in zip(xs, ys)])


def _fmt_reason(s: str, n: int = 60) -> str:
    s = " ".join(str(s).split()).replace("|", "/")
    return s if len(s) <= n else s[: n - 1] + "…"


def load_exam_items() -> list[dict[str, Any]]:
    """Load and parity-verify the 98 non-tiny refine items across the 5 rebuilt datasets."""
    if not BASELINE_CSV.is_file():
        raise FileNotFoundError(f"Missing baseline CSV: {BASELINE_CSV}")

    baseline_rows: dict[tuple[str, str], dict[str, str]] = {}
    with BASELINE_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("mode") == "refine" and r.get("nontiny") == "True":
                baseline_rows[(r["set"], r["image"])] = r

    items: list[dict[str, Any]] = []
    mismatches: list[str] = []

    for name, module in SETS.items():
        gt_file = gt_path(name)
        if not gt_file.is_file():
            raise FileNotFoundError(f"Missing rebuilt gt_key.json: {gt_file}")
        gt = json.loads(gt_file.read_text(encoding="utf-8"))
        img_dir = REPO / module / "data" / name / "input" / "images"

        for img_name, g in gt.items():
            gb = [float(v) for v in g["gt_bbox"]]
            if short_side(gb) < TINY_PX:
                continue
            key = (name, img_name)
            base_r = baseline_rows.get(key)
            if base_r is None:
                continue

            img_path = img_dir / img_name
            if not img_path.is_file():
                mismatches.append(f"{name}/{img_name}: missing image {img_path}")
                continue
            doc = iof.load_labelme_json(iof.sidecar_json_path(img_path))
            if not doc:
                mismatches.append(f"{name}/{img_name}: missing sidecar JSON")
                continue

            candidates = []
            for s in doc.get("shapes", []):
                if iof.shape_is_protected(s):
                    continue
                rect = iof.rect_from_shape(s)
                if rect is not None:
                    candidates.append((str(s["label"]), rect))
            if len(candidates) != 1:
                mismatches.append(f"{name}/{img_name}: expected 1 non-protected rect, got {len(candidates)}")
                continue

            label, orig_bbox = candidates[0]
            im = render.load_image(img_path)
            w, h = im.size
            flags = l1_box_flags(orig_bbox, w, h, TINY_PX)
            if "invalid_geometry" in flags:
                mismatches.append(f"{name}/{img_name}: invalid_geometry")
                continue
            work_bbox = (
                geo.clamp_xyxy(orig_bbox, w, h)
                if "out_of_bounds" in flags
                else [round(float(v), 1) for v in orig_bbox]
            )
            rebuilt_iou = iou(work_bbox, gb)
            csv_iou = float(base_r["iou_input"])
            if abs(rebuilt_iou - csv_iou) > 0.0005:
                mismatches.append(
                    f"{name}/{img_name}: iou_input mismatch rebuilt={rebuilt_iou} vs csv={csv_iou}"
                )
                continue
            if g.get("defect_type", "") != base_r.get("defect", ""):
                mismatches.append(
                    f"{name}/{img_name}: defect mismatch rebuilt={g.get('defect_type')} vs csv={base_r.get('defect')}"
                )
                continue

            items.append(
                {
                    "set": name,
                    "domain": DOMAIN[name],
                    "image": img_name,
                    "img_path": img_path,
                    "img_w": w,
                    "img_h": h,
                    "label": label,
                    "gt_bbox": gb,
                    "gt_short": round(short_side(gb), 1),
                    "defect": g.get("defect_type", ""),
                    "work_bbox": work_bbox,
                    "iou_input": rebuilt_iou,
                    "c_iou_r1": float(base_r["c_iou_r1"]),
                    "c_action": base_r["c_action"],
                    "c_conf": base_r["c_conf"],
                    "c_reason": base_r["c_reason"],
                }
            )

    if mismatches:
        raise RuntimeError("Exam parity check failed:\n" + "\n".join(mismatches[:20]))
    if len(items) != len(baseline_rows):
        missing_keys = sorted(set(baseline_rows) - {(it["set"], it["image"]) for it in items})
        raise RuntimeError(f"Expected {len(baseline_rows)} items, built {len(items)}. Missing: {missing_keys[:10]}")
    return items


def _call_basalt(
    base_url: str,
    api_key: str,
    model: str,
    prompt_text: str,
    image_bytes: bytes,
    *,
    reasoning_effort: str,
    max_tokens: int,
    timeout: int,
) -> tuple[str, float, dict[str, Any]]:
    url = base_url.rstrip("/") + "/chat/completions"
    b64 = base64.b64encode(image_bytes).decode("ascii")
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort

    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    t0 = time.perf_counter()
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        err_body = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {err.code}: {err_body[:400]}") from err
    elapsed = time.perf_counter() - t0
    choices = payload.get("choices") or []
    msg = choices[0].get("message", {}) if choices else {}
    content = msg.get("content") or ""
    usage = payload.get("usage") or {}
    return content, elapsed, usage


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--verify-only", action="store_true", help="Only verify 98/98 rebuilt dataset parity and exit.")
    ap.add_argument("--tag", default="qwen4-35b-a3b_think-off_r1")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "not-needed"))
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    items = load_exam_items()
    print(f"Parity verified: {len(items)}/98 non-tiny refine items match baseline CSV exactly.", flush=True)
    if args.verify_only:
        return 0

    views_dir = V8 / "runs" / "basalt_r1_views"
    cache_path = V8 / "runs" / f"basalt_r1_{args.tag}.jsonl"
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
                view = render.render_ruler_pair(im, crop, it["work_bbox"], "red_dashed", it["label"], "Left: Clean 1.6x")
                view.save(view_path, quality=92)
            image_bytes = view_path.read_bytes()
            prompt = build_prompt("R1", it["label"])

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
                    r1, note = geo.validate_and_map_box(obj.get("refined_box_100"), crop, it["img_w"], it["img_h"], fallback)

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
        f"# 本地模型 vs Claude：同一张卷（{args.tag}）",
        "",
        "严格沿用 `v5_prod_pipeline` 0–100 标尺协议与 `v8_local_vlm/PREREG.md` 指标（纯 R1 精修，无 SAM 2.1）。",
        "",
        f"## 1. 主判定（非超小 refine 题，真值短边 ≥ {TINY_PX:.0f} px，同卷：n = {n}）",
        "",
        "| 方法 | 均值 IoU | IoU≥0.90 | IoU≥0.75 |",
        "|---|---:|---:|---:|",
        f"| INPUT（合成缺陷粗框） | {mean(in_vals):.4f} | {sum(x >= 0.9 for x in in_vals)}/{n} | {sum(x >= GOOD_IOU for x in in_vals)}/{n} |",
        f"| Claude R1 | {mean(c_vals):.4f} | {sum(x >= 0.9 for x in c_vals)}/{n} | {sum(x >= GOOD_IOU for x in c_vals)}/{n} |",
        f"| 本地 R1（{args.tag}） | {mean(l_vals):.4f} | {sum(x >= 0.9 for x in l_vals)}/{n} | {sum(x >= GOOD_IOU for x in l_vals)}/{n} |",
        "",
        "| 配对差 | 均值 | 95% CI（按题 bootstrap） | 变好/变差/不变 |",
        "|---|---:|---|---:|",
        f"| **本地 R1 − Claude R1（主判定）** | {mean(diff_c):+.4f} | [{lo_c:+.4f}, {hi_c:+.4f}] | {sum(x > 0.005 for x in diff_c)}/{sum(x < -0.005 for x in diff_c)}/{sum(abs(x) <= 0.005 for x in diff_c)} |",
        f"| 本地 R1 − INPUT | {mean(diff_in):+.4f} | [{lo_in:+.4f}, {hi_in:+.4f}] | {sum(x > 0.005 for x in diff_in)}/{sum(x < -0.005 for x in diff_in)}/{sum(abs(x) <= 0.005 for x in diff_in)} |",
        f"| Claude R1 − INPUT | {mean(diff_cin):+.4f} | [{lo_cin:+.4f}, {hi_cin:+.4f}] | {sum(x > 0.005 for x in diff_cin)}/{sum(x < -0.005 for x in diff_cin)}/{sum(abs(x) <= 0.005 for x in diff_cin)} |",
        "",
        f"- 预注册判定一（能否替代 Claude）：CI 下界 {lo_c:+.4f}，{'高于' if non_inferior(lo_c) else '没有高于'} −{NI_MARGIN} → **{'PASS' if non_inferior(lo_c) else 'FAIL'}**。",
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
        "## 4. 0–100 标尺坐标回归（作答判 refine 的题）",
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
