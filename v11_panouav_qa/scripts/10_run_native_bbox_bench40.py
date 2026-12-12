"""Track D4: Run Qwen4 native 0-1000 bbox localization on clean 448x448 crops of v11 bench40."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image

V11 = Path(__file__).resolve().parent.parent
REPO = V11.parent

sys.path.insert(0, str(V11))
sys.path.insert(0, str(REPO / "v11_panouav_qa" / "scripts"))
sys.path.insert(0, str(REPO / "v5_prod_pipeline"))

from aqe_pipeline import geometry as geo  # noqa: E402
from aqe_pipeline.engine import parse_json_obj  # noqa: E402

_SPEC_05 = importlib.util.spec_from_file_location("run_basalt_r1_05", REPO / "v8_local_vlm/scripts/05_run_basalt_r1.py")
_MOD_05 = importlib.util.module_from_spec(_SPEC_05)
_SPEC_05.loader.exec_module(_MOD_05)
_call_basalt = _MOD_05._call_basalt

_SPEC_08 = importlib.util.spec_from_file_location("score_08", V11 / "scripts/08_score_and_report.py")
_MOD_08 = importlib.util.module_from_spec(_SPEC_08)
_SPEC_08.loader.exec_module(_MOD_08)
score_binary_predictions = _MOD_08.score_binary_predictions


def build_clean_uav_prompt() -> str:
    return (
        "You are inspecting a 448x448 cropped camera view (possibly nighttime or wide-angle drone footage).\n"
        "Task:\n"
        "1. Determine whether a flying drone (`drone`) is visible in this 448x448 image (`found`: true or false). "
        "Note: small distant drones may appear as a tiny silhouette or a pair of green/red navigation lights.\n"
        "2. If found, output its tight bounding box `bbox_2d` in standard 0-1000 normalized coordinates [x1, y1, x2, y2].\n"
        "3. If no drone is visible, set `bbox_2d` to null.\n\n"
        "Output strictly ONE valid JSON object with no extra text:\n"
        "{\"found\": true | false, \"bbox_2d\": [x1, y1, x2, y2] | null, "
        "\"confidence\": \"high\" | \"medium\" | \"low\", \"reason\": \"brief explanation\"}"
    )


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "not-needed"))
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()

    out_dir = V11 / "results" / "bench40"
    manifest = json.loads((out_dir / "bench40_manifest.json").read_text(encoding="utf-8"))
    human_gt = json.loads((out_dir / "human_gt.json").read_text(encoding="utf-8"))

    cache_path = out_dir / f"track_d4_native_bbox_{args.reasoning_effort}.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[rec["sample_id"]] = rec

    records: list[dict[str, Any]] = []
    with cache_path.open("a", encoding="utf-8") as cfh:
        for idx, item in enumerate(manifest, start=1):
            sid = item["sample_id"]
            crop_path = Path(item["local_clean_path"])
            with Image.open(crop_path) as im:
                cw, ch = im.size

            if sid in cached:
                rec = cached[sid]
                raw_text = rec["raw_text"]
                elapsed = float(rec["seconds"])
            else:
                raw_text, elapsed, usage = _call_basalt(
                    args.base_url,
                    args.api_key,
                    args.model,
                    build_clean_uav_prompt(),
                    crop_path.read_bytes(),
                    reasoning_effort=args.reasoning_effort,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                )
                cfh.write(
                    json.dumps(
                        {"sample_id": sid, "seconds": round(elapsed, 3), "usage": usage, "raw_text": raw_text},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                cfh.flush()

            cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
            obj, _ = parse_json_obj(cleaned)
            found = bool(obj and obj.get("found"))
            pred_box: list[float] | None = None
            if found and isinstance(obj.get("bbox_2d"), (list, tuple)) and len(obj["bbox_2d"]) == 4:
                try:
                    vals = [float(v) / 10.0 for v in obj["bbox_2d"]]
                    if geo.validate_ruler_box(vals) is not None:
                        pred_box = geo.bbox_100_to_px(vals, [0, 0, cw, ch], cw, ch)
                except (TypeError, ValueError):
                    pred_box = None
            if pred_box is None:
                found = False

            cand_box = item.get("candidate_crop_box_448")
            iou_cand = geo.box_iou(pred_box, cand_box) if (pred_box is not None and cand_box) else (0.0 if (found or cand_box) else 1.0)
            records.append(
                {
                    "sample_id": sid,
                    "category": item["category"],
                    "is_empty": bool(item["is_empty"]),
                    "found": found,
                    "pred_box_448": pred_box,
                    "cand_box_448": cand_box,
                    "iou_vs_cand": iou_cand,
                    "seconds": round(elapsed, 2),
                }
            )
            print(f"[{idx}/{len(manifest)}] {sid} ({item['category']}, empty={item['is_empty']}): found={found}, iou_vs_cand={iou_cand:.3f}, {elapsed:.2f}s", flush=True)

    L = [
        f"# Track D4：v11 bench40 纯净 448×448 原生 0–1000 几何定位评分（reasoning={args.reasoning_effort}）",
        "",
        "不给候选框、不做 Yes/No 主观打分，直接让 Qwen4 在 `448×448` 无框图上独立找无人机并输出 `0–1000` 坐标，再与候选框算客观 IoU 判分。",
        "",
        "| 判定规则（IoU ≥ T 判有效；空帧按 not found 判有效） | n_eval | accuracy | defect_recall | false_alarm | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    summary_json: dict[str, Any] = {"records": records, "thresholds": {}}
    for th in (0.30, 0.40, 0.50, 0.60, 0.70):
        preds: dict[str, bool] = {}
        for r in records:
            if r["is_empty"]:
                preds[r["sample_id"]] = not r["found"]
            else:
                preds[r["sample_id"]] = bool(r["found"] and r["iou_vs_cand"] >= th)
        m = score_binary_predictions(preds, human_gt)
        summary_json["thresholds"][str(th)] = m
        L.append(
            f"| `IoU ≥ {th:.2f}` | {m['n_eval']} | {m['accuracy']:.1%} | "
            f"{m['defect_recall']:.1%} ({m['tp_defect']}/{m['tp_defect']+m['fn_missed_defect']}) | "
            f"{m['false_alarm_rate']:.1%} ({m['fp_false_alarm']}/{m['fp_false_alarm']+m['tn_valid']}) | {m['f1']:.3f} |"
        )

    # Compare against historical references + breakdown at primary threshold 0.50
    L += [
        "",
        "### 对照既有 Yes/No 方案与 T=0.50 分层准确率",
        "- `ollama/gemma4:12b` baseline: accuracy `75.0%`（召回 75.0% / 误报 25.0%）",
        "- `local_client/antigravity_client` pvr_ctm_gts: accuracy `68.8%`（召回 55.0% / 误报 8.3%）",
        "- `basalt/qwen4-35b-a3b` Yes/No baseline: accuracy `59.4%`（召回 55.0% / 误报 33.3%）",
        "",
        "| category | accuracy (T=0.50) |",
        "|---|---:|",
    ]
    sample_cats = {r["sample_id"]: r["category"] for r in records}
    preds_50 = {
        r["sample_id"]: (not r["found"] if r["is_empty"] else bool(r["found"] and r["iou_vs_cand"] >= 0.50))
        for r in records
    }
    for cat in sorted(set(sample_cats.values())):
        sub_gt = {sid: rec for sid, rec in human_gt.items() if sample_cats.get(sid) == cat}
        sm = score_binary_predictions(preds_50, sub_gt)
        L.append(f"| `{cat}` | {sm['accuracy']:.1%} ({sm['tp_defect']+sm['tn_valid']}/{sm['n_eval']}) |")

    (out_dir / "track_d4_native_bbox.json").write_text(json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "track_d4_native_bbox.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
