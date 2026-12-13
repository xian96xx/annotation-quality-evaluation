"""Track D3: SAM 3 x Qwen4 native 0-1000 semantic cross-check on v10_triage (fresh1 & fresh2)."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

V10 = Path(__file__).resolve().parent.parent
REPO = V10.parent

sys.path.insert(0, str(V10 / "scripts"))
sys.path.insert(0, str(REPO / "v9_sam3_geometry" / "scripts"))
sys.path.insert(0, str(REPO / "v8_local_vlm" / "scripts"))
sys.path.insert(0, str(REPO / "v5_prod_pipeline"))

from lvlm_common import iou, mean  # noqa: E402
from triage_rule import FROZEN, decide  # noqa: E402
from aqe_pipeline import geometry as geo  # noqa: E402
from aqe_pipeline import render  # noqa: E402
from aqe_pipeline.engine import parse_json_obj  # noqa: E402

_SPEC_05 = importlib.util.spec_from_file_location("run_basalt_r1_05", REPO / "v8_local_vlm/scripts/05_run_basalt_r1.py")
_MOD_05 = importlib.util.module_from_spec(_SPEC_05)
_SPEC_05.loader.exec_module(_MOD_05)

_SPEC_06 = importlib.util.spec_from_file_location("run_basalt_native_06", REPO / "v8_local_vlm/scripts/06_run_basalt_native_r1.py")
_MOD_06 = importlib.util.module_from_spec(_SPEC_06)
_SPEC_06.loader.exec_module(_MOD_06)

_call_basalt = _MOD_05._call_basalt
render_single_crop = _MOD_06.render_single_crop
build_native_prompt = _MOD_06.build_native_prompt

BAD_IOU = 0.75
GROSS_IOU = 0.50


def run_set(
    set_name: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    reasoning_effort: str,
    max_tokens: int,
    timeout: int,
) -> list[dict[str, Any]]:
    sam3_data = json.loads((V10 / "results" / f"sam3_outputs_{set_name}.json").read_text(encoding="utf-8"))
    gt = json.loads((V10 / "data" / set_name / "_eval" / "gt_key.json").read_text(encoding="utf-8"))
    img_dir = V10 / "data" / set_name / "input" / "images"

    confirm_csv = V10 / "results" / f"confirm_{set_name}.csv"
    confirm_map: dict[str, dict[str, str]] = {}
    if confirm_csv.is_file():
        with confirm_csv.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                confirm_map[r["image"]] = r

    cache_path = V10 / "runs" / f"qwen4_native_{set_name}_{reasoning_effort}.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[rec["image"]] = rec

    rows: list[dict[str, Any]] = []
    auto_items = []
    for it in sam3_data["items"]:
        img_name = it["image"]
        g = gt[img_name]
        gb = [float(v) for v in g["gt_bbox"]]
        v10_dec, prop_box = decide(
            it["instances"],
            it["coarse"],
            t_keep=FROZEN["t_keep"],
            t_low=FROZEN["t_low"],
            ambiguous_to_review=FROZEN["ambiguous_to_review"],
            tau=FROZEN["tau"],
        )
        if img_name in confirm_map:
            expected_dec = confirm_map[img_name].get("decision_r1", confirm_map[img_name]["decision"])
            assert expected_dec == v10_dec, f"Parity mismatch on {set_name}/{img_name}"
        rows.append(
            {
                "set": set_name,
                "image": img_name,
                "case": g["case"],
                "defect": g["defect_type"],
                "label": it["label"],
                "gt_bbox": gb,
                "coarse_box": it["coarse"],
                "v10_decision": v10_dec,
                "proposed_box": prop_box,
                "iou_proposed": iou(prop_box, gb),
                "qwen4_box": None,
                "iou_qwen4": None,
                "agree_qwen4_proposed": None,
                "seconds": 0.0,
            }
        )
        if v10_dec != "REVIEW":
            auto_items.append(rows[-1])

    print(f"[{set_name}] total={len(rows)}, v10 auto-passed={len(auto_items)} -> running Qwen4 cross-check...", flush=True)

    with cache_path.open("a", encoding="utf-8") as cfh:
        for idx, r in enumerate(auto_items, start=1):
            img_name = r["image"]
            im = render.load_image(img_dir / img_name)
            w, h = im.size
            prop = [float(v) for v in r["proposed_box"]]
            crop = geo.compute_square_crop(prop, w, h)

            if img_name in cached:
                rec = cached[img_name]
                raw_text = rec["raw_text"]
                elapsed = float(rec["seconds"])
            else:
                tile = render_single_crop(im, crop, prop)
                buf = io.BytesIO()
                tile.save(buf, format="JPEG", quality=92)
                cand_1000 = [int(round(v * 10.0)) for v in geo.bbox_px_to_100(prop, crop)]
                raw_text, elapsed, usage = _call_basalt(
                    base_url,
                    api_key,
                    model,
                    build_native_prompt(r["label"], cand_1000),
                    buf.getvalue(),
                    reasoning_effort=reasoning_effort,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
                cfh.write(
                    json.dumps(
                        {"image": img_name, "seconds": round(elapsed, 3), "usage": usage, "raw_text": raw_text},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                cfh.flush()

            cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
            obj, _ = parse_json_obj(cleaned)
            q_box = prop
            if obj is not None:
                act = str(obj.get("action", "keep")).strip().lower()
                if act == "refine" and isinstance(obj.get("bbox_2d"), (list, tuple)) and len(obj["bbox_2d"]) == 4:
                    try:
                        b100 = [float(v) / 10.0 for v in obj["bbox_2d"]]
                        mapped, _ = geo.validate_and_map_box(b100, crop, w, h, prop)
                        q_box = mapped
                    except (TypeError, ValueError):
                        q_box = prop

            r["qwen4_box"] = q_box
            r["iou_qwen4"] = iou(q_box, r["gt_bbox"])
            r["agree_qwen4_proposed"] = iou(q_box, prop)
            r["seconds"] = round(elapsed, 2)
            if idx % 20 == 0 or idx == len(auto_items):
                print(f"  [{set_name} {idx}/{len(auto_items)}] {img_name}: agree={r['agree_qwen4_proposed']:.3f}, iou_prop={r['iou_proposed']:.3f}, iou_q4={r['iou_qwen4']:.3f}", flush=True)

    return rows


def eval_threshold(rows: list[dict[str, Any]], thresh: float | None, scope: str = "ALL") -> dict[str, Any]:
    """If thresh is None, baseline v10 R1; else route KEEP/REPLACE with agree < thresh to REVIEW."""
    n = len(rows)
    auto = []
    rev = []
    for r in rows:
        d = r["v10_decision"]
        if d != "REVIEW" and thresh is not None:
            ok_scope = (scope == "ALL") or (scope == "REPLACE" and d == "REPLACE") or (scope == "CROWDED" and r["case"] == "crowded")
            if ok_scope and r["agree_qwen4_proposed"] < thresh:
                d = "REVIEW"
        if d == "REVIEW":
            rev.append(r)
        else:
            auto.append(r)
    auto_bad = sum(r["iou_proposed"] < BAD_IOU for r in auto)
    auto_gross = sum(r["iou_proposed"] < GROSS_IOU for r in auto)
    crowded_auto = [r for r in auto if r["case"] == "crowded"]
    crowded_bad = sum(r["iou_proposed"] < BAD_IOU for r in crowded_auto)
    return {
        "n": n,
        "review": len(rev),
        "review_rate": len(rev) / n if n else 0.0,
        "auto": len(auto),
        "auto_bad": auto_bad,
        "auto_bad_rate": auto_bad / len(auto) if auto else 0.0,
        "auto_gross": auto_gross,
        "crowded_auto": len(crowded_auto),
        "crowded_bad": crowded_bad,
        "auto_mean_iou": mean([r["iou_proposed"] for r in auto]) if auto else 0.0,
    }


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

    all_rows: list[dict[str, Any]] = []
    for s in ("fresh1", "fresh2"):
        all_rows.extend(
            run_set(
                s,
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
        )

    out_dir = V10 / "results"
    csv_path = out_dir / "track_d3_sam3_qwen4_crosscheck.csv"
    fields = ["set", "image", "case", "defect", "label", "v10_decision", "iou_proposed", "iou_qwen4", "agree_qwen4_proposed", "seconds"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r[k] for k in fields})

    L = [
        "# Track D3：SAM 3 × Qwen4 原生 0–1000 语义交叉核对（v10 fresh1 & fresh2）",
        "",
        f"配置：Qwen4 `{args.model}`（`reasoning_effort={args.reasoning_effort}`），对 `v10` 第一轮自动放行项（`KEEP` / `REPLACE`）做单图原生定位复核。",
        "",
    ]

    for s in ("fresh1", "fresh2"):
        sub = [r for r in all_rows if r["set"] == s]
        auto_sub = [r for r in sub if r["v10_decision"] != "REVIEW"]
        L += [
            f"## {s}（n = {len(sub)}，v10 自动放行 {len(auto_sub)}）",
            "",
            f"- 在自动放行的 {len(auto_sub)} 帧上：SAM 3 建议框均值 IoU = **{mean([r['iou_proposed'] for r in auto_sub]):.4f}**，Qwen4 原生框均值 IoU = **{mean([r['iou_qwen4'] for r in auto_sub]):.4f}**；Qwen4 复核耗时均值 {mean([r['seconds'] for r in auto_sub]):.2f} s/帧。",
            "",
            "| 规则 | 送人工 | 自动放行 | 自动放行坏框（IoU<0.75） | 大错（<0.50） | 拥挤场景坏框 | 自动放行均值 IoU |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        configs = [
            ("v10 基线（无交叉核对）", None, "ALL"),
            ("C1: agree < 0.65 → 送人工", 0.65, "ALL"),
            ("C1: agree < 0.70 → 送人工", 0.70, "ALL"),
            ("C1 (主阈值): agree < 0.75 → 送人工", 0.75, "ALL"),
            ("C1: agree < 0.80 → 送人工", 0.80, "ALL"),
            ("仅拥挤场景 agree < 0.75 → 送人工", 0.75, "CROWDED"),
        ]
        for title, th, sc in configs:
            m = eval_threshold(sub, th, sc)
            L.append(
                f"| {title} | {m['review_rate']:.1%} ({m['review']}/{m['n']}) | {m['auto']} | "
                f"**{m['auto_bad_rate']:.1%}** ({m['auto_bad']}/{m['auto']}) | {m['auto_gross']} | "
                f"{m['crowded_bad']}/{m['crowded_auto']} | {m['auto_mean_iou']:.3f} |"
            )
        L.append("")

    md_path = out_dir / "track_d3_sam3_qwen4_crosscheck.md"
    md_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
