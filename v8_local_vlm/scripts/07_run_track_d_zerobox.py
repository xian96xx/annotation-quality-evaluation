"""Track D2: Evaluate Qwen4 native 0-1000 two-stage zero-box localization (S1 full-frame -> R1 1.6x crop) on v8 drone zero-box tasks."""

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

from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent
V8 = SCRIPTS_DIR.parent
REPO = V8.parent

sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(REPO / "v5_prod_pipeline"))

from lvlm_common import SETS, TINY_PX, gt_path, iou, mean, short_side  # noqa: E402
from aqe_pipeline import geometry as geo  # noqa: E402
from aqe_pipeline import io_formats as iof  # noqa: E402
from aqe_pipeline import render  # noqa: E402
from aqe_pipeline.engine import parse_json_obj  # noqa: E402

_SPEC_05 = importlib.util.spec_from_file_location("run_basalt_r1_05", SCRIPTS_DIR / "05_run_basalt_r1.py")
_MOD_05 = importlib.util.module_from_spec(_SPEC_05)
_SPEC_05.loader.exec_module(_MOD_05)

_SPEC_06 = importlib.util.spec_from_file_location("run_basalt_native_06", SCRIPTS_DIR / "06_run_basalt_native_r1.py")
_MOD_06 = importlib.util.module_from_spec(_SPEC_06)
_SPEC_06.loader.exec_module(_MOD_06)

_call_basalt = _MOD_05._call_basalt
render_single_crop = _MOD_06.render_single_crop
build_native_prompt = _MOD_06.build_native_prompt

BASELINE_CSV = V8 / "results" / "gemma4-12b-it-q4_K_M_think-off_e1_vs_claude.csv"


def _encode_fullframe_jpeg(img: Image.Image, max_w: int = 1280, max_h: int = 720) -> bytes:
    scale = min(1.0, max_w / img.width, max_h / img.height)
    if scale < 1.0:
        resized = img.resize((int(round(img.width * scale)), int(round(img.height * scale))), Image.Resampling.BICUBIC)
    else:
        resized = img
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _encode_crop_jpeg(tile: Image.Image) -> bytes:
    buf = io.BytesIO()
    tile.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def build_s1_prompt(label: str) -> str:
    return (
        f"You are inspecting a full-frame image to locate any `{label}` object.\n"
        f"Task:\n"
        f"1. Determine whether `{label}` is visible anywhere in the image (`found`: true or false).\n"
        f"2. If found, output its bounding box `bbox_2d` in standard 0-1000 normalized image coordinates "
        f"[x1, y1, x2, y2] (where 0 is top/left edge and 1000 is bottom/right edge).\n"
        f"3. If not found, set `bbox_2d` to null.\n\n"
        f"Output strictly ONE valid JSON object with no extra text:\n"
        f"{{\"found\": true | false, \"bbox_2d\": [x1, y1, x2, y2] | null, "
        f"\"confidence\": \"high\" | \"medium\" | \"low\", \"reason\": \"brief explanation\"}}"
    )


def load_zerobox_items() -> list[dict[str, Any]]:
    baseline: dict[tuple[str, str], dict[str, str]] = {}
    with BASELINE_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("mode") == "zero_box":
                baseline[(r["set"], r["image"])] = r

    items: list[dict[str, Any]] = []
    for name in ("drone", "drone2"):
        module = SETS[name]
        gt = json.loads(gt_path(name).read_text(encoding="utf-8"))
        tasks = iof.read_tasks_csv(REPO / module / "data" / name / "input" / "tasks.csv")
        img_dir = REPO / module / "data" / name / "input" / "images"
        for t in tasks:
            img_name = Path(t["image"]).name
            g = gt[img_name]
            gb = [float(v) for v in g["gt_bbox"]]
            base_r = baseline.get((name, img_name), {})
            items.append(
                {
                    "set": name,
                    "image": img_name,
                    "img_path": img_dir / img_name,
                    "label": t["label"],
                    "gt_bbox": gb,
                    "gt_short": round(short_side(gb), 1),
                    "nontiny": short_side(gb) >= TINY_PX,
                    "c_iou_s1": float(base_r["c_iou_s1"]) if base_r.get("c_iou_s1") else None,
                    "c_iou_r1": float(base_r["c_iou_r1"]) if base_r.get("c_iou_r1") else None,
                    "c_iou_e1": float(base_r["c_iou_e1"]) if base_r.get("c_iou_e1") else None,
                    "gem_iou_r1": float(base_r["l_iou_r1"]) if base_r.get("l_iou_r1") else None,
                }
            )
    return items


def run_arm(
    items: list[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    reasoning_effort: str,
    max_tokens: int,
    timeout: int,
    cache_path: Path,
) -> list[dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[f"{rec['stage']}|{rec['set']}|{rec['image']}"] = rec

    rows: list[dict[str, Any]] = []
    with cache_path.open("a", encoding="utf-8") as cfh:
        for idx, it in enumerate(items, start=1):
            im = render.load_image(it["img_path"])
            w, h = im.size

            s1_key = f"S1|{it['set']}|{it['image']}"
            if s1_key in cached:
                s1_raw = cached[s1_key]["raw_text"]
                s1_sec = float(cached[s1_key]["seconds"])
            else:
                s1_bytes = _encode_fullframe_jpeg(im)
                s1_raw, s1_sec, s1_usage = _call_basalt(
                    base_url,
                    api_key,
                    model,
                    build_s1_prompt(it["label"]),
                    s1_bytes,
                    reasoning_effort=reasoning_effort,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
                cfh.write(
                    json.dumps(
                        {
                            "stage": "S1",
                            "set": it["set"],
                            "image": it["image"],
                            "seconds": round(s1_sec, 3),
                            "usage": s1_usage,
                            "raw_text": s1_raw,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                cfh.flush()

            s1_clean = re.sub(r"<think>.*?</think>", "", s1_raw, flags=re.DOTALL | re.IGNORECASE).strip()
            s1_obj, _ = parse_json_obj(s1_clean)
            s1_found = bool(s1_obj and s1_obj.get("found"))
            s1_box: list[float] | None = None
            if s1_found and isinstance(s1_obj.get("bbox_2d"), (list, tuple)) and len(s1_obj["bbox_2d"]) == 4:
                try:
                    b100 = [float(v) / 10.0 for v in s1_obj["bbox_2d"]]
                    if geo.validate_ruler_box(b100) is not None:
                        s1_box = geo.bbox_100_to_px(b100, [0, 0, w, h], w, h)
                except (TypeError, ValueError):
                    s1_box = None
            if s1_box is None:
                s1_found = False

            iou_s1 = iou(s1_box, it["gt_bbox"]) if s1_box else 0.0
            r1_box = s1_box
            r1_sec = 0.0
            r1_note = "not_found"

            if s1_found and s1_box is not None:
                crop = geo.compute_square_crop(s1_box, w, h)
                r1_key = f"R1|{it['set']}|{it['image']}"
                if r1_key in cached:
                    r1_raw = cached[r1_key]["raw_text"]
                    r1_sec = float(cached[r1_key]["seconds"])
                else:
                    tile = render_single_crop(im, crop, s1_box)
                    cand_1000 = [int(round(v * 10.0)) for v in geo.bbox_px_to_100(s1_box, crop)]
                    r1_raw, r1_sec, r1_usage = _call_basalt(
                        base_url,
                        api_key,
                        model,
                        build_native_prompt(it["label"], cand_1000),
                        _encode_crop_jpeg(tile),
                        reasoning_effort=reasoning_effort,
                        max_tokens=max_tokens,
                        timeout=timeout,
                    )
                    cfh.write(
                        json.dumps(
                            {
                                "stage": "R1",
                                "set": it["set"],
                                "image": it["image"],
                                "seconds": round(r1_sec, 3),
                                "usage": r1_usage,
                                "raw_text": r1_raw,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    cfh.flush()

                r1_clean = re.sub(r"<think>.*?</think>", "", r1_raw, flags=re.DOTALL | re.IGNORECASE).strip()
                r1_obj, r1_err = parse_json_obj(r1_clean)
                if r1_obj is None:
                    r1_note = f"parse_error({r1_err})"
                else:
                    act = str(r1_obj.get("action", "keep")).strip().lower()
                    if act == "keep":
                        r1_note = "ok(keep)"
                    elif act == "refine" and isinstance(r1_obj.get("bbox_2d"), (list, tuple)) and len(r1_obj["bbox_2d"]) == 4:
                        try:
                            b100_r1 = [float(v) / 10.0 for v in r1_obj["bbox_2d"]]
                            r1_box, r1_note = geo.validate_and_map_box(b100_r1, crop, w, h, s1_box)
                        except (TypeError, ValueError):
                            r1_note = "guardrail_fallback:non_numeric"
                    else:
                        r1_note = "guardrail_fallback:invalid"

            iou_r1 = iou(r1_box, it["gt_bbox"]) if r1_box else 0.0
            print(
                f"[{reasoning_effort} {idx}/{len(items)}] {it['set']}/{it['image']} "
                f"(short={it['gt_short']}, nontiny={it['nontiny']}): "
                f"s1={iou_s1:.3f} -> r1={iou_r1:.3f} (claude_r1={it['c_iou_r1']}, {r1_note}, {s1_sec + r1_sec:.2f}s)",
                flush=True,
            )
            rows.append(
                {
                    "arm": reasoning_effort,
                    "set": it["set"],
                    "image": it["image"],
                    "gt_short": it["gt_short"],
                    "nontiny": it["nontiny"],
                    "s1_found": s1_found,
                    "qwen4_iou_s1": iou_s1,
                    "qwen4_iou_r1": iou_r1,
                    "c_iou_s1": it["c_iou_s1"],
                    "c_iou_r1": it["c_iou_r1"],
                    "gem_iou_r1": it["gem_iou_r1"],
                    "r1_note": r1_note,
                    "total_s": round(s1_sec + r1_sec, 2),
                }
            )
    return rows


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "not-needed"))
    ap.add_argument("--model", default="qwen4-35b-a3b")
    args = ap.parse_args()

    items = load_zerobox_items()
    all_rows: list[dict[str, Any]] = []
    for eff, max_tok in (("none", 1024), ("high", 4096)):
        cache = V8 / "runs" / f"track_d2_zerobox_{eff}.jsonl"
        all_rows.extend(
            run_arm(
                items,
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                reasoning_effort=eff,
                max_tokens=max_tok,
                timeout=300,
                cache_path=cache,
            )
        )

    out_dir = V8 / "results"
    csv_path = out_dir / "track_d2_zerobox.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    L = [
        "# Track D2：Qwen4 原生 0–1000 两阶段零框定位（S1 全图找目标 → R1 1.6× 裁切精修）",
        "",
        "数据：`v8` 无人机零框集（`drone` + `drone2`，共 12 题：8 道非超小 `gt_short ≥ 35 px` + 4 道超小目标）。",
        "",
        "## 非超小主集汇总（n = 8）",
        "",
        "| 模型 / 模式 | S1 找到 | S1 均值 IoU | R1 均值 IoU | IoU≥0.75 | 均值耗时 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    nt_none = [r for r in all_rows if r["arm"] == "none" and r["nontiny"]]
    nt_high = [r for r in all_rows if r["arm"] == "high" and r["nontiny"]]
    L.append(
        f"| Claude（历史标尺 S1→R1） | 8/8 | {mean([r['c_iou_s1'] for r in nt_none]):.4f} | "
        f"{mean([r['c_iou_r1'] for r in nt_none]):.4f} | {sum(r['c_iou_r1'] >= 0.75 for r in nt_none)}/8 | — |"
    )
    L.append(
        f"| Gemma 4 12B（历史标尺） | — | — | {mean([r['gem_iou_r1'] for r in nt_none]):.4f} | "
        f"{sum(r['gem_iou_r1'] >= 0.75 for r in nt_none)}/8 | — |"
    )
    for label, sub in (("Qwen4 原生 0–1000（关思考 none）", nt_none), ("Qwen4 原生 0–1000（开思考 high）", nt_high)):
        L.append(
            f"| {label} | {sum(r['s1_found'] for r in sub)}/8 | {mean([r['qwen4_iou_s1'] for r in sub]):.4f} | "
            f"{mean([r['qwen4_iou_r1'] for r in sub]):.4f} | {sum(r['qwen4_iou_r1'] >= 0.75 for r in sub)}/8 | "
            f"{mean([r['total_s'] for r in sub]):.2f} s |"
        )

    L += ["", "## 全量 12 题明细（含 4 道超小目标）", "", "| 模式 | 集/图 | 短边 | 非超小 | S1 IoU | R1 IoU | Claude R1 | Gemma R1 | 耗时 |", "|---|---|---:|:---:|---:|---:|---:|---:|---:|"]
    for r in all_rows:
        L.append(
            f"| {r['arm']} | {r['set']}/{r['image']} | {r['gt_short']:.1f} | {'Y' if r['nontiny'] else 'N'} | "
            f"{r['qwen4_iou_s1']:.3f} | {r['qwen4_iou_r1']:.3f} | "
            f"{'-' if r['c_iou_r1'] is None else f'{r['c_iou_r1']:.3f}'} | "
            f"{'-' if r['gem_iou_r1'] is None else f'{r['gem_iou_r1']:.3f}'} | {r['total_s']:.2f}s |"
        )

    md_path = out_dir / "track_d2_zerobox.md"
    md_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
