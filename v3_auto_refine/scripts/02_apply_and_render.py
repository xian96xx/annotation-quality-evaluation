"""Apply VLM coordinate predictions with safety guardrails, render verify/compare images, and update SQLite.

Supports zero-API local_client JSON import (default) as well as optional Gemini/OpenAI API calls.
Never modifies v1 or v2 files.
"""

import argparse
import base64
import importlib.util
import json
import math
import os
import random
import re
import sqlite3
import sys
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

V3_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = V3_ROOT / "dataset"
BLIND_KEY_PATH = DATASET_DIR / "blind_key.json"
V3_DB = V3_ROOT / "results" / "accept_log.sqlite"
PROMPTS_DIR = V3_ROOT / "prompts"

BLIND_R1_DIR = DATASET_DIR / "blind_r1"
BLIND_ZB_DIR = DATASET_DIR / "blind_zerobox"
R2_A_DIR = DATASET_DIR / "trackA_r2"
BLIND_R2_A_DIR = DATASET_DIR / "blind_r2"
R1_B_DIR = DATASET_DIR / "trackB_r1"
BLIND_R1_B_DIR = DATASET_DIR / "blind_zb_r1"
R2_B_DIR = DATASET_DIR / "trackB_r2"
BLIND_R2_B_DIR = DATASET_DIR / "blind_zb_r2"

COMPARE_DIR = DATASET_DIR / "final_compare"
OVERLAY_DIR = DATASET_DIR / "final_overlay"
CONTEXT_DIR = DATASET_DIR / "final_context"


def load_prep():
    spec = importlib.util.spec_from_file_location(
        "v3_prep", Path(__file__).resolve().parent / "01_prepare_refine_set.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_json_obj(raw_text: str) -> tuple[dict | None, str]:
    if not raw_text or not raw_text.strip():
        return None, "Empty response"
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    cand = fence.group(1) if fence else cleaned
    if not cand.startswith("{"):
        s, e = cand.find("{"), cand.rfind("}")
        if s != -1 and e > s:
            cand = cand[s : e + 1]
    try:
        obj = json.loads(cand)
        return (obj, "") if isinstance(obj, dict) else (None, "JSON is not an object")
    except json.JSONDecodeError as exc:
        return None, f"JSON decode error: {exc}"


def box_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return round(inter / denom, 4) if denom > 0 else 0.0


def center_distance(a: list[float], b: list[float]) -> float:
    acx, acy = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    bcx, bcy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    return round(math.hypot(acx - bcx, acy - bcy), 2)


def validate_and_map_box(
    box_100,
    crop_box: list[int],
    img_w: int,
    img_h: int,
    fallback_bbox: list[float],
    prep,
    min_px: float = 6.0,
) -> tuple[list[float], str]:
    """Validate 0..100 box and back-project to original image pixels with geometry guardrails."""
    if not (isinstance(box_100, (list, tuple)) and len(box_100) == 4):
        return fallback_bbox, "guardrail_fallback:invalid_box_format"
    try:
        vals = [float(v) for v in box_100]
    except (TypeError, ValueError):
        return fallback_bbox, "guardrail_fallback:non_numeric"
    if not all(math.isfinite(v) for v in vals):
        return fallback_bbox, "guardrail_fallback:non_finite"
    x1, y1, x2, y2 = vals
    if not (0.0 <= x1 < x2 <= 100.0 and 0.0 <= y1 < y2 <= 100.0):
        return fallback_bbox, f"guardrail_fallback:out_of_ruler_range({vals})"

    mapped = prep.bbox_100_to_px(vals, crop_box, img_w, img_h)
    bw, bh = mapped[2] - mapped[0], mapped[3] - mapped[1]
    if bw < min_px or bh < min_px:
        return fallback_bbox, f"guardrail_fallback:collapsed_box({bw:.1f}x{bh:.1f}px)"

    fb_area = max(1.0, (fallback_bbox[2] - fallback_bbox[0]) * (fallback_bbox[3] - fallback_bbox[1]))
    new_area = bw * bh
    ratio = new_area / fb_area
    if ratio < 0.12 or ratio > 5.0:
        return fallback_bbox, f"guardrail_fallback:extreme_area_ratio({ratio:.2f}x)"

    return mapped, "ok"


def compute_geometry_metrics(orig_bbox: list[float], final_bbox: list[float]) -> dict:
    orig_area = max(1.0, (orig_bbox[2] - orig_bbox[0]) * (orig_bbox[3] - orig_bbox[1]))
    new_area = max(0.0, (final_bbox[2] - final_bbox[0]) * (final_bbox[3] - final_bbox[1]))
    return {
        "delta_l": round(final_bbox[0] - orig_bbox[0], 1),
        "delta_t": round(final_bbox[1] - orig_bbox[1], 1),
        "delta_r": round(final_bbox[2] - orig_bbox[2], 1),
        "delta_b": round(final_bbox[3] - orig_bbox[3], 1),
        "area_ratio": round(new_area / orig_area, 4),
        "iou_with_orig": box_iou(orig_bbox, final_bbox),
        "center_shift_px": center_distance(orig_bbox, final_bbox),
    }


def render_final_acceptance_images(
    orig_rgb: Image.Image,
    crop_box: list[int],
    orig_bbox: list[float],
    final_bbox: list[float] | None,
    case_id: str,
    prep,
) -> tuple[str, str, str]:
    """Generate 3-panel compare, red-vs-green overlay, and full-frame context locator images."""
    for d in (COMPARE_DIR, OVERLAY_DIR, CONTEXT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # Ensure crop_box covers both orig_bbox and final_bbox cleanly for visual acceptance
    if not crop_box:
        crop_box = prep.compute_square_crop(orig_bbox, orig_rgb.width, orig_rgb.height)
    else:
        # Union crop if final_bbox moved slightly outside initial crop
        boxes = [orig_bbox] + ([final_bbox] if final_bbox else [])
        ux1 = min(b[0] for b in boxes)
        uy1 = min(b[1] for b in boxes)
        ux2 = max(b[2] for b in boxes)
        uy2 = max(b[3] for b in boxes)
        if ux1 < crop_box[0] or uy1 < crop_box[1] or ux2 > crop_box[2] or uy2 > crop_box[3]:
            crop_box = prep.compute_square_crop([ux1, uy1, ux2, uy2], orig_rgb.width, orig_rgb.height)

    tile_sz = 420
    clean = orig_rgb.crop(tuple(crop_box)).resize((tile_sz, tile_sz), Image.Resampling.BICUBIC)
    cw, ch = max(1.0, crop_box[2] - crop_box[0]), max(1.0, crop_box[3] - crop_box[1])

    def to_tile_rect(b):
        x1 = max(0, min(tile_sz - 1, round((b[0] - crop_box[0]) / cw * (tile_sz - 1))))
        y1 = max(0, min(tile_sz - 1, round((b[1] - crop_box[1]) / ch * (tile_sz - 1))))
        x2 = max(x1 + 1, min(tile_sz - 1, round((b[2] - crop_box[0]) / cw * (tile_sz - 1))))
        y2 = max(y1 + 1, min(tile_sz - 1, round((b[3] - crop_box[1]) / ch * (tile_sz - 1))))
        return (x1, y1, x2, y2)

    orig_tile = clean.copy()
    od = ImageDraw.Draw(orig_tile)
    prep.draw_dashed_rect(od, to_tile_rect(orig_bbox), color=(255, 59, 48), dash=7, gap=4)

    ai_tile = clean.copy()
    ad = ImageDraw.Draw(ai_tile)
    font = prep.load_font(14)
    if final_bbox is not None:
        ad.rectangle(to_tile_rect(final_bbox), outline=(0, 230, 118), width=2)
    else:
        ad.text((14, tile_sz // 2 - 10), "Stage 1: Not Found (Honest Abstain)", fill=(250, 204, 21), font=font)

    overlay_tile = clean.copy()
    ovd = ImageDraw.Draw(overlay_tile)
    prep.draw_dashed_rect(ovd, to_tile_rect(orig_bbox), color=(255, 59, 48), dash=7, gap=4)
    if final_bbox is not None:
        ovd.rectangle(to_tile_rect(final_bbox), outline=(0, 230, 118), width=2)

    # 1. Three-panel compare image: Clean | Original (Red) | AI Final (Green)
    hdr = 28
    gap = 6
    comp = Image.new("RGB", (tile_sz * 3 + gap * 2, tile_sz + hdr), (22, 27, 34))
    cd = ImageDraw.Draw(comp)
    for i, (title, tile, col) in enumerate(
        [
            ("1. Clean 1.6x Crop (No Box)", clean, (226, 232, 240)),
            ("2. Original Box (Red Dashed)", orig_tile, (252, 165, 165)),
            ("3. AI Final Box (Green Solid)", ai_tile, (134, 239, 172)),
        ]
    ):
        x = i * (tile_sz + gap)
        cd.text((x + 8, 6), title, fill=col, font=font)
        comp.paste(tile, (x, hdr))
    comp_path = COMPARE_DIR / f"{case_id}.jpg"
    comp.save(comp_path, quality=94)

    # 2. Side-by-side overlay image: Clean | Red vs Green Overlay
    ov = Image.new("RGB", (tile_sz * 2 + gap, tile_sz + hdr), (22, 27, 34))
    ov_draw = ImageDraw.Draw(ov)
    ov_draw.text((8, 6), "Clean 1.6x Crop", fill=(226, 232, 240), font=font)
    ov_draw.text((tile_sz + gap + 8, 6), "Overlay: Red(Orig) vs Green(AI Final)", fill=(134, 239, 172), font=font)
    ov.paste(clean, (0, hdr))
    ov.paste(overlay_tile, (tile_sz + gap, hdr))
    ov_path = OVERLAY_DIR / f"{case_id}.jpg"
    ov.save(ov_path, quality=94)

    # 3. Full-frame context thumbnail with red + green boxes
    tw = 640
    scale = tw / orig_rgb.width
    th = max(1, round(orig_rgb.height * scale))
    ctx = orig_rgb.resize((tw, th), Image.Resampling.LANCZOS)
    ctx_d = ImageDraw.Draw(ctx)

    def to_ctx(b):
        return [
            max(0, min(tw - 1, round(b[0] * scale))),
            max(0, min(th - 1, round(b[1] * scale))),
            max(1, min(tw - 1, round(b[2] * scale))),
            max(1, min(th - 1, round(b[3] * scale))),
        ]

    ctx_d.rectangle(to_ctx(orig_bbox), outline=(255, 59, 48), width=2)
    if final_bbox is not None:
        ctx_d.rectangle(to_ctx(final_bbox), outline=(0, 230, 118), width=2)
    ctx_path = CONTEXT_DIR / f"{case_id}.jpg"
    ctx.save(ctx_path, quality=92)

    return (
        comp_path.relative_to(V3_ROOT).as_posix(),
        ov_path.relative_to(V3_ROOT).as_posix(),
        ctx_path.relative_to(V3_ROOT).as_posix(),
    )


def call_external_api(provider: str, model: str, prompt: str, img_path: Path, timeout: int = 60) -> str:
    """Optional overseas API runner (Gemini / OpenAI-compatible)."""
    img_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    if provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            sys.exit("Error: GEMINI_API_KEY not set (or use --provider local_client).")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}}]}],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"]).strip()
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        sys.exit("Error: OPENAI_API_KEY not set (or use --provider local_client).")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    payload = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"]).strip()


def resolve_stage_items(raw_map: dict, alias_to_case: dict[str, str]) -> dict[str, dict]:
    """Allow importing keyed by either blind alias (sample_01) or explicit case_id."""
    resolved = {}
    for k, val in raw_map.items():
        cid = alias_to_case.get(k, k)
        resolved[cid] = val
    return resolved


def apply_round1(conn: sqlite3.Connection, results_by_case: dict[str, dict], track: str, seed: int, prep, key_doc: dict):
    r2_dir = R2_A_DIR if track == "track_A" else R2_B_DIR
    blind_dir = BLIND_R2_A_DIR if track == "track_A" else BLIND_R2_B_DIR
    blind_key_name = "blind_r2" if track == "track_A" else "blind_zb_r2"
    prefix = "sample_" if track == "track_A" else "zbr2_"

    r2_dir.mkdir(parents=True, exist_ok=True)
    blind_dir.mkdir(parents=True, exist_ok=True)

    rendered_cases = []
    for cid, obj in results_by_case.items():
        row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (cid,)).fetchone()
        if row is None:
            continue
        orig_bbox = json.loads(row["orig_bbox_json"])
        crop_box = json.loads(row["crop_box_json"])
        # For Track B, fallback is Stage 1 coarse box; for Track A, original box
        fallback = json.loads(row["zb_stage1_bbox_json"]) if (track == "track_B" and row["zb_stage1_bbox_json"]) else orig_bbox

        action = str(obj.get("action", "keep")).strip().lower()
        conf = str(obj.get("confidence", "")).strip().lower()
        reason = str(obj.get("reason", "")).strip()

        if action == "keep":
            r1_bbox = fallback
            gnote = "ok(keep)"
        else:
            r1_bbox, gnote = validate_and_map_box(
                obj.get("refined_box_100"), crop_box, row["img_width"], row["img_height"], fallback, prep
            )

        conn.execute(
            """
            UPDATE cases SET
                r1_action = ?, r1_bbox_json = ?, r1_conf = ?, r1_reason = ?, r1_raw = ?, guardrail_note = ?
            WHERE case_id = ?
            """,
            (action, json.dumps(r1_bbox), conf, reason, json.dumps(obj, ensure_ascii=False), gnote, cid),
        )

        # Render Round 2 green-box verification image
        with Image.open(row["image_path"]) as raw:
            rgb = raw.convert("RGB")
            r1_100 = prep.bbox_px_to_100(r1_bbox, crop_box)
            out_r2 = r2_dir / f"{cid}.jpg"
            prep.render_side_by_side_ruler(
                rgb,
                crop_box,
                box_100=r1_100,
                box_color=(0, 230, 118, 245),
                dashed=False,
                left_title="Left: Clean 1.6x Crop (No Box)",
                out_path=out_r2,
            )
        rendered_cases.append(cid)

    conn.commit()

    # Independently shuffle Round 2 blind directory (never print alias->case_id mapping!)
    rng = random.Random(seed + (9001 if track == "track_A" else 19001))
    shuffled = list(rendered_cases)
    rng.shuffle(shuffled)
    bmap = {}
    for i, cid in enumerate(shuffled, 1):
        alias = f"{prefix}{i:02d}"
        (blind_dir / f"{alias}.jpg").write_bytes((r2_dir / f"{cid}.jpg").read_bytes())
        bmap[alias] = cid
    key_doc[blind_key_name] = bmap
    BLIND_KEY_PATH.write_text(json.dumps(key_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{track} Round 1] Applied {len(rendered_cases)} boxes & rendered shuffled Round 2 verify images -> {blind_dir}")


def apply_round2(conn: sqlite3.Connection, results_by_case: dict[str, dict], track: str, prep):
    updated = 0
    for cid, obj in results_by_case.items():
        row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (cid,)).fetchone()
        if row is None:
            continue
        orig_bbox = json.loads(row["orig_bbox_json"])
        crop_box = json.loads(row["crop_box_json"])
        r1_bbox = json.loads(row["r1_bbox_json"])

        action = str(obj.get("action", "pass")).strip().lower()
        conf = str(obj.get("confidence", "")).strip().lower()
        reason = str(obj.get("reason", "")).strip()

        base_gnote = (row["guardrail_note"] or "ok").split(";r2:", 1)[0]
        if action == "pass":
            final_bbox = r1_bbox
            gnote = base_gnote
        else:
            final_bbox, g2 = validate_and_map_box(
                obj.get("final_box_100"), crop_box, row["img_width"], row["img_height"], r1_bbox, prep
            )
            gnote = f"{base_gnote};r2:{g2}" if base_gnote else g2

        metrics = compute_geometry_metrics(orig_bbox, final_bbox)
        with Image.open(row["image_path"]) as raw:
            rgb = raw.convert("RGB")
            comp_p, ov_p, ctx_p = render_final_acceptance_images(rgb, crop_box, orig_bbox, final_bbox, cid, prep)

        conn.execute(
            """
            UPDATE cases SET
                r2_action = ?, final_bbox_json = ?, r2_conf = ?, r2_reason = ?, r2_raw = ?,
                guardrail_note = ?,
                delta_l = ?, delta_t = ?, delta_r = ?, delta_b = ?,
                area_ratio = ?, iou_with_orig = ?, center_shift_px = ?,
                compare_path = ?, overlay_path = ?, context_path = ?
            WHERE case_id = ?
            """,
            (
                action,
                json.dumps(final_bbox),
                conf,
                reason,
                json.dumps(obj, ensure_ascii=False),
                gnote,
                metrics["delta_l"],
                metrics["delta_t"],
                metrics["delta_r"],
                metrics["delta_b"],
                metrics["area_ratio"],
                metrics["iou_with_orig"],
                metrics["center_shift_px"],
                comp_p,
                ov_p,
                ctx_p,
                cid,
            ),
        )
        updated += 1
    conn.commit()
    print(f"[{track} Round 2] Finalized {updated} cases & rendered Red-vs-Green acceptance visuals.")


def apply_track_b_stage1(conn: sqlite3.Connection, results_by_case: dict[str, dict], seed: int, prep, key_doc: dict):
    R1_B_DIR.mkdir(parents=True, exist_ok=True)
    BLIND_R1_B_DIR.mkdir(parents=True, exist_ok=True)
    found_cases = []
    abstained = 0

    for cid, obj in results_by_case.items():
        row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (cid,)).fetchone()
        if row is None:
            continue
        orig_bbox = json.loads(row["orig_bbox_json"])
        found = bool(obj.get("found"))
        desc = str(obj.get("object_desc", "")).strip()
        reason = str(obj.get("reason", "")).strip()
        full_crop = [0, 0, row["img_width"], row["img_height"]]

        if found and obj.get("coarse_box_100"):
            coarse_px = prep.bbox_100_to_px([float(v) for v in obj["coarse_box_100"]], full_crop, row["img_width"], row["img_height"])
            s1_iou = box_iou(orig_bbox, coarse_px)
            crop_box = prep.compute_square_crop(coarse_px, row["img_width"], row["img_height"], prep.EXPAND_FACTOR)
            coarse_100 = prep.bbox_px_to_100(coarse_px, crop_box)

            with Image.open(row["image_path"]) as raw:
                rgb = raw.convert("RGB")
                prep.render_side_by_side_ruler(
                    rgb,
                    crop_box,
                    box_100=coarse_100,
                    box_color=(255, 52, 48, 240),
                    dashed=True,
                    left_title="Left: Clean 1.6x Crop (Stage 1 Coarse)",
                    out_path=R1_B_DIR / f"{cid}.jpg",
                )

            conn.execute(
                """
                UPDATE cases SET
                    zb_found = 1, zb_stage1_bbox_json = ?, zb_stage1_iou = ?,
                    zb_stage1_desc = ?, zb_stage1_raw = ?, crop_box_json = ?
                WHERE case_id = ?
                """,
                (json.dumps(coarse_px), s1_iou, desc, json.dumps(obj, ensure_ascii=False), json.dumps(crop_box), cid),
            )
            found_cases.append(cid)
        else:
            abstained += 1
            with Image.open(row["image_path"]) as raw:
                rgb = raw.convert("RGB")
                comp_p, ov_p, ctx_p = render_final_acceptance_images(rgb, [], orig_bbox, None, cid, prep)
            conn.execute(
                """
                UPDATE cases SET
                    zb_found = 0, zb_stage1_bbox_json = '', zb_stage1_iou = 0.0,
                    zb_stage1_desc = ?, zb_stage1_raw = ?,
                    r1_action = 'abstain', r2_action = 'abstain', r2_reason = ?,
                    guardrail_note = 'stage1_not_found',
                    compare_path = ?, overlay_path = ?, context_path = ?
                WHERE case_id = ?
                """,
                (desc, json.dumps(obj, ensure_ascii=False), reason, comp_p, ov_p, ctx_p, cid),
            )

    conn.commit()

    rng = random.Random(seed + 42424)
    shuffled = list(found_cases)
    rng.shuffle(shuffled)
    bmap = {}
    for i, cid in enumerate(shuffled, 1):
        alias = f"zbr1_{i:02d}"
        (BLIND_R1_B_DIR / f"{alias}.jpg").write_bytes((R1_B_DIR / f"{cid}.jpg").read_bytes())
        bmap[alias] = cid
    key_doc["blind_zb_r1"] = bmap
    BLIND_KEY_PATH.write_text(json.dumps(key_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[track_B Stage 1] Found={len(found_cases)}, Abstained={abstained} -> Stage 2 ruler crops in {BLIND_R1_B_DIR}")


def main():
    ap = argparse.ArgumentParser(description="Apply v3_auto_refine predictions, guardrails, and render visuals.")
    ap.add_argument("--stage", required=True, choices=["trackA_r1", "trackA_r2", "trackB_s1", "trackB_r1", "trackB_r2"])
    ap.add_argument("--provider", choices=["local_client", "gemini", "openai"], default="local_client")
    ap.add_argument("--import-json", type=Path, default=None, help="[local_client] JSON file with stage results.")
    ap.add_argument("--model", type=str, default=None, help="[gemini/openai] Model name override.")
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()

    prep = load_prep()
    key_doc = json.loads(BLIND_KEY_PATH.read_text(encoding="utf-8")) if BLIND_KEY_PATH.exists() else {}

    stage_meta = {
        "trackA_r1": ("blind_r1", BLIND_R1_DIR, PROMPTS_DIR / "refine_round1_prompt.md"),
        "trackA_r2": ("blind_r2", BLIND_R2_A_DIR, PROMPTS_DIR / "refine_round2_verify_prompt.md"),
        "trackB_s1": ("blind_zerobox", BLIND_ZB_DIR, PROMPTS_DIR / "zero_box_stage1_prompt.md"),
        "trackB_r1": ("blind_zb_r1", BLIND_R1_B_DIR, PROMPTS_DIR / "refine_round1_prompt.md"),
        "trackB_r2": ("blind_zb_r2", BLIND_R2_B_DIR, PROMPTS_DIR / "refine_round2_verify_prompt.md"),
    }
    alias_key, img_dir, prompt_file = stage_meta[args.stage]
    alias_map = key_doc.get(alias_key, {})

    if args.provider == "local_client":
        if not args.import_json or not args.import_json.exists():
            sys.exit(f"Error: --import-json required for local_client stage {args.stage}.")
        raw_doc = json.loads(args.import_json.read_text(encoding="utf-8-sig"))
        raw_results = raw_doc.get("results", raw_doc)
    else:
        model = args.model or os.environ.get("VLM_MODEL", "").strip() or ("gemini-2.5-flash" if args.provider == "gemini" else "gpt-4o")
        prompt_text = prompt_file.read_text(encoding="utf-8")
        raw_results = {}
        for alias in sorted(alias_map):
            raw_txt = call_external_api(args.provider, model, prompt_text, img_dir / f"{alias}.jpg")
            obj, err = parse_json_obj(raw_txt)
            if obj is None:
                print(f"  [WARN] {alias} parse failed: {err}")
                obj = {"action": "keep" if "r1" in args.stage else "pass", "found": False, "reason": err}
            raw_results[alias] = obj

    by_case = resolve_stage_items(raw_results, alias_map)
    conn = sqlite3.connect(V3_DB)
    conn.row_factory = sqlite3.Row
    try:
        if args.stage == "trackA_r1":
            apply_round1(conn, by_case, "track_A", args.seed, prep, key_doc)
        elif args.stage == "trackA_r2":
            apply_round2(conn, by_case, "track_A", prep)
        elif args.stage == "trackB_s1":
            apply_track_b_stage1(conn, by_case, args.seed, prep, key_doc)
        elif args.stage == "trackB_r1":
            apply_round1(conn, by_case, "track_B", args.seed, prep, key_doc)
        elif args.stage == "trackB_r2":
            apply_round2(conn, by_case, "track_B", prep)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
