"""Apply v4 blind predictions with guardrails, score against true GT, triage anomalies, and render visuals.

Supports importing one or more batch JSON files (--import-json f1.json f2.json ...) for zero-API
local_client blind workflows, as well as optional Gemini/OpenAI API calls.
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

V4_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = V4_ROOT / "dataset"
BLIND_KEY_PATH = DATASET_DIR / "blind_key.json"
V4_DB = V4_ROOT / "results" / "bench_log.sqlite"
PROMPTS_DIR = V4_ROOT / "prompts"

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
        "v4_prep", Path(__file__).resolve().parent / "01_prepare_multidataset.py"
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
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = aa + ab - inter
    return round(inter / denom, 4) if denom > 0 else 0.0


def center_distance(a: list[float], b: list[float]) -> float:
    return round(
        math.hypot((a[0] + a[2]) / 2.0 - (b[0] + b[2]) / 2.0, (a[1] + a[3]) / 2.0 - (b[1] + b[3]) / 2.0),
        2,
    )


def validate_and_map_box(
    box_100,
    crop_box: list[int],
    img_w: int,
    img_h: int,
    fallback_bbox: list[float],
    prep,
    min_px: float = 6.0,
) -> tuple[list[float], str]:
    """Validate 0..100 coordinates and back-project to image pixels with strict safety guardrails."""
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
    ratio = (bw * bh) / fb_area
    if ratio < 0.12 or ratio > 5.0:
        return fallback_bbox, f"guardrail_fallback:extreme_area_ratio({ratio:.2f}x)"

    return mapped, "ok"


def compute_triage_flag(
    track: str,
    defect_type: str,
    has_gt: bool,
    guardrail_note: str,
    iou_after: float | None,
    delta_iou: float | None,
    iou_with_orig: float | None,
    zb_found: int | None,
) -> tuple[int, str]:
    """Automatically flag anomalies / high-disagreement / non-GT frames for priority human spot-checking."""
    reasons = []
    if "guardrail_fallback" in (guardrail_note or ""):
        reasons.append("护栏触发回退")
    if track == "track_B":
        if zb_found == 0:
            reasons.append("零框拒答/未命中")
        elif has_gt and iou_after is not None and iou_after < 0.68:
            reasons.append(f"零框对GT偏低(IoU={iou_after:.2f})")
        elif not has_gt and iou_with_orig is not None and iou_with_orig < 0.75:
            reasons.append(f"零框无GT高变化(IoU={iou_with_orig:.2f})")
    else:
        if has_gt:
            if defect_type == "clean_gt":
                if iou_after is not None and iou_after < 0.85:
                    reasons.append(f"干净对照退化(IoU={iou_after:.2f})")
            else:
                if delta_iou is not None and delta_iou <= 0.0:
                    reasons.append(f"精修未提升(ΔIoU={delta_iou:+.2f})")
                elif iou_after is not None and iou_after < 0.72:
                    reasons.append(f"精修后仍低于0.72(IoU={iou_after:.2f})")
        else:
            # USC real-box frames (no synthetic GT): triage frames with significant change for quick eye check
            if iou_with_orig is not None and iou_with_orig < 0.78:
                reasons.append(f"无GT真框显著改框(IoU={iou_with_orig:.2f})")
    return (1, "；".join(reasons)) if reasons else (0, "")


def draw_dotted_rect(draw: ImageDraw.ImageDraw, rect: tuple[float, float, float, float], color, step=4):
    x1, y1, x2, y2 = [int(round(v)) for v in rect]
    for x in range(x1, x2, step * 2):
        draw.line([(x, y1), (min(x + step, x2), y1)], fill=color, width=2)
        draw.line([(x, y2), (min(x + step, x2), y2)], fill=color, width=2)
    for y in range(y1, y2, step * 2):
        draw.line([(x1, y), (x1, min(y + step, y2))], fill=color, width=2)
        draw.line([(x2, y), (x2, min(y + step, y2))], fill=color, width=2)


def render_final_acceptance_images(
    orig_rgb: Image.Image,
    crop_box: list[int],
    orig_bbox: list[float],
    final_bbox: list[float] | None,
    gt_bbox: list[float] | None,
    case_id: str,
    target_class: str,
    prep,
) -> tuple[str, str, str]:
    """Render 3-panel compare, Red+Green+GT overlay, and full-frame context locator."""
    for d in (COMPARE_DIR, OVERLAY_DIR, CONTEXT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    boxes = [orig_bbox] + ([final_bbox] if final_bbox else []) + ([gt_bbox] if gt_bbox else [])
    ux1 = min(b[0] for b in boxes)
    uy1 = min(b[1] for b in boxes)
    ux2 = max(b[2] for b in boxes)
    uy2 = max(b[3] for b in boxes)
    if not crop_box or ux1 < crop_box[0] or uy1 < crop_box[1] or ux2 > crop_box[2] or uy2 > crop_box[3]:
        crop_box = prep.compute_square_crop([ux1, uy1, ux2, uy2], orig_rgb.width, orig_rgb.height)

    tile_sz = 420
    header_h = 28
    gap = 6
    font = prep.load_font(13)
    clean = orig_rgb.crop(tuple(crop_box)).resize((tile_sz, tile_sz), Image.Resampling.BICUBIC)

    def to_tile(b: list[float]) -> tuple[float, float, float, float]:
        b100 = prep.bbox_px_to_100(b, crop_box)
        return tuple(v / 100.0 * (tile_sz - 1) for v in b100)

    # 3-panel compare
    comp = Image.new("RGB", (tile_sz * 3 + gap * 2, header_h + tile_sz), (20, 24, 30))
    cdraw = ImageDraw.Draw(comp)
    # Panel 1: Clean
    comp.paste(clean, (0, header_h))
    cdraw.text((8, 6), f"1. Clean 1.6x [{target_class}]", fill=(235, 240, 245), font=font)

    # Panel 2: Orig Red (+ GT Cyan dotted)
    p2 = clean.copy()
    d2 = ImageDraw.Draw(p2)
    if gt_bbox:
        draw_dotted_rect(d2, to_tile(gt_bbox), color=(0, 225, 255))
    prep.draw_dashed_rect(d2, to_tile(orig_bbox), color=(255, 72, 72))
    comp.paste(p2, (tile_sz + gap, header_h))
    cdraw.text(
        (tile_sz + gap + 8, 6),
        "2. Red=Orig" + (" | Cyan=GT" if gt_bbox else ""),
        fill=(255, 130, 130),
        font=font,
    )

    # Panel 3: AI Green (+ GT Cyan dotted)
    p3 = clean.copy()
    d3 = ImageDraw.Draw(p3)
    if gt_bbox:
        draw_dotted_rect(d3, to_tile(gt_bbox), color=(0, 225, 255))
    if final_bbox:
        r3 = [int(round(v)) for v in to_tile(final_bbox)]
        d3.rectangle(r3, outline=(40, 255, 120), width=2)
    comp.paste(p3, ((tile_sz + gap) * 2, header_h))
    cdraw.text(
        ((tile_sz + gap) * 2 + 8, 6),
        "3. Green=AI Final" + (" | Cyan=GT" if gt_bbox else "") if final_bbox else "3. AI Abstained",
        fill=(90, 255, 150),
        font=font,
    )
    comp_p = COMPARE_DIR / f"{case_id}.jpg"
    comp.save(comp_p, quality=92)

    # 2-panel overlay
    ov = Image.new("RGB", (tile_sz * 2 + gap, header_h + tile_sz), (20, 24, 30))
    odraw = ImageDraw.Draw(ov)
    ov.paste(clean, (0, header_h))
    odraw.text((8, 6), f"Clean 1.6x [{target_class}]", fill=(235, 240, 245), font=font)
    p_ov = clean.copy()
    dov = ImageDraw.Draw(p_ov)
    if gt_bbox:
        draw_dotted_rect(dov, to_tile(gt_bbox), color=(0, 225, 255))
    prep.draw_dashed_rect(dov, to_tile(orig_bbox), color=(255, 72, 72))
    if final_bbox:
        rf = [int(round(v)) for v in to_tile(final_bbox)]
        dov.rectangle(rf, outline=(40, 255, 120), width=2)
    ov.paste(p_ov, (tile_sz + gap, header_h))
    odraw.text(
        (tile_sz + gap + 8, 6),
        "Overlay: Red=Orig | Green=AI" + (" | Cyan=GT" if gt_bbox else ""),
        fill=(120, 255, 180),
        font=font,
    )
    ov_p = OVERLAY_DIR / f"{case_id}.jpg"
    ov.save(ov_p, quality=92)

    # Full-frame context locator (640x360 letterboxed or scaled preserving aspect)
    ctx_w, ctx_h = 640, 360
    scale = min(ctx_w / orig_rgb.width, ctx_h / orig_rgb.height)
    nw, nh = int(round(orig_rgb.width * scale)), int(round(orig_rgb.height * scale))
    ox, oy = (ctx_w - nw) // 2, (ctx_h - nh) // 2
    ctx = Image.new("RGB", (ctx_w, ctx_h), (18, 22, 28))
    ctx.paste(orig_rgb.resize((nw, nh), Image.Resampling.BICUBIC), (ox, oy))
    dx = ImageDraw.Draw(ctx)

    def to_ctx(b: list[float]):
        return [int(round(ox + b[0] * scale)), int(round(oy + b[1] * scale)), int(round(ox + b[2] * scale)), int(round(oy + b[3] * scale))]

    if gt_bbox:
        draw_dotted_rect(dx, tuple(to_ctx(gt_bbox)), color=(0, 225, 255), step=3)
    dx.rectangle(to_ctx(orig_bbox), outline=(255, 72, 72), width=2)
    if final_bbox:
        dx.rectangle(to_ctx(final_bbox), outline=(40, 255, 120), width=2)
    ctx_p = CONTEXT_DIR / f"{case_id}.jpg"
    ctx.save(ctx_p, quality=90)

    return (
        comp_p.relative_to(V4_ROOT).as_posix(),
        ov_p.relative_to(V4_ROOT).as_posix(),
        ctx_p.relative_to(V4_ROOT).as_posix(),
    )


def resolve_stage_items(raw_map: dict, alias_to_case: dict[str, str]) -> dict[str, dict]:
    resolved = {}
    for k, val in raw_map.items():
        resolved[alias_to_case.get(k, k)] = val
    return resolved


def apply_round1(conn: sqlite3.Connection, results_by_case: dict[str, dict], track: str, seed: int, prep, key_doc: dict):
    r2_dir = R2_A_DIR if track == "track_A" else R2_B_DIR
    blind_dir = BLIND_R2_A_DIR if track == "track_A" else BLIND_R2_B_DIR
    blind_key_name = "blind_r2" if track == "track_A" else "blind_zb_r2"
    prefix = "sample_" if track == "track_A" else "zbr2_"

    r2_dir.mkdir(parents=True, exist_ok=True)
    blind_dir.mkdir(parents=True, exist_ok=True)
    for old in blind_dir.glob("*.jpg"):
        old.unlink()

    rendered_cases = []
    for cid, obj in results_by_case.items():
        row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (cid,)).fetchone()
        if row is None:
            continue
        orig_bbox = json.loads(row["orig_bbox_json"])
        gt_bbox = json.loads(row["gt_bbox_json"]) if row["gt_bbox_json"] else None
        crop_box = json.loads(row["crop_box_json"])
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
        r1_iou_gt = box_iou(r1_bbox, gt_bbox) if gt_bbox else None

        conn.execute(
            """
            UPDATE cases SET
                r1_action = ?, r1_bbox_json = ?, r1_iou_gt = ?, r1_confidence = ?,
                r1_reason = ?, r1_raw = ?, guardrail_note = ?
            WHERE case_id = ?
            """,
            (action, json.dumps(r1_bbox), r1_iou_gt, conf, reason, json.dumps(obj, ensure_ascii=False), gnote, cid),
        )

        orig_rgb = Image.open(row["image_path"]).convert("RGB")
        r2_img = prep.render_ruler_pair(
            orig_rgb, crop_box, r1_bbox, "green_solid", row["target_class"], "Left: Clean 1.6x"
        )
        r2_img.save(r2_dir / f"{cid}.jpg", quality=92)
        rendered_cases.append((cid, row["target_class"]))

    conn.commit()
    rng = random.Random(seed + (7777 if track == "track_A" else 8888))
    rng.shuffle(rendered_cases)
    bmap = {}
    bmanifest = {}
    for i, (cid, tcls) in enumerate(rendered_cases, 1):
        alias = f"{prefix}{i:02d}"
        (blind_dir / f"{alias}.jpg").write_bytes((r2_dir / f"{cid}.jpg").read_bytes())
        bmap[alias] = cid
        bmanifest[alias] = {"target_class": tcls}
    (blind_dir / "blind_manifest.json").write_text(json.dumps(bmanifest, ensure_ascii=False, indent=2), encoding="utf-8")
    key_doc[blind_key_name] = bmap
    BLIND_KEY_PATH.write_text(json.dumps(key_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{track} Round 1] Applied {len(rendered_cases)} boxes -> shuffled Round 2 in {blind_dir}")


def apply_round2(conn: sqlite3.Connection, results_by_case: dict[str, dict], track: str, prep):
    updated = 0
    for cid, obj in results_by_case.items():
        row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (cid,)).fetchone()
        if row is None:
            continue
        orig_bbox = json.loads(row["orig_bbox_json"])
        gt_bbox = json.loads(row["gt_bbox_json"]) if row["gt_bbox_json"] else None
        r1_bbox = json.loads(row["r1_bbox_json"]) if row["r1_bbox_json"] else orig_bbox
        crop_box = json.loads(row["crop_box_json"])

        action = str(obj.get("action", "pass")).strip().lower()
        edges = obj.get("edges", {})
        reason = str(obj.get("reason", "")).strip()
        gnote = row["guardrail_note"] or "ok"

        if action == "adjust":
            final_bbox, g2 = validate_and_map_box(
                obj.get("final_box_100"), crop_box, row["img_width"], row["img_height"], r1_bbox, prep
            )
            gnote = f"{gnote};r2:{g2}"
        else:
            final_bbox = r1_bbox

        orig_area = max(1.0, (orig_bbox[2] - orig_bbox[0]) * (orig_bbox[3] - orig_bbox[1]))
        new_area = max(0.0, (final_bbox[2] - final_bbox[0]) * (final_bbox[3] - final_bbox[1]))
        iou_orig = box_iou(orig_bbox, final_bbox)
        cshift = center_distance(orig_bbox, final_bbox)
        dl = round(final_bbox[0] - orig_bbox[0], 1)
        dt = round(final_bbox[1] - orig_bbox[1], 1)
        dr = round(final_bbox[2] - orig_bbox[2], 1)
        db = round(final_bbox[3] - orig_bbox[3], 1)
        ar = round(new_area / orig_area, 4)

        iou_after = box_iou(final_bbox, gt_bbox) if gt_bbox else None
        delta_iou = round(iou_after - row["iou_before"], 4) if (gt_bbox and row["iou_before"] is not None) else None
        cerr_after = center_distance(final_bbox, gt_bbox) if gt_bbox else None

        flag, treason = compute_triage_flag(
            track, row["defect_type"], gt_bbox is not None, gnote, iou_after, delta_iou, iou_orig, row["zb_found"]
        )

        orig_rgb = Image.open(row["image_path"]).convert("RGB")
        comp_p, ov_p, ctx_p = render_final_acceptance_images(
            orig_rgb, crop_box, orig_bbox, final_bbox, gt_bbox, cid, row["target_class"], prep
        )
        conn.execute(
            """
            UPDATE cases SET
                r2_action = ?, r2_edges_json = ?, r2_reason = ?, r2_raw = ?,
                final_bbox_json = ?, guardrail_note = ?,
                iou_after = ?, delta_iou = ?, center_err_after = ?,
                area_ratio = ?, iou_with_orig = ?, center_shift_px = ?,
                delta_l = ?, delta_t = ?, delta_r = ?, delta_b = ?,
                needs_human_review = ?, triage_reason = ?,
                compare_path = ?, overlay_path = ?, context_path = ?
            WHERE case_id = ?
            """,
            (
                action,
                json.dumps(edges, ensure_ascii=False),
                reason,
                json.dumps(obj, ensure_ascii=False),
                json.dumps(final_bbox),
                gnote,
                iou_after,
                delta_iou,
                cerr_after,
                ar,
                iou_orig,
                cshift,
                dl,
                dt,
                dr,
                db,
                flag,
                treason,
                comp_p,
                ov_p,
                ctx_p,
                cid,
            ),
        )
        updated += 1
    conn.commit()
    print(f"[{track} Round 2] Finalized {updated} cases & rendered Red+Green+GT visuals.")


def apply_track_b_stage1(conn: sqlite3.Connection, results_by_case: dict[str, dict], seed: int, prep, key_doc: dict):
    R1_B_DIR.mkdir(parents=True, exist_ok=True)
    BLIND_R1_B_DIR.mkdir(parents=True, exist_ok=True)
    for old in BLIND_R1_B_DIR.glob("*.jpg"):
        old.unlink()

    found_cases = []
    abstained = 0
    for cid, obj in results_by_case.items():
        row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (cid,)).fetchone()
        if row is None:
            continue
        orig_bbox = json.loads(row["orig_bbox_json"])
        gt_bbox = json.loads(row["gt_bbox_json"]) if row["gt_bbox_json"] else None
        ref_bbox = gt_bbox if gt_bbox else orig_bbox
        found = bool(obj.get("found", False))
        desc = str(obj.get("object_desc", "")).strip()
        reason = str(obj.get("reason", "")).strip()
        full_crop = [0, 0, row["img_width"], row["img_height"]]
        orig_rgb = Image.open(row["image_path"]).convert("RGB")

        if found and obj.get("coarse_box_100"):
            vals = obj["coarse_box_100"]
            if (
                isinstance(vals, (list, tuple))
                and len(vals) == 4
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)
                and 0.0 <= vals[0] < vals[2] <= 100.0
                and 0.0 <= vals[1] < vals[3] <= 100.0
            ):
                s1_bbox = prep.bbox_100_to_px([float(v) for v in vals], full_crop, row["img_width"], row["img_height"])
                s1_iou = box_iou(s1_bbox, ref_bbox)
                crop_box = prep.compute_square_crop(s1_bbox, row["img_width"], row["img_height"])
                r1_img = prep.render_ruler_pair(
                    orig_rgb, crop_box, s1_bbox, "red_dashed", row["target_class"], "Left: Clean 1.6x (Stage 1)"
                )
                r1_img.save(R1_B_DIR / f"{cid}.jpg", quality=92)
                conn.execute(
                    """
                    UPDATE cases SET
                        zb_found = 1, zb_stage1_bbox_json = ?, zb_stage1_iou = ?,
                        zb_stage1_desc = ?, zb_stage1_raw = ?, crop_box_json = ?
                    WHERE case_id = ?
                    """,
                    (json.dumps(s1_bbox), s1_iou, desc, json.dumps(obj, ensure_ascii=False), json.dumps(crop_box), cid),
                )
                found_cases.append((cid, row["target_class"]))
                continue

        # Abstained or invalid box -> honestly record miss & triage for review
        abstained += 1
        comp_p, ov_p, ctx_p = render_final_acceptance_images(
            orig_rgb, [], orig_bbox, None, gt_bbox, cid, row["target_class"], prep
        )
        conn.execute(
            """
            UPDATE cases SET
                zb_found = 0, zb_stage1_iou = 0.0, zb_stage1_desc = ?, zb_stage1_raw = ?,
                r1_action = 'abstain', r2_action = 'abstain',
                iou_after = 0.0, guardrail_note = 'abstained(not_found)',
                needs_human_review = 1, triage_reason = '零框拒答/未命中',
                compare_path = ?, overlay_path = ?, context_path = ?
            WHERE case_id = ?
            """,
            (desc or reason, json.dumps(obj, ensure_ascii=False), comp_p, ov_p, ctx_p, cid),
        )

    conn.commit()
    rng = random.Random(seed + 42424)
    rng.shuffle(found_cases)
    bmap = {}
    bmanifest = {}
    for i, (cid, tcls) in enumerate(found_cases, 1):
        alias = f"zbr1_{i:02d}"
        (BLIND_R1_B_DIR / f"{alias}.jpg").write_bytes((R1_B_DIR / f"{cid}.jpg").read_bytes())
        bmap[alias] = cid
        bmanifest[alias] = {"target_class": tcls}
    (BLIND_R1_B_DIR / "blind_manifest.json").write_text(json.dumps(bmanifest, ensure_ascii=False, indent=2), encoding="utf-8")
    key_doc["blind_zb_r1"] = bmap
    BLIND_KEY_PATH.write_text(json.dumps(key_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[track_B Stage 1] Found={len(found_cases)}, Abstained={abstained} -> Stage 2 crops in {BLIND_R1_B_DIR}")


def call_external_api(provider: str, model: str, prompt: str, img_path: Path, timeout: int = 60) -> str:
    img_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    if provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            sys.exit("Error: GEMINI_API_KEY not set.")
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
        sys.exit("Error: OPENAI_API_KEY not set.")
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


def main():
    ap = argparse.ArgumentParser(description="Apply v4 predictions, score against GT, and render visuals.")
    ap.add_argument("--stage", required=True, choices=["trackA_r1", "trackA_r2", "trackB_s1", "trackB_r1", "trackB_r2"])
    ap.add_argument("--provider", choices=["local_client", "gemini", "openai"], default="local_client")
    ap.add_argument("--import-json", type=Path, nargs="+", default=None, help="One or more JSON files to merge.")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()

    prep = load_prep()
    key_doc = json.loads(BLIND_KEY_PATH.read_text(encoding="utf-8")) if BLIND_KEY_PATH.exists() else {}

    stage_meta = {
        "trackA_r1": ("blind_r1", BLIND_R1_DIR, PROMPTS_DIR / "refine_round1_multiclass_prompt.md"),
        "trackA_r2": ("blind_r2", BLIND_R2_A_DIR, PROMPTS_DIR / "refine_round2_multiclass_prompt.md"),
        "trackB_s1": ("blind_zerobox", BLIND_ZB_DIR, PROMPTS_DIR / "zero_box_multiclass_prompt.md"),
        "trackB_r1": ("blind_zb_r1", BLIND_R1_B_DIR, PROMPTS_DIR / "refine_round1_multiclass_prompt.md"),
        "trackB_r2": ("blind_zb_r2", BLIND_R2_B_DIR, PROMPTS_DIR / "refine_round2_multiclass_prompt.md"),
    }
    alias_key, img_dir, prompt_file = stage_meta[args.stage]
    alias_map = key_doc.get(alias_key, {})

    if args.provider == "local_client":
        if not args.import_json:
            sys.exit(f"Error: --import-json required for local_client stage {args.stage}.")
        raw_results = {}
        for jp in args.import_json:
            if not jp.exists():
                sys.exit(f"Error: JSON file not found: {jp}")
            doc = json.loads(jp.read_text(encoding="utf-8-sig"))
            raw_results.update(doc.get("results", doc))
    else:
        model = args.model or os.environ.get("VLM_MODEL", "").strip() or ("gemini-2.5-flash" if args.provider == "gemini" else "gpt-4o")
        prompt_text = prompt_file.read_text(encoding="utf-8")
        raw_results = {}
        for alias in sorted(alias_map):
            raw_txt = call_external_api(args.provider, model, prompt_text, img_dir / f"{alias}.jpg")
            obj, err = parse_json_obj(raw_txt)
            if obj is None:
                obj = {"action": "keep" if "r1" in args.stage else "pass", "found": False, "reason": err}
            raw_results[alias] = obj

    by_case = resolve_stage_items(raw_results, alias_map)
    conn = sqlite3.connect(V4_DB)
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
