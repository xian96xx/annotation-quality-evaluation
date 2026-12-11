"""Visual context composer implementing PVR anchor, CTM history grid, and GTS/ERP views."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .dataset import FrameAnnotation, find_anchor_frame, index_sequence
from .erp_geometry import (
    ErpBox,
    crop_erp_wraparound,
    erp_center_angles,
    extract_target_view,
    reproject_erp_to_perspective,
)


BG_COLOR = (18, 22, 30)
PANEL_BG = (28, 34, 46)
HEADER_BG = (35, 43, 58)
TEXT_COLOR = (236, 240, 246)
MUTED_TEXT = (165, 176, 195)
BORDER_COLOR = (70, 84, 108)
RED_BOX_COLOR = (255, 64, 64)
CYAN_COLOR = (56, 214, 255)
AMBER_COLOR = (255, 196, 54)
GRID_COLOR = (210, 225, 245)


def _load_font(size: int = 14) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf", "consola.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    color: tuple[int, int, int] = RED_BOX_COLOR,
    width: int = 1,
    dash: int = 6,
    gap: int = 4,
) -> None:
    """Draw a 1px (or ``width``) dashed axis-aligned rectangle using Pillow."""
    x1, y1, x2, y2 = [float(v) for v in box]
    if x2 <= x1 or y2 <= y1:
        return
    step = max(2, dash + gap)

    # Top and bottom edges
    x = x1
    while x < x2:
        seg_end = min(x + dash, x2)
        draw.line([(x, y1), (seg_end, y1)], fill=color, width=width)
        draw.line([(x, y2), (seg_end, y2)], fill=color, width=width)
        x += step

    # Left and right edges
    y = y1
    while y < y2:
        seg_end = min(y + dash, y2)
        draw.line([(x1, y), (x1, seg_end)], fill=color, width=width)
        draw.line([(x2, y), (x2, seg_end)], fill=color, width=width)
        y += step


def draw_grid_4x4(draw: ImageDraw.ImageDraw, w: int, h: int) -> None:
    """Draw a subtle 4x4 reference grid with ``R1C1..R4C4`` labels."""
    font = _load_font(11)
    for idx in (1, 2, 3):
        gx = int(round(w * idx / 4.0))
        gy = int(round(h * idx / 4.0))
        for y in range(0, h, 8):
            draw.line([(gx, y), (gx, min(y + 3, h - 1))], fill=(180, 200, 230), width=1)
        for x in range(0, w, 8):
            draw.line([(x, gy), (min(x + 3, w - 1), gy)], fill=(180, 200, 230), width=1)
    for r in range(4):
        for c in range(4):
            lx = int(w * c / 4.0) + 4
            ly = int(h * r / 4.0) + 3
            label = f"R{r + 1}C{c + 1}"
            draw.text((lx + 1, ly + 1), label, fill=(0, 0, 0), font=font)
            draw.text((lx, ly), label, fill=GRID_COLOR, font=font)


def _resolve_inspection_box(
    frames: list[FrameAnnotation],
    target_idx: int,
) -> tuple[ErpBox, bool]:
    """Return ``(box, is_candidate_empty)``; for empty frames, hold nearest known box."""
    by_idx = index_sequence(frames)
    curr = by_idx[target_idx]
    if not curr.is_empty and curr.primary_target is not None:
        return curr.primary_target["box"], False

    # Search backwards first, then forwards, for the closest known box to center inspection.
    best_frame: FrameAnnotation | None = None
    best_dist = 10**9
    for fr in frames:
        if fr.is_empty or fr.primary_target is None:
            continue
        dist = abs(fr.frame_index - target_idx)
        # Prefer preceding frame on tie
        if dist < best_dist or (dist == best_dist and fr.frame_index < target_idx):
            best_dist = dist
            best_frame = fr

    if best_frame is not None and best_frame.primary_target is not None:
        return best_frame.primary_target["box"], True

    return ErpBox(
        x1=curr.width * 0.45,
        y1=curr.height * 0.45,
        x2=curr.width * 0.55,
        y2=curr.height * 0.55,
        width=curr.width,
        height=curr.height,
        wrapped=False,
    ), True


def _extract_fixed_window_tile(
    hist_img: Image.Image,
    view_meta: dict[str, Any],
    tile_size: int = 160,
) -> Image.Image:
    """Extract a background-aligned low-res tile from ``hist_img`` using ``view_meta``."""
    rgb = hist_img.convert("RGB")
    if view_meta["mode"] == "perspective":
        tile, _ = reproject_erp_to_perspective(
            rgb,
            center_x=float(view_meta["center_x"]),
            center_y=float(view_meta["center_y"]),
            fov_deg=float(view_meta["fov_deg"]),
            out_size=tile_size,
        )
        return tile

    width, height = rgb.size
    left = int(view_meta["left"])
    top = int(view_meta["top"])
    crop_w = int(view_meta["crop_w"])
    crop_h = int(view_meta["crop_h"])
    bottom = top + crop_h
    crop = Image.new("RGB", (crop_w, crop_h))
    dst_x = 0
    cursor = left
    while dst_x < crop_w:
        src_x = cursor % width
        chunk_w = min(crop_w - dst_x, width - src_x)
        strip = rgb.crop((src_x, top, src_x + chunk_w, bottom))
        crop.paste(strip, (dst_x, 0))
        dst_x += chunk_w
        cursor += chunk_w
    return crop.resize((tile_size, tile_size), Image.Resampling.BICUBIC)


def _render_ctm_grid(
    frames: list[FrameAnnotation],
    target_idx: int,
    view_meta: dict[str, Any],
    history_offsets: tuple[int, ...] = (-8, -6, -4, -2),
    grid_size: int = 320,
) -> Image.Image:
    """Compose a 2x2 low-res fixed-window temporal history grid."""
    by_idx = index_sequence(frames)
    available_sorted = sorted(f.frame_index for f in frames if f.image_path.exists())
    tile_sz = grid_size // 2
    canvas = Image.new("RGB", (grid_size, grid_size), PANEL_BG)
    font = _load_font(12)

    img_cache: dict[int, Image.Image] = {}
    for slot, off in enumerate(history_offsets[:4]):
        desired = target_idx + off
        chosen_idx = desired
        if desired not in by_idx or not by_idx[desired].image_path.exists():
            # Clamp to nearest available frame <= desired, or earliest available
            prior = [idx for idx in available_sorted if idx <= desired]
            if prior:
                chosen_idx = prior[-1]
            elif available_sorted:
                chosen_idx = available_sorted[0]
            else:
                chosen_idx = target_idx

        if chosen_idx not in img_cache:
            img_cache[chosen_idx] = Image.open(by_idx[chosen_idx].image_path).convert("RGB")
        tile = _extract_fixed_window_tile(img_cache[chosen_idx], view_meta, tile_size=tile_sz)

        draw_t = ImageDraw.Draw(tile)
        badge = f"t{off} (#{chosen_idx})"
        draw_t.rectangle([2, 2, 2 + len(badge) * 7 + 8, 20], fill=(12, 16, 24))
        draw_t.text((6, 4), badge, fill=CYAN_COLOR, font=font)

        gx = (slot % 2) * tile_sz
        gy = (slot // 2) * tile_sz
        canvas.paste(tile, (gx, gy))

    draw_c = ImageDraw.Draw(canvas)
    draw_c.line([(tile_sz, 0), (tile_sz, grid_size)], fill=BORDER_COLOR, width=1)
    draw_c.line([(0, tile_sz), (grid_size, tile_sz)], fill=BORDER_COLOR, width=1)
    return canvas


def _render_global_erp_strip(
    curr_img: Image.Image,
    insp_box: ErpBox,
    view_meta: dict[str, Any],
    strip_w: int = 600,
    strip_h: int = 300,
) -> Image.Image:
    """Render a 2:1 downsampled global 360° ERP strip with local-window locator."""
    erp_small = curr_img.convert("RGB").resize((strip_w, strip_h), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(erp_small)
    w, h = curr_img.size
    sx = float(strip_w) / float(w)
    sy = float(strip_h) / float(h)

    if view_meta["mode"] == "erp_wraparound":
        left = int(view_meta["left"])
        top = int(view_meta["top"])
        crop_w = int(view_meta["crop_w"])
        crop_h = int(view_meta["crop_h"])
        y1 = top * sy
        y2 = (top + crop_h) * sy
        start = left % w
        if start + crop_w <= w:
            draw.rectangle([start * sx, y1, (start + crop_w) * sx, y2], outline=CYAN_COLOR, width=2)
        else:
            draw.rectangle([start * sx, y1, strip_w - 1, y2], outline=CYAN_COLOR, width=2)
            rem = (start + crop_w) - w
            draw.rectangle([0, y1, rem * sx, y2], outline=CYAN_COLOR, width=2)
    else:
        cx_s = insp_box.cx * sx
        cy_s = insp_box.cy * sy
        r = max(12.0, max(insp_box.w * sx, insp_box.h * sy) * 1.5)
        draw.rectangle(
            [max(0.0, cx_s - r), max(0.0, cy_s - r), min(strip_w - 1.0, cx_s + r), min(strip_h - 1.0, cy_s + r)],
            outline=CYAN_COLOR,
            width=2,
        )
        draw.line([(cx_s - 6, cy_s), (cx_s + 6, cy_s)], fill=CYAN_COLOR, width=1)
        draw.line([(cx_s, cy_s - 6), (cx_s, cy_s + 6)], fill=CYAN_COLOR, width=1)

    return erp_small


def _draw_panel_with_header(
    canvas: Image.Image,
    panel: Image.Image,
    x: int,
    y: int,
    slot_w: int,
    title: str,
    header_h: int = 26,
    title_color: tuple[int, int, int] = TEXT_COLOR,
) -> None:
    draw = ImageDraw.Draw(canvas)
    font = _load_font(13)
    panel_w, panel_h = panel.size
    draw.rectangle([x, y, x + slot_w, y + header_h + panel_h], fill=PANEL_BG, outline=BORDER_COLOR, width=1)
    draw.rectangle([x + 1, y + 1, x + slot_w - 1, y + header_h], fill=HEADER_BG)
    draw.text((x + 8, y + 5), title, fill=title_color, font=font)
    px = x + max(0, (slot_w - panel_w) // 2)
    canvas.paste(panel, (px, y + header_h))


def compose_qa_view(
    frames: list[FrameAnnotation],
    target_idx: int,
    out_path: Path,
    *,
    variant: str = "pvr_ctm_gts",
    projection: str = "auto",
    elevation_threshold_deg: float = 30.0,
    context_scale: float = 2.5,
    use_pvr: bool = True,
    use_ctm: bool = True,
) -> dict[str, Any]:
    """Render either ``baseline`` or ``pvr_ctm_gts`` composite QA image for ``target_idx``."""
    by_idx = index_sequence(frames)
    curr = by_idx[target_idx]
    curr_img = Image.open(curr.image_path).convert("RGB")

    insp_box, is_empty = _resolve_inspection_box(frames, target_idx)
    eff_scale = max(context_scale, 3.0) if is_empty else context_scale
    _, el_deg = erp_center_angles(insp_box)

    clean_crop, box_in_view, view_meta = extract_target_view(
        curr_img,
        insp_box,
        projection=projection,
        elevation_threshold_deg=elevation_threshold_deg,
        context_scale=eff_scale,
        out_size=448,
    )

    boxed_crop = clean_crop.copy()
    draw_b = ImageDraw.Draw(boxed_crop)
    draw_grid_4x4(draw_b, 448, 448)
    if not is_empty:
        draw_dashed_rect(draw_b, box_in_view, color=RED_BOX_COLOR, width=1, dash=6, gap=4)

    proj_tag = "PERSP" if view_meta["mode"] == "perspective" else "ERP"
    seam_tag = " | SEAM" if insp_box.wrapped else ""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if variant == "baseline":
        pad = 16
        hdr = 26
        canvas_w = pad * 3 + 448 * 2
        canvas_h = pad * 2 + hdr + 448
        canvas = Image.new("RGB", (canvas_w, canvas_h), BG_COLOR)
        _draw_panel_with_header(
            canvas,
            clean_crop,
            pad,
            pad,
            448,
            f"CURRENT #{target_idx} CLEAN ({proj_tag} el={el_deg:+.1f}deg{seam_tag})",
        )
        right_title = (
            "CANDIDATE: EMPTY (NO BOX) | 4x4 GRID"
            if is_empty
            else "CANDIDATE: 1px RED DASHED BOX + 4x4 GRID"
        )
        _draw_panel_with_header(
            canvas,
            boxed_crop,
            pad * 2 + 448,
            pad,
            448,
            right_title,
            title_color=AMBER_COLOR if is_empty else TEXT_COLOR,
        )
        canvas.save(out_path, format="PNG")
        return {
            "variant": variant,
            "projection_used": view_meta["mode"],
            "elevation_deg": round(el_deg, 2),
            "is_seam_crossing": bool(insp_box.wrapped),
            "is_empty": is_empty,
            "anchor_frame": None,
            "out_path": str(out_path),
        }

    # Full PVR + CTM + GTS composite
    pad = 16
    hdr = 26
    col_w = 448
    top_row_h = hdr + 320
    mid_row_h = hdr + 448
    bot_row_h = hdr + 300
    canvas_w = pad * 3 + col_w * 2
    canvas_h = pad * 4 + top_row_h + mid_row_h + bot_row_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), BG_COLOR)

    track_id = curr.primary_target.get("track_id") if curr.primary_target else None
    anchor = find_anchor_frame(frames, target_idx, track_id=track_id) if use_pvr else None
    anchor_idx: int | None = None
    if anchor is not None and anchor.primary_target is not None:
        anchor_idx = anchor.frame_index
        anc_img = Image.open(anchor.image_path).convert("RGB")
        anc_crop, _, _ = extract_target_view(
            anc_img,
            anchor.primary_target["box"],
            projection=projection,
            elevation_threshold_deg=elevation_threshold_deg,
            context_scale=context_scale,
            out_size=320,
        )
        pvr_title = f"PVR ANCHOR | Manual Keyframe #{anchor_idx} (CLEAN)"
    else:
        anc_crop = Image.new("RGB", (320, 320), PANEL_BG)
        d_anc = ImageDraw.Draw(anc_crop)
        d_anc.text((40, 150), "PVR ANCHOR UNAVAILABLE", fill=MUTED_TEXT, font=_load_font(15))
        pvr_title = "PVR ANCHOR | Unavailable"

    if use_ctm:
        ctm_grid = _render_ctm_grid(frames, target_idx, view_meta, grid_size=320)
        ctm_title = "CTM HISTORY | Fixed-Window 2x2 (t-8, t-6, t-4, t-2)"
    else:
        ctm_grid = Image.new("RGB", (320, 320), PANEL_BG)
        d_ctm = ImageDraw.Draw(ctm_grid)
        d_ctm.text((70, 150), "CTM ABLATED", fill=MUTED_TEXT, font=_load_font(15))
        ctm_title = "CTM HISTORY | Ablated"

    _draw_panel_with_header(canvas, anc_crop, pad, pad, col_w, pvr_title, title_color=CYAN_COLOR)
    _draw_panel_with_header(canvas, ctm_grid, pad * 2 + col_w, pad, col_w, ctm_title, title_color=CYAN_COLOR)

    y_mid = pad * 2 + top_row_h
    _draw_panel_with_header(
        canvas,
        clean_crop,
        pad,
        y_mid,
        col_w,
        f"CURRENT #{target_idx} CLEAN ({proj_tag} el={el_deg:+.1f}deg{seam_tag})",
    )
    right_title = (
        "CANDIDATE: EMPTY (NO BOX) | 4x4 GRID"
        if is_empty
        else "CANDIDATE: 1px RED DASHED BOX + 4x4 GRID"
    )
    _draw_panel_with_header(
        canvas,
        boxed_crop,
        pad * 2 + col_w,
        y_mid,
        col_w,
        right_title,
        title_color=AMBER_COLOR if is_empty else TEXT_COLOR,
    )

    y_bot = y_mid + mid_row_h + pad
    global_strip = _render_global_erp_strip(curr_img, insp_box, view_meta, strip_w=600, strip_h=300)
    _draw_panel_with_header(
        canvas,
        global_strip,
        pad,
        y_bot,
        col_w * 2 + pad,
        f"GLOBAL 360 ERP CONTEXT (1920x960 -> 600x300) | Cyan = Local Inspection Window",
        title_color=MUTED_TEXT,
    )

    canvas.save(out_path, format="PNG")
    return {
        "variant": variant,
        "projection_used": view_meta["mode"],
        "elevation_deg": round(el_deg, 2),
        "is_seam_crossing": bool(insp_box.wrapped),
        "is_empty": is_empty,
        "anchor_frame": anchor_idx,
        "out_path": str(out_path),
    }
