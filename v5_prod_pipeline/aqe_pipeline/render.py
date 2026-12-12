"""Ruler views sent to the VLM and GT-free review visuals for the workbench.

`render_ruler_pair` / `render_fullframe_ruler` reproduce the v4 multi-class protocol pixel for
pixel (asserted in tests/test_v5_parity.py): 1.6x clean crop on the left, 0~100 ruler + 10x10
grid + 1 px box on the right; zero-box Stage 1 uses the full frame with outer rulers.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import geometry as geo

TILE_SIZE = 512
AXIS_PAD = 32
RIGHT_PAD = 8


def load_font(size: int):
    for cand in (
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(cand, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def load_image(path: Path) -> Image.Image:
    """Open as RGB with EXIF orientation applied (annotation tools display images upright)."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def draw_dashed_rect(draw: ImageDraw.ImageDraw, rect, color, dash=6, gap=4):
    x1, y1, x2, y2 = [int(round(v)) for v in rect]
    for x in range(x1, x2, dash + gap):
        draw.line([(x, y1), (min(x + dash, x2), y1)], fill=color, width=1)
        draw.line([(x, y2), (min(x + dash, x2), y2)], fill=color, width=1)
    for y in range(y1, y2, dash + gap):
        draw.line([(x1, y), (x1, min(y + dash, y2))], fill=color, width=1)
        draw.line([(x2, y), (x2, min(y + dash, y2))], fill=color, width=1)


def draw_dotted_rect(draw: ImageDraw.ImageDraw, rect, color, step=4, width=2):
    x1, y1, x2, y2 = [int(round(v)) for v in rect]
    for x in range(x1, x2, step * 2):
        draw.line([(x, y1), (min(x + step, x2), y1)], fill=color, width=width)
        draw.line([(x, y2), (min(x + step, x2), y2)], fill=color, width=width)
    for y in range(y1, y2, step * 2):
        draw.line([(x1, y), (x1, min(y + step, y2))], fill=color, width=width)
        draw.line([(x2, y), (x2, min(y + step, y2))], fill=color, width=width)


def render_ruler_pair(orig_rgb, crop_box, box_px, box_style, target_class, left_label="Left: Clean 1.6x"):
    """1072x552 view: clean left | 0~100 ruler + 10x10 grid + 1 px box right (v4 protocol)."""
    cropped = orig_rgb.crop(tuple(crop_box)).resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BICUBIC)
    panel_w = AXIS_PAD + TILE_SIZE + RIGHT_PAD
    panel_h = AXIS_PAD + TILE_SIZE + RIGHT_PAD
    total_w = TILE_SIZE + RIGHT_PAD + panel_w

    canvas = Image.new("RGB", (total_w, panel_h), (24, 28, 34))
    font_sm = load_font(12)
    font_hdr = load_font(13)

    canvas.paste(cropped, (0, AXIS_PAD))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 9), f"{left_label} | Target: [{target_class}]", fill=(245, 248, 255), font=font_hdr)

    rx0 = TILE_SIZE + RIGHT_PAD + AXIS_PAD
    ry0 = AXIS_PAD

    tile_rgba = cropped.convert("RGBA")
    grid_overlay = Image.new("RGBA", (TILE_SIZE, TILE_SIZE), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grid_overlay)
    for step in range(10, 100, 10):
        px = int(round(step / 100.0 * TILE_SIZE))
        col = (255, 255, 190, 95) if step == 50 else (255, 255, 255, 68)
        gdraw.line([(px, 0), (px, TILE_SIZE)], fill=col, width=1)
        gdraw.line([(0, px), (TILE_SIZE, px)], fill=col, width=1)
    tile_with_grid = Image.alpha_composite(tile_rgba, grid_overlay).convert("RGB")
    canvas.paste(tile_with_grid, (rx0, ry0))

    draw = ImageDraw.Draw(canvas)
    draw.text((TILE_SIZE + RIGHT_PAD + 4, 7), "y\\x", fill=(165, 178, 195), font=font_sm)
    for tick in range(0, 101, 5):
        offset = int(round(tick / 100.0 * (TILE_SIZE - 1)))
        x_pos = rx0 + offset
        y_pos = ry0 + offset
        if tick % 10 == 0:
            draw.line([(x_pos, ry0 - 6), (x_pos, ry0)], fill=(235, 240, 245), width=1)
            lbl = str(tick)
            lx = x_pos - (11 if tick == 100 else (7 if tick >= 10 else 3))
            draw.text((lx, 7), lbl, fill=(240, 244, 248), font=font_sm)
            draw.line([(rx0 - 6, y_pos), (rx0, y_pos)], fill=(235, 240, 245), width=1)
            draw.text((TILE_SIZE + RIGHT_PAD + 3, max(AXIS_PAD - 2, y_pos - 6)), lbl, fill=(240, 244, 248), font=font_sm)
        else:
            draw.line([(x_pos, ry0 - 3), (x_pos, ry0)], fill=(150, 160, 175), width=1)
            draw.line([(rx0 - 3, y_pos), (rx0, y_pos)], fill=(150, 160, 175), width=1)

    b100 = geo.bbox_px_to_100(box_px, crop_box)
    bx1 = rx0 + b100[0] / 100.0 * (TILE_SIZE - 1)
    by1 = ry0 + b100[1] / 100.0 * (TILE_SIZE - 1)
    bx2 = rx0 + b100[2] / 100.0 * (TILE_SIZE - 1)
    by2 = ry0 + b100[3] / 100.0 * (TILE_SIZE - 1)
    if box_style == "red_dashed":
        draw_dashed_rect(draw, (bx1, by1, bx2, by2), color=(255, 72, 72))
    else:
        draw.rectangle([int(round(bx1)), int(round(by1)), int(round(bx2)), int(round(by2))], outline=(40, 255, 120), width=1)
    return canvas


def render_fullframe_ruler(orig_rgb, target_class, max_w: int = 1280, max_h: int = 720):
    """Full frame with 0~100 X/Y outer rulers + faint 10x10 grid (v4 zero-box Stage 1 protocol)."""
    scale = min(max_w / orig_rgb.width, max_h / orig_rgb.height)
    out_w = max(320, int(round(orig_rgb.width * scale)))
    out_h = max(240, int(round(orig_rgb.height * scale)))
    resized = orig_rgb.resize((out_w, out_h), Image.Resampling.BICUBIC)

    top_bar = 22
    pad = AXIS_PAD
    canvas = Image.new("RGB", (pad + out_w + RIGHT_PAD, top_bar + pad + out_h + RIGHT_PAD), (24, 28, 34))
    font_sm = load_font(12)
    font_hdr = load_font(13)

    tile_rgba = resized.convert("RGBA")
    grid = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grid)
    for step in range(10, 100, 10):
        px = int(round(step / 100.0 * out_w))
        py = int(round(step / 100.0 * out_h))
        col = (255, 255, 190, 95) if step == 50 else (255, 255, 255, 65)
        gdraw.line([(px, 0), (px, out_h)], fill=col, width=1)
        gdraw.line([(0, py), (out_w, py)], fill=col, width=1)
    composed = Image.alpha_composite(tile_rgba, grid).convert("RGB")
    canvas.paste(composed, (pad, top_bar + pad))

    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), f"Zero-Box Stage 1 | Target Class to Locate: [{target_class}]", fill=(245, 248, 255), font=font_hdr)
    draw.text((4, top_bar + 6), "y\\x", fill=(165, 178, 195), font=font_sm)
    for tick in range(0, 101, 5):
        xp = pad + int(round(tick / 100.0 * (out_w - 1)))
        yp = top_bar + pad + int(round(tick / 100.0 * (out_h - 1)))
        if tick % 10 == 0:
            draw.line([(xp, top_bar + pad - 6), (xp, top_bar + pad)], fill=(235, 240, 245), width=1)
            lbl = str(tick)
            lx = xp - (11 if tick == 100 else (7 if tick >= 10 else 3))
            draw.text((lx, top_bar + 6), lbl, fill=(240, 244, 248), font=font_sm)
            draw.line([(pad - 6, yp), (pad, yp)], fill=(235, 240, 245), width=1)
            draw.text((3, max(top_bar + pad - 2, yp - 6)), lbl, fill=(240, 244, 248), font=font_sm)
        else:
            draw.line([(xp, top_bar + pad - 3), (xp, top_bar + pad)], fill=(150, 160, 175), width=1)
            draw.line([(pad - 3, yp), (pad, yp)], fill=(150, 160, 175), width=1)
    return canvas


def render_native_crop(orig_rgb, crop_box, box_px, tile_size: int = TILE_SIZE):
    """Qwen-native R1 view (v8 Track D): one 512x512 clean 1.6x crop with only the 1 px red dashed candidate box.

    No ruler, no grid, no side-by-side panel: the side-by-side ruler canvas made Qwen4 read x on the whole
    1072-px canvas (x drifted right by +15..+27 ruler units). Pixel-identical to
    ``v8_local_vlm/scripts/06_run_basalt_native_r1.py::render_single_crop`` (asserted in tests).
    """
    tile = orig_rgb.crop(tuple(crop_box)).resize((tile_size, tile_size), Image.Resampling.BICUBIC)
    b100 = geo.bbox_px_to_100(box_px, crop_box)
    rect = tuple(v / 100.0 * (tile_size - 1) for v in b100)
    draw_dashed_rect(ImageDraw.Draw(tile), rect, color=(255, 72, 72))
    return tile


def render_native_fullframe(orig_rgb, max_w: int = 1280, max_h: int = 720):
    """Qwen-native S1 view: the clean full frame, aspect kept, only ever shrunk to fit max_w x max_h
    (same as ``v8_local_vlm/scripts/07_run_track_d_zerobox.py::_encode_fullframe_jpeg``). The model answers in
    0..1000 of this image, which equals 0..1000 of the original frame."""
    scale = min(1.0, max_w / orig_rgb.width, max_h / orig_rgb.height)
    if scale < 1.0:
        return orig_rgb.resize((int(round(orig_rgb.width * scale)), int(round(orig_rgb.height * scale))),
                               Image.Resampling.BICUBIC)
    return orig_rgb.copy()


def render_review_images(orig_rgb, ref_bbox, final_bbox, out_compare: Path, out_context: Path,
                         target_class: str, ref_label: str = "Red=Original"):
    """GT-free workbench visuals: 3-panel compare (clean | red reference | green AI) + context."""
    boxes = [b for b in (ref_bbox, final_bbox) if b]
    if boxes:
        union = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
        crop_box = geo.compute_square_crop(union, orig_rgb.width, orig_rgb.height)
    else:
        side = min(orig_rgb.width, orig_rgb.height)
        crop_box = [0, 0, side, side]

    tile, header_h, gap = 420, 28, 6
    font = load_font(13)
    clean = orig_rgb.crop(tuple(crop_box)).resize((tile, tile), Image.Resampling.BICUBIC)

    def to_tile(b):
        b100 = geo.bbox_px_to_100(b, crop_box)
        return tuple(v / 100.0 * (tile - 1) for v in b100)

    comp = Image.new("RGB", (tile * 3 + gap * 2, header_h + tile), (20, 24, 30))
    cdraw = ImageDraw.Draw(comp)
    comp.paste(clean, (0, header_h))
    cdraw.text((8, 6), f"1. Clean [{target_class}]", fill=(235, 240, 245), font=font)

    p2 = clean.copy()
    if ref_bbox:
        draw_dashed_rect(ImageDraw.Draw(p2), to_tile(ref_bbox), color=(255, 72, 72))
    comp.paste(p2, (tile + gap, header_h))
    cdraw.text((tile + gap + 8, 6), f"2. {ref_label}" if ref_bbox else "2. (no reference box)", fill=(255, 130, 130), font=font)

    p3 = clean.copy()
    if final_bbox:
        ImageDraw.Draw(p3).rectangle([int(round(v)) for v in to_tile(final_bbox)], outline=(40, 255, 120), width=2)
    comp.paste(p3, ((tile + gap) * 2, header_h))
    cdraw.text(((tile + gap) * 2 + 8, 6), "3. Green=AI final" if final_bbox else "3. AI abstained / no box",
               fill=(90, 255, 150), font=font)
    out_compare.parent.mkdir(parents=True, exist_ok=True)
    comp.save(out_compare, quality=92)

    ctx_w, ctx_h = 640, 360
    scale = min(ctx_w / orig_rgb.width, ctx_h / orig_rgb.height)
    nw, nh = int(round(orig_rgb.width * scale)), int(round(orig_rgb.height * scale))
    ox, oy = (ctx_w - nw) // 2, (ctx_h - nh) // 2
    ctx = Image.new("RGB", (ctx_w, ctx_h), (18, 22, 28))
    ctx.paste(orig_rgb.resize((nw, nh), Image.Resampling.BICUBIC), (ox, oy))
    dx = ImageDraw.Draw(ctx)

    def to_ctx(b):
        return [int(round(ox + b[0] * scale)), int(round(oy + b[1] * scale)),
                int(round(ox + b[2] * scale)), int(round(oy + b[3] * scale))]

    if ref_bbox:
        dx.rectangle(to_ctx(ref_bbox), outline=(255, 72, 72), width=2)
    if final_bbox:
        dx.rectangle(to_ctx(final_bbox), outline=(40, 255, 120), width=2)
    out_context.parent.mkdir(parents=True, exist_ok=True)
    ctx.save(out_context, quality=90)
