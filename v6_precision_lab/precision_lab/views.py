"""P2 precision view: coarse-to-fine second pass with a denser, four-sided 0~100 ruler.

Compared with the v4 R1 view (512 px tile, rulers on top/left, ticks every 5):
* the crop is recomputed (1.6x) around the R1 box, so loose first boxes get zoomed in further;
* the ruler tile is 840 px (~1.6x pixels per unit) and carries ticks every 1 unit, faint grid every 5,
  labelled lines every 10, on all FOUR sides, so right/bottom edges are read next to a labelled axis;
* the current box is shown only by corner marks, leaving the edge pixels themselves unoccluded;
* dark or flat crops get automatic contrast enhancement (CLAHE when OpenCV is available).
Total size 1300x906 (~1.18 MP), i.e. within typical VLM input limits without downscaling.
"""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageOps, ImageStat

from aqe_pipeline import geometry as geo
from aqe_pipeline.render import load_font

TILE = 840
PAD = 34
CLEAN = 384
GAP = 10
HEADER = 40


def maybe_enhance(crop: Image.Image):
    """Return (image, label). Enhances only dark (mean L < 70) or flat (std L < 28) crops."""
    stat = ImageStat.Stat(crop.convert("L"))
    mean, std = stat.mean[0], stat.stddev[0]
    if mean >= 70 and std >= 28:
        return crop, ""
    try:
        import cv2
        import numpy as np

        lab = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)), "CLAHE"
    except ImportError:
        return ImageOps.autocontrast(crop, cutoff=1), "autocontrast"


def _corner_marks(draw, rect, color=(255, 214, 0), width=2):
    x1, y1, x2, y2 = rect
    arm = max(10, min(28, int(0.18 * min(x2 - x1, y2 - y1))))
    for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        draw.line([(cx, cy), (cx + dx * arm, cy)], fill=color, width=width)
        draw.line([(cx, cy), (cx, cy + dy * arm)], fill=color, width=width)


def render_precision_view(orig_rgb: Image.Image, crop_box, box_px, target_class: str, enhance: bool = True):
    crop = orig_rgb.crop(tuple(crop_box))
    crop, enh = maybe_enhance(crop) if enhance else (crop, "")
    tile = crop.resize((TILE, TILE), Image.Resampling.BICUBIC)
    clean = crop.resize((CLEAN, CLEAN), Image.Resampling.BICUBIC)

    rx0 = CLEAN + GAP + PAD
    ry0 = PAD
    width = rx0 + TILE + PAD
    height = max(HEADER + CLEAN + 60, PAD + TILE + PAD)
    canvas = Image.new("RGB", (width, height), (22, 26, 32))
    canvas.paste(clean, (0, HEADER))

    grid = Image.new("RGBA", (TILE, TILE), (0, 0, 0, 0))
    g = ImageDraw.Draw(grid)
    for u in range(5, 100, 5):
        p = int(round(u / 100.0 * (TILE - 1)))
        col = (255, 255, 190, 90) if u == 50 else ((255, 255, 255, 70) if u % 10 == 0 else (255, 255, 255, 34))
        g.line([(p, 0), (p, TILE)], fill=col, width=1)
        g.line([(0, p), (TILE, p)], fill=col, width=1)
    canvas.paste(Image.alpha_composite(tile.convert("RGBA"), grid).convert("RGB"), (rx0, ry0))

    d = ImageDraw.Draw(canvas)
    f_hdr, f_sm = load_font(14), load_font(12)
    title = f"P2 precision | Target: [{target_class}] | yellow corners = current box"
    d.text((6, 6), title + (f" | {enh}" if enh else ""), fill=(245, 248, 255), font=f_hdr)
    d.text((6, HEADER + CLEAN + 8), "Left: clean view (same region)", fill=(170, 182, 198), font=f_sm)
    d.text((6, HEADER + CLEAN + 26), "Right: ruler on all 4 sides, tick = 1 unit", fill=(170, 182, 198), font=f_sm)

    for u in range(0, 101):
        off = int(round(u / 100.0 * (TILE - 1)))
        ln = 9 if u % 10 == 0 else (6 if u % 5 == 0 else 3)
        col = (235, 240, 245) if u % 5 == 0 else (140, 150, 165)
        x, y = rx0 + off, ry0 + off
        d.line([(x, ry0 - ln), (x, ry0)], fill=col)                       # top
        d.line([(x, ry0 + TILE), (x, ry0 + TILE + ln)], fill=col)         # bottom
        d.line([(rx0 - ln, y), (rx0, y)], fill=col)                       # left
        d.line([(rx0 + TILE, y), (rx0 + TILE + ln, y)], fill=col)         # right
        if u % 10 == 0:
            lbl = str(u)
            tw = d.textlength(lbl, font=f_sm)
            d.text((x - tw / 2, ry0 - 9 - 14), lbl, fill=(240, 244, 248), font=f_sm)
            d.text((x - tw / 2, ry0 + TILE + 10), lbl, fill=(240, 244, 248), font=f_sm)
            d.text((rx0 - 10 - tw - 2, y - 7), lbl, fill=(240, 244, 248), font=f_sm)
            d.text((rx0 + TILE + 11, y - 7), lbl, fill=(240, 244, 248), font=f_sm)

    b100 = geo.bbox_px_to_100(box_px, crop_box)
    rect = [rx0 + v / 100.0 * (TILE - 1) if i % 2 == 0 else ry0 + v / 100.0 * (TILE - 1) for i, v in enumerate(b100)]
    _corner_marks(d, [int(round(v)) for v in rect])
    return canvas, enh
