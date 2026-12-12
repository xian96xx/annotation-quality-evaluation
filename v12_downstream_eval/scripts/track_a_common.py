"""Shared, dependency-free pieces of v12 Track A (unit-tested): sample filter, defect schedule, YOLO label I/O,
split checks, per-arm label isolation, AP / paired bootstrap and the gap-recovery number.

Everything large (images, labels, weights, runs) lives under BASE_DIR outside Git (see ../.gitignore).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

V12 = Path(__file__).resolve().parent.parent
REPO = V12.parent
DEFAULT_BASE = Path(os.environ.get("TRACK_A_BASE", r"D:\GPU-Workspace\Models\track_a_dut_downstream"))

SEED = 20261212
SPLIT_SIZES = {"train": 1000, "val": 200, "test": 400}
HF_SPLIT = {"train": "train", "val": "validation", "test": "test"}  # our split -> Hugging Face split
DEFECT_SCHEDULE = {"loose_box": 250, "clipped_edge": 250, "offset_drift": 200, "clean_gt": 300}
ARMS = ("dirty", "qwen4_cleaned", "clean_oracle")
TRAIN_LABELS = {"dirty": "labels_dirty", "qwen4_cleaned": "labels_cleaned", "clean_oracle": "labels_oracle"}
LABEL = "drone"
IOU_THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]  # 0.50 .. 0.95


# ---------------------------------------------------------------- sampling
def keep_candidate(bboxes, img_w: int, img_h: int) -> list[float] | None:
    """The single xyxy box when the image passes the Track A filter, else None.

    single target; positive size; short side >= 25 px; long side <= 0.85 * min(w, h); >= 3 px from every border.
    """
    if not bboxes or len(bboxes) != 1:
        return None
    b = bboxes[0]
    if not (isinstance(b, (list, tuple)) and len(b) == 4):
        return None
    x1, y1, x2, y2 = [float(v) for v in b]
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    if min(bw, bh) < 25 or max(bw, bh) > 0.85 * min(img_w, img_h):
        return None
    if x1 < 3 or y1 < 3 or x2 > img_w - 3 or y2 > img_h - 3:
        return None
    return [x1, y1, x2, y2]


def sample_split(candidates: list[dict], n: int, seed: int, split: str) -> list[dict]:
    """Deterministic sample of n candidates (sorted by image_id first, so file order does not matter)."""
    pool = sorted(candidates, key=lambda c: str(c["image_id"]))
    if len(pool) < n:
        raise ValueError(f"{split}: only {len(pool)} images pass the filter, {n} wanted")
    return random.Random(f"{seed}:{split}").sample(pool, n)


def assert_disjoint(ids_by_split: dict[str, list]) -> None:
    seen: dict[str, str] = {}
    for split, ids in ids_by_split.items():
        if len(set(map(str, ids))) != len(ids):
            raise AssertionError(f"duplicate image_id inside {split}")
        for i in map(str, ids):
            if i in seen:
                raise AssertionError(f"image_id {i} is in both {seen[i]} and {split}")
            seen[i] = split


def defect_list(seed: int) -> list[str]:
    out = [d for d, k in DEFECT_SCHEDULE.items() for _ in range(k)]
    random.Random(seed).shuffle(out)
    return out


# ---------------------------------------------------------------- labels
def xyxy_to_yolo(b, img_w: int, img_h: int, cls: int = 0) -> str:
    x1, y1, x2, y2 = [float(v) for v in b]
    cx, cy = (x1 + x2) / 2.0 / img_w, (y1 + y2) / 2.0 / img_h
    w, h = (x2 - x1) / img_w, (y2 - y1) / img_h
    vals = [min(1.0, max(0.0, v)) for v in (cx, cy, w, h)]
    return f"{cls} " + " ".join(f"{v:.6f}" for v in vals)


def yolo_to_xyxy(line: str, img_w: int, img_h: int) -> list[float]:
    _, cx, cy, w, h = line.split()
    cx, cy, w, h = float(cx) * img_w, float(cy) * img_h, float(w) * img_w, float(h) * img_h
    return [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]


def write_label(path: Path, box, img_w: int, img_h: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xyxy_to_yolo(box, img_w, img_h) + "\n", encoding="utf-8")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(base: Path) -> dict:
    return json.loads((base / "manifest.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- arm isolation
def img2label_path(img_path: str) -> str:
    """Ultralytics' rule (ultralytics.data.utils.img2label_paths): last /images/ -> /labels/, suffix -> .txt."""
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    return sb.join(img_path.rsplit(sa, 1)).rsplit(".", 1)[0] + ".txt"


def link_or_copy(src: Path, dst: Path) -> str:
    """Hard link (same volume, no extra space; Path.resolve() does not follow it, unlike an NTFS junction);
    copy when linking is impossible. Returns 'link' or 'copy'."""
    import shutil

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return "exists"
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def arm_label_source(arm: str, split: str) -> str:
    """Which label set an arm trains / validates / tests on: only train differs between arms."""
    return TRAIN_LABELS[arm] if split == "train" else "labels_oracle"


# ---------------------------------------------------------------- metrics
def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def image_records(preds: list[dict], gt_box) -> list[tuple[float, float]]:
    """[(confidence, IoU with the single GT box)] per prediction, highest confidence first."""
    return sorted(((float(p["conf"]), iou(p["box"], gt_box)) for p in preds), key=lambda t: -t[0])


def average_precision(recs_per_image: list[list[tuple[float, float]]], thr: float) -> float:
    """Single-class AP (all-point interpolation) with one GT box per image; greedy by confidence, one match per GT."""
    flat = []
    for i, recs in enumerate(recs_per_image):
        for conf, v in recs:
            flat.append((conf, i, v))
    n_gt = len(recs_per_image)
    if n_gt == 0:
        return float("nan")
    flat.sort(key=lambda t: -t[0])
    matched = set()
    tp = fp = 0
    prec, rec = [], []
    for _conf, i, v in flat:
        if v >= thr and i not in matched:
            matched.add(i)
            tp += 1
        else:
            fp += 1
        prec.append(tp / (tp + fp))
        rec.append(tp / n_gt)
    ap, prev_r = 0.0, 0.0
    best = 0.0
    for k in range(len(prec) - 1, -1, -1):  # precision envelope from the right
        best = max(best, prec[k])
        prec[k] = best
    for p, r in zip(prec, rec):
        ap += (r - prev_r) * p
        prev_r = r
    return ap


def summary_metrics(recs_per_image) -> dict:
    aps = [average_precision(recs_per_image, t) for t in IOU_THRESHOLDS]
    top1 = [recs[0][1] if recs else 0.0 for recs in recs_per_image]
    return {"ap50": aps[0], "ap75": aps[5], "ap50_95": mean(aps), "top1_iou": mean(top1),
            "top1_hit50": mean(v >= 0.5 for v in top1)}


def paired_bootstrap(recs_a, recs_b, n: int = 1000, seed: int = 7, keys=("ap50", "ap50_95", "top1_iou")) -> dict:
    """95 % percentile CI of metric(B) - metric(A), resampling test images (the same draw for both arms).
    Captures test-set sampling only, not training-run randomness (one seed per arm)."""
    if len(recs_a) != len(recs_b):
        raise ValueError("paired bootstrap needs the same test images in both arms")
    k = len(recs_a)
    rng = random.Random(seed)
    diffs = {m: [] for m in keys}
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        ma = summary_metrics([recs_a[i] for i in idx])
        mb = summary_metrics([recs_b[i] for i in idx])
        for m in keys:
            diffs[m].append(mb[m] - ma[m])
    base_a, base_b = summary_metrics(recs_a), summary_metrics(recs_b)
    out = {}
    for m in keys:
        d = sorted(diffs[m])
        out[m] = {"diff": base_b[m] - base_a[m], "lo": d[int(0.025 * n)], "hi": d[int(0.975 * n) - 1]}
    return out


def gap_recovery(dirty: float, cleaned: float, oracle: float) -> float | None:
    """Share of the dirty -> oracle gap that cleaning closes, in percent (None when there is no gap)."""
    gap = oracle - dirty
    if abs(gap) < 1e-9:
        return None
    return 100.0 * (cleaned - dirty) / gap
