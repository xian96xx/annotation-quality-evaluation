"""Shared helpers for v8: a local VLM and Claude answering the same exam (see ../PREREG.md).

The statistics match v6 scripts/03_eval_heldout.py (same IoU rounding, same bootstrap and seed).
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from pathlib import Path

V8 = Path(__file__).resolve().parent.parent
REPO = V8.parent
# set name -> module that owns its data and the original Claude run (runs/<set>_r1)
SETS = {"heldout": "v6_precision_lab", "heldout2": "v6_precision_lab", "heldout3": "v6_precision_lab",
        "drone": "v7_sam_refine", "drone2": "v7_sam_refine"}
DOMAIN = {"heldout": "coco", "heldout2": "coco", "heldout3": "coco", "drone": "drone", "drone2": "drone"}
TINY_PX = 35.0      # PREREG: only targets whose GT short side >= 35 px are scored
NI_MARGIN = 0.03    # PREREG: non-inferiority margin for mean IoU (local R1 - Claude R1)
GOOD_IOU = 0.75     # "good box" threshold used in triage tables (proxy, as in v6/v7)
DAMAGE_IOU = 0.90   # a clean input box (IoU 1.0) counts as damaged when the output falls below this


def claude_run(name: str) -> Path:
    return REPO / SETS[name] / "runs" / f"{name}_r1"


def gt_path(name: str) -> Path:
    return REPO / SETS[name] / "data" / name / "_eval" / "gt_key.json"


def ro(db: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def run_config(db: Path) -> dict:
    conn = ro(db)
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = 'config'").fetchone()
    finally:
        conn.close()
    return json.loads(row[0])


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return round(inter / u, 4) if u > 0 else 0.0


def boot_ci(diffs, n=2000, seed=7):
    """Item-level bootstrap of the mean difference, 95% percentile interval."""
    rng = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(k)) / k for _ in range(n))
    return round(means[int(0.025 * n)], 4), round(means[int(0.975 * n) - 1], 4)


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def median(xs) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def short_side(b) -> float:
    return min(b[2] - b[0], b[3] - b[1])


def sha256_file(p: Path) -> str | None:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def non_inferior(ci_low: float, margin: float = NI_MARGIN) -> bool:
    """PREREG decision: the local model may replace Claude for R1 when the CI lower bound of
    (local - Claude) mean IoU stays above -margin."""
    return ci_low > -margin


def decision_correct(action: str, defect: str) -> bool:
    """R1 should keep a clean box and refine an injected defect."""
    return (action == "refine") == (defect != "clean_gt")


def is_fallback(note: str) -> bool:
    """Engine notes for answers that could not be used as given (parse error, illegal box, abstention)."""
    note = note or ""
    return note.startswith("parse_error") or "guardrail_fallback" in note or note.startswith("abstained")
