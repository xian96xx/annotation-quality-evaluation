"""Select stratified PanoUAV QA frames, render baseline & PVR+CTM+GTS views, and export blind queues."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from panouav_qa.dataset import FrameAnnotation, find_anchor_frame, load_sequence
from panouav_qa.erp_geometry import erp_center_angles
from panouav_qa.motion import compute_track_kinematics
from panouav_qa.store import QAStore
from panouav_qa.visual_composer import compose_qa_view


def _discover_sequences(dataset_dir: Path) -> list[dict[str, Any]]:
    inv_path = dataset_dir / "sequence_inventory.json"
    if inv_path.exists():
        return json.loads(inv_path.read_text(encoding="utf-8"))

    discovered: list[dict[str, Any]] = []
    for base in (dataset_dir / "cache" / "extracted", dataset_dir / "range_segments"):
        if not base.exists():
            continue
        for cam_dir in sorted(base.iterdir()):
            if not cam_dir.is_dir():
                continue
            for seq_dir in sorted(cam_dir.iterdir()):
                if seq_dir.is_dir() and any(seq_dir.glob("frame_*.json")):
                    discovered.append(
                        {
                            "camera": cam_dir.name,
                            "sequence": seq_dir.name,
                            "seq_dir": str(seq_dir),
                            "review_segments": [],
                        }
                    )
    return discovered


def _match_review_segment(
    frame_idx: int,
    review_segments: list[dict[str, str]],
) -> dict[str, str] | None:
    for seg in review_segments:
        a = int(seg["anchor_frame"])
        e = int(seg["end_frame"])
        if a < frame_idx <= e:
            return seg
    return None


def _select_stratified_candidates(
    seq_entries: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {
        "review_segment": [],
        "empty_frame": [],
        "seam_or_high_elev": [],
        "manual_clean": [],
        "propagated_general": [],
    }

    for entry in seq_entries:
        seq_dir = Path(entry["seq_dir"])
        frames = load_sequence(seq_dir)
        rev_segs = entry.get("review_segments", [])
        if not frames:
            continue

        # Identify first manual frame so we prefer a distinct later manual frame as manual_clean test
        manual_frames = [f for f in frames if f.is_manual and not f.is_empty]
        first_manual_idx = manual_frames[0].frame_index if manual_frames else None

        for fr in frames:
            if not fr.image_path.exists():
                continue
            track_id = fr.primary_target.get("track_id") if fr.primary_target else None
            anchor = find_anchor_frame(frames, fr.frame_index, track_id=track_id)
            if anchor is None:
                continue

            el_deg = None
            is_seam = False
            if fr.primary_target is not None:
                _, el_deg = erp_center_angles(fr.primary_target["box"])
                box = fr.primary_target["box"]
                is_seam = box.wrapped or box.x1 <= 16.0 or box.x2 >= box.width - 16.0

            rev_match = _match_review_segment(fr.frame_index, rev_segs)
            next_iou = (
                float(rev_match["next_anchor_iou"])
                if rev_match and rev_match.get("next_anchor_iou", "") != ""
                else None
            )

            item = {
                "camera": entry["camera"],
                "sequence": entry["sequence"],
                "seq_dir": seq_dir,
                "frames": frames,
                "frame": fr,
                "next_anchor_iou": next_iou,
                "elevation_deg": el_deg,
                "is_seam": is_seam,
            }

            if fr.is_empty:
                buckets["empty_frame"].append(item)
            elif rev_match is not None and not fr.is_manual:
                buckets["review_segment"].append(item)
            elif is_seam or (el_deg is not None and abs(el_deg) >= 30.0):
                buckets["seam_or_high_elev"].append(item)
            elif fr.is_manual:
                if fr.frame_index != first_manual_idx or len(manual_frames) == 1:
                    buckets["manual_clean"].append(item)
            else:
                buckets["propagated_general"].append(item)

    # Sort each bucket to pick the most informative representatives first
    buckets["review_segment"].sort(
        key=lambda it: (
            it["frame"].tracker_score if it["frame"].tracker_score is not None else 1.0,
            -it["frame"].frame_index,
        )
    )
    buckets["propagated_general"].sort(
        key=lambda it: (
            it["frame"].tracker_score if it["frame"].tracker_score is not None else 1.0,
            -abs(it["frame"].frame_index - (it["frame"].manual_anchor_frame or 1)),
        )
    )

    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()

    def _take(cat: str, quota: int) -> None:
        # Spread across sequences if multiple exist
        seq_counts: dict[str, int] = {}
        pool = sorted(
            buckets[cat],
            key=lambda it: seq_counts.get(it["sequence"], 0),
        )
        taken = 0
        for it in pool:
            if len(selected) >= limit or taken >= quota:
                break
            key = (it["sequence"], it["frame"].frame_index)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            selected.append({**it, "category": cat})
            seq_counts[it["sequence"]] = seq_counts.get(it["sequence"], 0) + 1
            taken += 1

    # Stratified allocation
    _take("review_segment", max(2, limit // 3))
    _take("empty_frame", max(1, limit // 6))
    _take("seam_or_high_elev", max(1, limit // 6))
    _take("manual_clean", max(2, limit // 5))
    for fallback_cat in ("propagated_general", "review_segment", "manual_clean", "empty_frame"):
        if len(selected) >= limit:
            break
        _take(fallback_cat, limit - len(selected))

    return selected[:limit]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build stratified PanoUAV QA views and blind VLM queues.")
    parser.add_argument("--limit", type=int, default=12, help="Total number of QA frames to prepare.")
    parser.add_argument(
        "--projection",
        default="auto",
        choices=("auto", "erp", "perspective"),
        help="Projection mode for local inspection windows.",
    )
    parser.add_argument("--seed", type=int, default=20261211, help="Shuffle seed for blind queues.")
    args = parser.parse_args()

    dataset_dir = MODULE_ROOT / "dataset"
    results_dir = MODULE_ROOT / "results"
    views_dir = results_dir / "views"
    queue_dir = results_dir / "queue"
    queue_dir.mkdir(parents=True, exist_ok=True)

    seq_entries = _discover_sequences(dataset_dir)
    if not seq_entries:
        raise RuntimeError("No fetched sequences found. Run 01_fetch_and_inspect.py first.")

    selected = _select_stratified_candidates(seq_entries, limit=args.limit)
    if not selected:
        raise RuntimeError("No eligible frames found in discovered sequences.")

    store = QAStore(results_dir / "panouav_qa.sqlite")
    queues: dict[str, list[dict[str, Any]]] = {"baseline": [], "pvr_ctm_gts": []}

    try:
        for item in selected:
            fr: FrameAnnotation = item["frame"]
            frames: list[FrameAnnotation] = item["frames"]
            sample_id = f"{item['sequence']}_f{fr.frame_index:06d}"

            kin = compute_track_kinematics(frames, fr.frame_index)
            view_paths: dict[str, str] = {}
            last_meta: dict[str, Any] = {}

            for variant in ("baseline", "pvr_ctm_gts"):
                out_png = views_dir / variant / f"{sample_id}.png"
                meta = compose_qa_view(
                    frames,
                    fr.frame_index,
                    out_png,
                    variant=variant,
                    projection=args.projection,
                )
                view_paths[variant] = str(out_png)
                last_meta = meta
                queues[variant].append(
                    {
                        "sample_id": sample_id,
                        "image_path": str(out_png),
                        "candidate_mode": "empty" if fr.is_empty else "boxed",
                        "prompt_path": str(
                            MODULE_ROOT
                            / "prompts"
                            / ("pano_qa_baseline.md" if variant == "baseline" else "pano_qa_pvr_ctm_gts.md")
                        ),
                    }
                )

            store.upsert_sample(
                {
                    "sample_id": sample_id,
                    "camera": item["camera"],
                    "sequence": item["sequence"],
                    "frame_index": fr.frame_index,
                    "category": item["category"],
                    "is_manual": fr.is_manual,
                    "is_empty": fr.is_empty,
                    "tracker_score": fr.tracker_score,
                    "next_anchor_iou": item["next_anchor_iou"],
                    "elevation_deg": last_meta.get("elevation_deg"),
                    "is_seam_crossing": last_meta.get("is_seam_crossing", False),
                    "projection_used": last_meta.get("projection_used", "erp_wraparound"),
                    "motion_flags": kin["flags"],
                    "view_paths": view_paths,
                }
            )
    finally:
        store.close()

    rng = random.Random(args.seed)
    for variant, items in queues.items():
        rng.shuffle(items)
        q_path = queue_dir / f"blind_queue_{variant}.json"
        q_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Exported {len(items)} blind items -> {q_path}")

    cat_counts: dict[str, int] = {}
    for item in selected:
        cat_counts[item["category"]] = cat_counts.get(item["category"], 0) + 1
    print("Stratified sample counts:", json.dumps(cat_counts, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
