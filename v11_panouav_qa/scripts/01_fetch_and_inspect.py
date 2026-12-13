"""Fetch PanoUAV-AntiUAV-V1 sequences (full lightweight ZIP or HTTP-Range review segments) and inspect metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from panouav_qa.dataset import (
    download_sequence_zip,
    fetch_manifest,
    fetch_review_segments,
    fetch_zip_members_via_range,
    load_sequence,
)
from panouav_qa.erp_geometry import erp_center_angles


def _summarize_sequence(
    seq_dir: Path,
    camera: str,
    sequence: str,
    review_rows: list[dict[str, str]],
) -> dict[str, Any]:
    frames = load_sequence(seq_dir)
    manual_count = sum(1 for f in frames if f.is_manual)
    empty_count = sum(1 for f in frames if f.is_empty)
    wrap_count = sum(1 for f in frames if any(t["box"].wrapped for t in f.targets))
    high_el_count = 0
    scores: list[float] = []
    for f in frames:
        if f.primary_target is not None:
            _, el = erp_center_angles(f.primary_target["box"])
            if abs(el) >= 30.0:
                high_el_count += 1
        if f.tracker_score is not None:
            scores.append(f.tracker_score)

    seq_reviews = [r for r in review_rows if r["sequence"] == sequence]
    return {
        "camera": camera,
        "sequence": sequence,
        "seq_dir": str(seq_dir),
        "loaded_frames": len(frames),
        "frame_min": frames[0].frame_index if frames else None,
        "frame_max": frames[-1].frame_index if frames else None,
        "manual_frames": manual_count,
        "auto_frames": len(frames) - manual_count,
        "empty_frames": empty_count,
        "seam_crossing_frames": wrap_count,
        "high_elevation_frames": high_el_count,
        "min_tracker_score": round(min(scores), 4) if scores else None,
        "review_segments": seq_reviews,
    }


def _select_range_review_targets(
    manifest: dict[str, Any],
    review_rows: list[dict[str, str]],
    exclude_sequences: set[str],
    limit: int,
) -> list[tuple[dict[str, Any], dict[str, str]]]:
    by_seq = {a["sequence"]: a for a in manifest.get("archives", [])}
    candidates: list[tuple[int, float, dict[str, Any], dict[str, str]]] = []
    for row in review_rows:
        seq = row["sequence"]
        if seq in exclude_sequences or seq not in by_seq:
            continue
        arch = by_seq[seq]
        iou_str = row.get("next_anchor_iou", "")
        iou_val = float(iou_str) if iou_str != "" else 1.0
        # Prefer low next_anchor_iou segments and smaller archives
        is_low_iou = 0 if iou_val < 0.3 else 1
        candidates.append((is_low_iou, float(arch["archive_bytes"]), arch, row))

    candidates.sort(key=lambda item: (item[0], item[1]))
    picked: list[tuple[dict[str, Any], dict[str, str]]] = []
    seen_seqs: set[str] = set()
    for _, _, arch, row in candidates:
        seq = arch["sequence"]
        if seq in seen_seqs:
            continue
        seen_seqs.add(seq)
        picked.append((arch, row))
        if len(picked) >= limit:
            break
    return picked


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and inspect PanoUAV-AntiUAV-V1 sequences.")
    parser.add_argument(
        "--sequence",
        default="CAM_001_1960/VID_20260729_211000_712.zip",
        help="Full sequence ZIP to download and verify via SHA-256.",
    )
    parser.add_argument(
        "--fetch-review-samples",
        type=int,
        default=1,
        help="Number of high-risk review_segments sequences to fetch selectively via HTTP Range.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download cached files.")
    args = parser.parse_args()

    dataset_dir = MODULE_ROOT / "dataset"
    cache_dir = dataset_dir / "cache"
    range_dir = dataset_dir / "range_segments"

    manifest = fetch_manifest(cache_dir, force=args.force)
    review_rows = fetch_review_segments(cache_dir, force=args.force)
    by_archive = {a["archive"]: a for a in manifest.get("archives", [])}

    inventory: list[dict[str, Any]] = []
    fetched_seqs: set[str] = set()

    if args.sequence:
        arch_info = by_archive.get(args.sequence)
        expected_sha = arch_info["sha256"] if arch_info else None
        print(f"[download] Fetching {args.sequence} (sha256={expected_sha or 'unverified'})...")
        seq_dir = download_sequence_zip(
            args.sequence,
            cache_dir,
            expected_sha256=expected_sha,
            force=args.force,
        )
        cam, seq = args.sequence.replace("\\", "/").split("/")[0], Path(args.sequence).stem
        fetched_seqs.add(seq)
        inventory.append(_summarize_sequence(seq_dir, cam, seq, review_rows))

    if args.fetch_review_samples > 0:
        targets = _select_range_review_targets(
            manifest,
            review_rows,
            exclude_sequences=fetched_seqs,
            limit=args.fetch_review_samples,
        )
        for arch, row in targets:
            anchor = int(row["anchor_frame"])
            end = int(row["end_frame"])
            # Fetch anchor context, segment tail/middle, and next anchor for verification
            needed = [1, anchor]
            needed.extend(range(max(1, anchor + 1), min(anchor + 10, end + 1)))
            needed.extend(range(max(1, end - 12), end + 2))
            needed = sorted(set(needed))
            print(
                f"[http-range] Fetching {len(needed)} frames from {arch['archive']} "
                f"(segment {anchor}-{end}, next_anchor_iou={row['next_anchor_iou'] or 'N/A'})..."
            )
            seq_dir = fetch_zip_members_via_range(arch["archive"], needed, range_dir)
            fetched_seqs.add(arch["sequence"])
            inventory.append(_summarize_sequence(seq_dir, arch["camera"], arch["sequence"], review_rows))

    inv_path = dataset_dir / "sequence_inventory.json"
    inv_path.parent.mkdir(parents=True, exist_ok=True)
    inv_path.write_text(json.dumps(inventory, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Sequence Inventory ===")
    for item in inventory:
        print(
            f"- {item['camera']}/{item['sequence']}: "
            f"frames={item['loaded_frames']} ({item['frame_min']}..{item['frame_max']}), "
            f"manual={item['manual_frames']}, auto={item['auto_frames']}, "
            f"empty={item['empty_frames']}, high_el={item['high_elevation_frames']}, "
            f"seam={item['seam_crossing_frames']}, min_score={item['min_tracker_score']}, "
            f"review_segs={len(item['review_segments'])}"
        )
    print(f"Saved inventory to {inv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
