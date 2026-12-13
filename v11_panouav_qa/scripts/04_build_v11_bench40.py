"""Build the 40-frame multi-sequence stratified PanoUAV-AntiUAV-V1 benchmark (bench40)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

from PIL import Image

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from panouav_qa.dataset import (
    HF_REPO_BASE,
    _parse_zip_central_directory,
    fetch_manifest,
    fetch_review_segments,
    fetch_zip_members_via_range,
    load_sequence,
)
from panouav_qa.erp_geometry import erp_center_angles, extract_target_view
from panouav_qa.motion import compute_track_kinematics
from panouav_qa.store import QAStore
from panouav_qa.visual_composer import _resolve_inspection_box, compose_qa_view

_FRAME_NUM_RE = re.compile(r"frame_(\d+)\.json$")


def _scan_archive_cd(archive_info: dict[str, Any]) -> dict[str, Any]:
    archive = archive_info["archive"]
    url = f"{HF_REPO_BASE}/{archive}"
    entries = _parse_zip_central_directory(url, total_size=int(archive_info["archive_bytes"]))
    empty_cands: list[int] = []
    wrap_cands: list[int] = []
    frame_sizes: dict[int, int] = {}
    for fname, (_, _, uncomp_sz, _) in entries.items():
        m = _FRAME_NUM_RE.match(fname)
        if not m:
            continue
        fnum = int(m.group(1))
        frame_sizes[fnum] = uncomp_sz
        if uncomp_sz < 360 and fnum > 1:
            empty_cands.append(fnum)
        elif uncomp_sz > 1150:
            wrap_cands.append(fnum)

    # Prioritize boundary empty frames right after a non-empty frame
    empty_cands.sort()
    boundary_empty: list[int] = []
    for fnum in empty_cands:
        prev_sz = frame_sizes.get(fnum - 1)
        if prev_sz is not None and prev_sz >= 360:
            boundary_empty.append(fnum)
            if (fnum + 2) in empty_cands:
                boundary_empty.append(fnum + 2)
    if not boundary_empty:
        boundary_empty = empty_cands

    return {
        "archive": archive,
        "camera": archive_info["camera"],
        "sequence": archive_info["sequence"],
        "archive_bytes": int(archive_info["archive_bytes"]),
        "frame_nums": sorted(frame_sizes),
        "empty_cands": boundary_empty,
        "wrap_cands": sorted(wrap_cands),
    }


def _select_bench40(
    manifest: dict[str, Any],
    review_rows: list[dict[str, str]],
    bench_dir: Path,
    seed: int = 20261211,
) -> list[dict[str, Any]]:
    archives = sorted(manifest.get("archives", []), key=lambda a: int(a["archive_bytes"]))
    by_seq = {a["sequence"]: a for a in archives}

    # Scan ZIP Central Directories in batches until we have >= 6 empty-frame archives (up to 400 archives)
    print("[scan] Scanning ZIP central directories for empty frames and seam-crossing frames...")
    cd_results: list[dict[str, Any]] = []
    empty_pool: list[dict[str, Any]] = []
    wrap_pool: list[dict[str, Any]] = []

    batch_size = 100
    for start in range(0, min(len(archives), 400), batch_size):
        batch = archives[start : start + batch_size]
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(_scan_archive_cd, a) for a in batch]
            for fut in as_completed(futs):
                try:
                    res = fut.result()
                except Exception:
                    continue
                cd_results.append(res)
                if res["empty_cands"]:
                    empty_pool.append(res)
                if res["wrap_cands"]:
                    wrap_pool.append(res)
        if len(empty_pool) >= 6 and len(wrap_pool) >= 8:
            break

    empty_pool.sort(key=lambda r: r["archive_bytes"])
    wrap_pool.sort(key=lambda r: r["archive_bytes"])
    print(
        f"[scan] Scanned {len(cd_results)} archives: "
        f"{len(empty_pool)} with empty JSONs (<360B), {len(wrap_pool)} with wraparound JSONs (>1150B)"
    )

    selected: list[dict[str, Any]] = []
    used_keys: set[tuple[str, int]] = set()
    seq_quota: dict[str, int] = {}

    def _add_candidate(
        camera: str,
        sequence: str,
        archive: str,
        frame_idx: int,
        category: str,
        next_iou: float | None = None,
    ) -> bool:
        if (sequence, frame_idx) in used_keys:
            return False
        seq_dir = bench_dir / camera / sequence
        local_anchor = ((max(1, frame_idx) - 1) // 50) * 50 + 1
        needed = [1, local_anchor]
        if local_anchor > 51:
            needed.append(local_anchor - 50)
        for off in (-8, -6, -4, -2, -1, 0):
            if frame_idx + off >= 1:
                needed.append(frame_idx + off)
        needed = sorted(set(needed))

        fetch_zip_members_via_range(archive, needed, bench_dir, exts=(".json",))
        frames = load_sequence(seq_dir)
        by_idx = {f.frame_index: f for f in frames}
        fr = by_idx.get(frame_idx)
        if fr is None:
            return False

        if category == "empty_frame" and not fr.is_empty:
            return False
        if category == "manual_clean" and (not fr.is_manual or fr.is_empty):
            return False
        if category == "review_segment" and (fr.is_manual or fr.is_empty):
            return False

        if category == "seam_or_high_elev":
            if fr.primary_target is None:
                return False
            box = fr.primary_target["box"]
            _, el_deg = erp_center_angles(box)
            is_seam = box.wrapped or box.x1 <= 16.0 or box.x2 >= box.width - 16.0
            if not is_seam and abs(el_deg) < 30.0:
                return False

        non_empty_anchors = [
            f for f in frames if f.is_manual and not f.is_empty and f.frame_index <= frame_idx
        ]
        if not non_empty_anchors and frame_idx > 101:
            extra_kf = [k for k in range(1, frame_idx + 1, 50) if k not in by_idx]
            if extra_kf:
                fetch_zip_members_via_range(archive, extra_kf, bench_dir, exts=(".json",))
                frames = load_sequence(seq_dir)
                non_empty_anchors = [
                    f for f in frames if f.is_manual and not f.is_empty and f.frame_index <= frame_idx
                ]
        if not non_empty_anchors:
            return False

        if fr.is_empty:
            prior_non_empty = [f for f in frames if not f.is_empty and f.frame_index < frame_idx]
            if not prior_non_empty:
                return False

        anchor_idx = non_empty_anchors[0].frame_index
        jpg_needed = sorted(set(needed + [anchor_idx]))
        fetch_zip_members_via_range(archive, jpg_needed, bench_dir, exts=(".jpg",))
        frames = load_sequence(seq_dir)
        by_idx = {f.frame_index: f for f in frames}
        fr = by_idx.get(frame_idx)
        if fr is None or not fr.image_path.exists():
            return False

        used_keys.add((sequence, frame_idx))
        seq_quota[sequence] = seq_quota.get(sequence, 0) + 1
        selected.append(
            {
                "camera": camera,
                "sequence": sequence,
                "archive": archive,
                "seq_dir": seq_dir,
                "frame_index": frame_idx,
                "category": category,
                "next_anchor_iou": next_iou,
            }
        )
        print(f"  + [{len(selected):02d}/40] {category}: {sequence} f{frame_idx:06d}")
        return True

    # Stratum A: empty_frame (target 8, max 2 per sequence)
    for r in empty_pool:
        if sum(1 for s in selected if s["category"] == "empty_frame") >= 8:
            break
        added_here = 0
        for fnum in r["empty_cands"][:6]:
            if added_here >= 2 or sum(1 for s in selected if s["category"] == "empty_frame") >= 8:
                break
            if _add_candidate(r["camera"], r["sequence"], r["archive"], fnum, "empty_frame"):
                added_here += 1

    # Stratum B: seam_or_high_elev (target 7: 4 wraparound + 3 high elevation)
    for r in wrap_pool:
        if sum(1 for s in selected if s["category"] == "seam_or_high_elev") >= 4:
            break
        cands = r["wrap_cands"]
        fnum = cands[len(cands) // 2]
        _add_candidate(r["camera"], r["sequence"], r["archive"], fnum, "seam_or_high_elev")

    # Known high-elevation sequence + check a small sample of CD results concurrently
    _add_candidate("CAM_001_1960", "VID_20260729_211000_712", "CAM_001_1960/VID_20260729_211000_712.zip", 25, "seam_or_high_elev")
    _add_candidate("CAM_001_1960", "VID_20260729_211000_712", "CAM_001_1960/VID_20260729_211000_712.zip", 75, "seam_or_high_elev")

    if sum(1 for s in selected if s["category"] == "seam_or_high_elev") < 7:
        # Check remaining wrap_pool first (if any), then probe 15 archives' mid-frame JSONs
        for r in wrap_pool[4:10]:
            if sum(1 for s in selected if s["category"] == "seam_or_high_elev") >= 7:
                break
            if seq_quota.get(r["sequence"], 0) >= 1:
                continue
            fnum = r["wrap_cands"][len(r["wrap_cands"]) // 2]
            _add_candidate(r["camera"], r["sequence"], r["archive"], fnum, "seam_or_high_elev")

    # Stratum C: review_segment (target 15 across distinct sequences)
    rev_cands: list[tuple[int, int, dict[str, str], dict[str, Any]]] = []
    for row in review_rows:
        seq = row["sequence"]
        if seq not in by_seq:
            continue
        arch = by_seq[seq]
        iou_s = row.get("next_anchor_iou", "")
        iou_v = float(iou_s) if iou_s != "" else 1.0
        if int(row["end_frame"]) - int(row["anchor_frame"]) < 15:
            continue
        rev_cands.append((0 if iou_v < 0.3 else 1, int(arch["archive_bytes"]), row, arch))
    rev_cands.sort(key=lambda x: (x[0], x[1], float(x[2].get("min_score") or 1.0)))

    for _, _, row, arch in rev_cands:
        if sum(1 for s in selected if s["category"] == "review_segment") >= 15:
            break
        seq = arch["sequence"]
        if seq_quota.get(seq, 0) >= 2:
            continue
        a, e = int(row["anchor_frame"]), int(row["end_frame"])
        iou_v = float(row["next_anchor_iou"]) if row.get("next_anchor_iou", "") != "" else None
        for cand_f in (max(a + 12, e - 4), max(a + 10, a + int((e - a) * 0.65))):
            if sum(1 for s in selected if s["category"] == "review_segment") >= 15:
                break
            if seq_quota.get(seq, 0) >= 2:
                break
            _add_candidate(arch["camera"], seq, arch["archive"], cand_f, "review_segment", next_iou=iou_v)

    # Stratum D: manual_clean (target 10, frame >= 51 across distinct sequences)
    rng = random.Random(seed)
    manual_pool = [a for a in archives[:80] if int(a.get("frames", 0)) >= 100]
    rng.shuffle(manual_pool)
    for arch in manual_pool:
        if len(selected) >= 40:
            break
        if sum(1 for s in selected if s["category"] == "manual_clean") >= 10:
            break
        seq = arch["sequence"]
        if seq_quota.get(seq, 0) >= 2:
            continue
        for kf in (51, 101):
            if kf <= int(arch.get("last_frame", 0)):
                if _add_candidate(arch["camera"], seq, arch["archive"], kf, "manual_clean"):
                    break

    # Top up to 40 cleanly if any rare stratum fell short of target quota
    for _, _, row, arch in rev_cands:
        if len(selected) >= 40:
            break
        seq = arch["sequence"]
        if seq_quota.get(seq, 0) >= 3:
            continue
        a, e = int(row["anchor_frame"]), int(row["end_frame"])
        iou_v = float(row["next_anchor_iou"]) if row.get("next_anchor_iou", "") != "" else None
        _add_candidate(arch["camera"], seq, arch["archive"], max(a + 10, e - 8), "review_segment", next_iou=iou_v)

    for arch in manual_pool:
        if len(selected) >= 40:
            break
        seq = arch["sequence"]
        if seq_quota.get(seq, 0) >= 3:
            continue
        for kf in (51, 101, 151):
            if kf <= int(arch.get("last_frame", 0)):
                if _add_candidate(arch["camera"], seq, arch["archive"], kf, "manual_clean"):
                    break

    return selected[:40]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 40-frame stratified PanoUAV-V1 benchmark (bench40).")
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()

    cache_dir = MODULE_ROOT / "dataset" / "cache"
    bench_dir = MODULE_ROOT / "dataset" / "bench40"
    out_dir = MODULE_ROOT / "results" / "bench40"
    views_dir = out_dir / "views"
    local_clean_dir = views_dir / "local_clean"
    queue_dir = out_dir / "queue"
    local_clean_dir.mkdir(parents=True, exist_ok=True)
    queue_dir.mkdir(parents=True, exist_ok=True)

    manifest = fetch_manifest(cache_dir)
    review_rows = fetch_review_segments(cache_dir)

    selected = _select_bench40(manifest, review_rows, bench_dir, seed=args.seed)
    print(f"[build] Selected {len(selected)} frames across {len({s['sequence'] for s in selected})} sequences.")

    store = QAStore(out_dir / "bench40.sqlite")
    queues: dict[str, list[dict[str, Any]]] = {"baseline": [], "pvr_ctm_gts": []}
    manifest_records: list[dict[str, Any]] = []

    try:
        for item in selected:
            seq_dir = Path(item["seq_dir"])
            frames = load_sequence(seq_dir)
            by_idx = {f.frame_index: f for f in frames}
            fidx = int(item["frame_index"])
            fr = by_idx[fidx]
            sample_id = f"{item['sequence']}_f{fidx:06d}"

            kin = compute_track_kinematics(frames, fidx)
            view_paths: dict[str, str] = {}
            last_meta: dict[str, Any] = {}

            for variant in ("baseline", "pvr_ctm_gts"):
                out_png = views_dir / variant / f"{sample_id}.png"
                meta = compose_qa_view(frames, fidx, out_png, variant=variant, projection="auto")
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

            insp_box, is_empty = _resolve_inspection_box(frames, fidx)
            eff_scale = 3.0 if is_empty else 2.5
            with Image.open(fr.image_path) as raw_im:
                clean_crop, crop_box_448, crop_meta = extract_target_view(
                    raw_im,
                    insp_box,
                    projection="auto",
                    elevation_threshold_deg=30.0,
                    context_scale=eff_scale,
                    out_size=448,
                )
            clean_crop_path = local_clean_dir / f"{sample_id}.png"
            clean_crop.save(clean_crop_path, format="PNG")

            candidate_erp_box = None
            if not fr.is_empty and fr.primary_target is not None:
                b = fr.primary_target["box"]
                candidate_erp_box = [
                    round(b.x1, 2),
                    round(b.y1, 2),
                    round(min(float(b.width), b.x2), 2),
                    round(b.y2, 2),
                ]

            store.upsert_sample(
                {
                    "sample_id": sample_id,
                    "camera": item["camera"],
                    "sequence": item["sequence"],
                    "frame_index": fidx,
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

            manifest_records.append(
                {
                    "sample_id": sample_id,
                    "camera": item["camera"],
                    "sequence": item["sequence"],
                    "frame_index": fidx,
                    "category": item["category"],
                    "is_manual": fr.is_manual,
                    "is_empty": fr.is_empty,
                    "image_path": str(fr.image_path),
                    "local_clean_path": str(clean_crop_path),
                    "candidate_erp_box": candidate_erp_box,
                    "candidate_crop_box_448": [round(float(v), 2) for v in crop_box_448] if not fr.is_empty else None,
                    "projection_used": crop_meta["mode"],
                    "tracker_score": fr.tracker_score,
                    "next_anchor_iou": item["next_anchor_iou"],
                }
            )
    finally:
        store.close()

    rng = random.Random(args.seed)
    for variant, items in queues.items():
        rng.shuffle(items)
        q_path = queue_dir / f"blind_queue_{variant}.json"
        q_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    (out_dir / "bench40_manifest.json").write_text(
        json.dumps(manifest_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    cats: dict[str, int] = {}
    for m in manifest_records:
        cats[m["category"]] = cats.get(m["category"], 0) + 1
    print("bench40 category breakdown:", json.dumps(cats, ensure_ascii=False))
    print(f"Unique sequences: {len({m['sequence'] for m in manifest_records})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
