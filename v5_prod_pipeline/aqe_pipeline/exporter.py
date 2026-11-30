"""Export X-AnyLabeling JSON (4-point rectangles) into a separate folder + a review queue CSV.

Per-shape outcome is written into ``description`` as a bracket tag so that a reviewer can filter in
X-AnyLabeling; the original JSON / images are never touched:

    [aqe:auto_accepted]            AI box, no triage signal
    [aqe:needs_review(...)]        AI box, triage signals listed (not yet reviewed)
    [aqe:audit_sample]             AI box, randomly sampled for audit
    [aqe:human_accepted]           AI box accepted in the workbench
    [aqe:needs_fix]                AI box kept as a starting point, reviewer asked for manual fix
    [aqe:human_rejected_original_kept]  reviewer rejected the AI box, original geometry kept
    [aqe:p0_invalid_geometry]      original geometry invalid, kept as-is for manual fix
    [aqe:rule_pass_unrefined]      route=flagged and no L1 tag: original kept, not AI-verified
    [aqe:pending]                  run not finished for this box: original kept
Protected shapes (flags.aqe_skip / "aqe:skip") are copied unchanged.
"""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

from . import io_formats as iof
from . import store

VERDICT_TAG = {"采纳": "aqe:human_accepted", "需微调": "aqe:needs_fix", "不采纳": "aqe:human_rejected_original_kept"}


def _tag_for(b) -> tuple[str, bool]:
    """Return (tag, use_ai_box)."""
    if b["state"] != "final":
        return "aqe:pending", False
    if b["route"] == "p0":
        return "aqe:p0_invalid_geometry", False
    if b["route"] == "rule_pass" and not b["human_verdict"]:
        return "aqe:rule_pass_unrefined", False
    if b["human_verdict"] in VERDICT_TAG:
        return VERDICT_TAG[b["human_verdict"]], b["human_verdict"] != "不采纳"
    reasons = store.jl(b["review_reasons_json"], [])
    if b["status"] == "audit_sample":
        return "aqe:audit_sample", True
    if reasons:
        return f"aqe:needs_review({';'.join(reasons)})", True
    return "aqe:auto_accepted", True


def export_run(conn, workdir: Path, export_dir: Path) -> dict:
    images = conn.execute("SELECT * FROM images ORDER BY image_id").fetchall()
    input_dirs = {Path(r["path"]).parent for r in images} | {Path(r["input_root"]) for r in images if r["input_root"]}
    iof.assert_export_dir_safe(export_dir, input_dirs)
    export_dir.mkdir(parents=True, exist_ok=True)
    source_jsons = {Path(r["source_json_path"]).resolve() for r in images if r["source_json_path"]}

    n_json, n_shapes = 0, 0
    review_rows = []
    for img in images:
        boxes = conn.execute("SELECT * FROM boxes WHERE image_id = ? ORDER BY box_id", (img["image_id"],)).fetchall()
        if not boxes:
            continue
        base = iof.load_labelme_json(Path(img["source_json_path"])) if img["source_json_path"] else None
        replacements: dict[int, dict] = {}
        additions: list[dict] = []
        for b in boxes:
            if b["route"] == "protected":
                continue
            tag, use_ai = _tag_for(b)
            final = store.jl(b["final_bbox_json"])
            orig = store.jl(b["orig_bbox_json"])
            coords = final if (use_ai and final) else orig
            if b["needs_review"] or b["human_verdict"] in ("需微调", "不采纳") or b["route"] == "p0":
                review_rows.append({
                    "image": img["rel_path"], "label": b["label"], "mode": b["mode"], "status": b["status"],
                    "human_verdict": b["human_verdict"], "reasons": ";".join(store.jl(b["review_reasons_json"], [])),
                    "final_bbox": json.dumps(final) if final else "", "orig_bbox": json.dumps(orig) if orig else "",
                })
            if b["shape_index"] is not None and base is not None:
                shp = copy.deepcopy(base["shapes"][b["shape_index"]])
                if coords and b["route"] != "p0":
                    shp["points"] = iof.rect_points(coords)
                shp["shape_type"] = "rectangle"
                shp["description"] = iof.tagged_description(shp.get("description", ""), tag)
                replacements[b["shape_index"]] = shp
                n_shapes += 1
            elif coords:  # zero-box results and CSV-sourced boxes become new shapes
                gid = None
                if (b["track_key"] or "").count("|") >= 2:
                    g = b["track_key"].rsplit("|", 1)[-1]
                    gid = int(g) if g.isdigit() else None
                additions.append(iof.new_rect_shape(b["label"], coords, f"[{tag}]", gid))
                n_shapes += 1
        if base is None and not additions:
            continue
        out_p = (export_dir / img["rel_path"]).with_suffix(".json")
        if out_p.resolve() in source_jsons:
            raise ValueError(f"refusing to overwrite a source annotation: {out_p}")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        doc = iof.build_export_doc(base, Path(img["path"]), out_p, img["width"], img["height"], replacements, additions)
        out_p.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        n_json += 1

    queue_csv = export_dir / "review_queue.csv"
    with queue_csv.open("w", encoding="utf-8-sig", newline="") as f:
        cols = ["image", "label", "mode", "status", "human_verdict", "reasons", "final_bbox", "orig_bbox"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(review_rows)
    manifest = {"json_files": n_json, "shapes_written": n_shapes, "review_rows": len(review_rows),
                "workdir": str(workdir), "note": "imagePath points to the original images; originals untouched"}
    (export_dir / "_export_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"export_dir": str(export_dir), **manifest, "review_queue_csv": str(queue_csv)}
