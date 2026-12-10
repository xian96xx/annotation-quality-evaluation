"""P2 precision pass for a v5 run whose R1 answers are applied (zero-API local_client queue).

  export: render P2 views around every R1 box, write an anonymized, shuffled queue
          (<out>/queue/<alias>.jpg + manifest.json + prompts/), keep the mapping in <out>/_keymap.json
  import: validate answers.json and map final_box_100 back to pixels with the v3/v4 guardrails
          (fallback = R1 box) -> <out>/p2_results.json
The v5 run database is opened read-only.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import precision_lab  # noqa: E402,F401  (puts v5 package on sys.path)
from aqe_pipeline import geometry as geo  # noqa: E402
from aqe_pipeline.render import load_image  # noqa: E402
from precision_lab.views import render_precision_view  # noqa: E402

V6_ROOT = Path(__file__).resolve().parent.parent
PROMPT = V6_ROOT / "prompts" / "p2_precision_prompt.md"


def r1_rows(r1_workdir: Path):
    db = (r1_workdir / "run.sqlite").resolve()
    conn = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT b.box_id, b.file_stem, b.label, b.r1_action, b.r1_bbox_json, i.path, i.rel_path, i.width, i.height "
        "FROM boxes b JOIN images i ON i.image_id = b.image_id "
        "WHERE b.mode = 'refine' AND b.route = 'vlm' AND b.r1_bbox_json != '' ORDER BY b.box_id").fetchall()
    conn.close()
    return rows


def cmd_export(args):
    out = Path(args.out)
    qdir = out / "queue"
    (qdir / "prompts").mkdir(parents=True, exist_ok=True)
    (out / "views").mkdir(parents=True, exist_ok=True)
    rows = r1_rows(Path(args.r1_workdir))
    if not rows:
        sys.exit("no applied R1 boxes found; run the v5 pipeline until R1 answers are imported and applied")
    items = []
    for r in rows:
        r1 = json.loads(r["r1_bbox_json"])
        crop = geo.compute_square_crop(r1, r["width"], r["height"])
        view, enh = render_precision_view(load_image(Path(r["path"])), crop, r1, r["label"])
        vp = out / "views" / f"{r['file_stem']}.jpg"
        view.save(vp, quality=93)
        items.append({"box_id": r["box_id"], "image": r["rel_path"], "label": r["label"], "r1_bbox": r1,
                      "r1_action": r["r1_action"], "crop_box": crop, "width": r["width"], "height": r["height"],
                      "enhance": enh, "view": str(vp)})
    random.Random(args.seed).shuffle(items)
    keymap, manifest = {}, {}
    for i, it in enumerate(items, 1):
        alias = f"p2_q{i:03d}"
        shutil.copyfile(it["view"], qdir / f"{alias}.jpg")
        keymap[alias] = it
        manifest[alias] = {"image": f"{alias}.jpg", "stage": "P2", "target_class": it["label"],
                           "prompt_file": f"prompts/{PROMPT.name}"}
    shutil.copyfile(PROMPT, qdir / "prompts" / PROMPT.name)
    (qdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "_keymap.json").write_text(json.dumps(keymap, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"P2 queue: {len(items)} views -> {qdir} (enhanced: {sum(1 for it in items if it['enhance'])})")


def cmd_import(args):
    out = Path(args.out)
    keymap = json.loads((out / "_keymap.json").read_text(encoding="utf-8"))
    answers = json.loads(Path(args.answers).read_text(encoding="utf-8-sig"))
    results, bad = {}, []
    for alias, obj in answers.items():
        it = keymap.get(alias)
        if it is None:
            bad.append((alias, "unknown alias"))
            continue
        vals = geo.validate_ruler_box((obj or {}).get("final_box_100"))
        conf = str((obj or {}).get("confidence", "")).lower()
        if vals is None or conf not in ("high", "medium", "low"):
            bad.append((alias, "final_box_100 must be a legal 0~100 box and confidence high/medium/low"))
            continue
        box, note = geo.validate_and_map_box(vals, it["crop_box"], it["width"], it["height"], it["r1_bbox"])
        results[it["box_id"]] = {"alias": alias, "image": it["image"], "p2_bbox": box, "guardrail": note,
                                 "confidence": conf, "enhance": it["enhance"], "raw": obj}
    for a, e in bad:
        print(f"  invalid {a}: {e}")
    if bad:
        sys.exit(2)
    (out / "p2_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"P2 imported {len(results)} answers -> {out / 'p2_results.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--r1-workdir", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--seed", type=int, default=20261202)
    e.set_defaults(func=cmd_export)
    i = sub.add_parser("import")
    i.add_argument("--out", required=True)
    i.add_argument("--answers", required=True)
    i.set_defaults(func=cmd_import)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
