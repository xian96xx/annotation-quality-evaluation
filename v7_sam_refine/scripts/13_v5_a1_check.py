"""Round 5: check that the v5 integration of rule A1 (--sam-keyframe-calib) reproduces this module's A1 boxes.

  --build   : runs/track_confirm_v5a1/input/<centre>/ = keyframe t-16 (aqe_skip) / centre t (defective box) /
              keyframe t+16 (aqe_skip), byte-identical image copies so the R1 answers can be reused via --warm-cache
  --compare : per-frame comparison of the v5 final boxes with apply_rule("A1") on results/sam_outputs_cpu_track_confirm.json
Then run (CPU, so the boxes are comparable with the CPU research outputs):
  python v5_prod_pipeline/aqe.py run --input v7_sam_refine/runs/track_confirm_v5a1/input --workdir v7_sam_refine/runs/track_confirm_v5a1/run
      --sequence --sam-env ..\\_envs\\sam2-cpu --sam-device cpu --sam-keyframe-calib --audit-rate 0
      --warm-cache v7_sam_refine/runs/track_confirm_r1/run.sqlite
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sqlite3
import sys
from pathlib import Path

V7 = Path(__file__).resolve().parent.parent
REPO = V7.parent
DATA = V7 / "data" / "track_confirm"
OUT = V7 / "runs" / "track_confirm_v5a1"


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sidecar(img: Path, box, skip: bool, size):
    x1, y1, x2, y2 = box
    shp = {"label": "drone", "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], "group_id": None, "description": "",
           "shape_type": "rectangle", "flags": {"aqe_skip": True} if skip else {}}
    doc = {"version": "2.4.4", "flags": {}, "shapes": [shp], "imagePath": img.name, "imageData": None,
           "imageHeight": size[1], "imageWidth": size[0]}
    img.with_suffix(".json").write_text(json.dumps(doc, indent=2), encoding="utf-8")


def build():
    kf = json.loads((DATA / "keyframes.json").read_text(encoding="utf-8"))
    from PIL import Image
    for name, k in kf.items():
        d = OUT / "input" / Path(name).stem
        d.mkdir(parents=True, exist_ok=True)
        src = DATA / "input" / "images" / name
        with Image.open(src) as im:
            size = im.size
        shutil.copyfile(src, d / "1_centre.jpg")
        doc = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
        sidecar(d / "1_centre.jpg", [doc["shapes"][0]["points"][0][0], doc["shapes"][0]["points"][0][1],
                                     doc["shapes"][0]["points"][2][0], doc["shapes"][0]["points"][2][1]], False, size)
        for tag, s in (("0_kf_before", "-16"), ("2_kf_after", "16")):
            shutil.copyfile(DATA / "context" / k[s]["file"], d / f"{tag}.jpg")
            sidecar(d / f"{tag}.jpg", k[s]["box"], True, size)
    print(f"built {len(kf)} three-frame sequences -> {OUT / 'input'}")


def compare():
    ev = load(V7 / "scripts" / "12_eval_track.py", "v7_eval_track")
    data = json.loads((V7 / "results" / "sam_outputs_cpu_track_confirm.json").read_text(encoding="utf-8"))
    ref = {Path(it["image"]).stem: ev.apply_rule("A1", it) for it in data["items"]}
    conn = sqlite3.connect(f"{(OUT / 'run' / 'run.sqlite').resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT b.*, i.rel_path FROM boxes b JOIN images i ON i.image_id = b.image_id"
                        " WHERE b.route = 'vlm'").fetchall()
    calls = conn.execute("SELECT COUNT(*) FROM boxes WHERE route = 'vlm'").fetchone()[0]
    conn.close()
    worst, n_cal = 0.0, 0
    for r in rows:
        stem = Path(r["rel_path"]).parent.name
        got = json.loads(r["final_bbox_json"])
        diff = max(abs(a - b) for a, b in zip(got, ref[stem]))
        worst = max(worst, diff)
        n_cal += int("keyframe_calib" in json.loads(r["sam_json"] or "{}"))
    print(f"v5 boxes compared: {len(rows)} (vlm route {calls}); keyframe-calibrated: {n_cal}; "
          f"max |v5 - research A1| = {worst:.3f} px")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", action="store_true")
    g.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    build() if a.build else compare()


if __name__ == "__main__":
    main()
