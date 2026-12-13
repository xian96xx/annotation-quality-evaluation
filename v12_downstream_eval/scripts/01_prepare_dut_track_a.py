"""Track A step 1: zero-leakage DUT Anti-UAV split (train 1000 / val 200 / test 400) with 70 % synthetic train defects.

Downloads the Hugging Face parquet files of `aegean-ai/dut-anti-uav` (config `detection`) through the desktop proxy
(default http://127.0.0.1:7890; needs `pyarrow` in the YOLO env), filters single-target images (short side >= 25 px,
long side <= 0.85 x min(w, h), >= 3 px from the borders), samples with seed 20261212, asserts that the three splits
share no image_id, and injects train defects with the v4 `inject_defect` (read-only import): 250 loose_box /
250 clipped_edge / 200 offset_drift / 300 clean_gt. val and test keep the human boxes.

Writes under --base-dir (default D:\\GPU-Workspace\\Models\\track_a_dut_downstream, never inside Git):
  raw_parquet/<split>/*.parquet   images/{train,val,test}/<id>.jpg
  labels_oracle/{train,val,test}/<id>.txt   labels_dirty/train/<id>.txt   manifest.json

    <yolo-env>\\Scripts\\python.exe v12_downstream_eval/scripts/01_prepare_dut_track_a.py
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import random
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track_a_common as ta  # noqa: E402

PARQUET_API = "https://huggingface.co/api/datasets/aegean-ai/dut-anti-uav/parquet"
V4_PREPARE = ta.REPO / "v4_multi_dataset_bench" / "scripts" / "01_prepare_multidataset.py"


def load_v4():
    spec = importlib.util.spec_from_file_location("v4_prepare_readonly", V4_PREPARE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def opener(proxy: str):
    if not proxy:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))


def parquet_urls(op, config: str) -> dict[str, list[str]]:
    """{hf_split: [url, ...]} from the parquet listing API (either {config: {split: [...]}} or a flat list)."""
    with op.open(PARQUET_API, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    if isinstance(data, dict):
        node = data.get(config, data)
        return {s: sorted(u) for s, u in node.items() if isinstance(u, list)}
    out: dict[str, list[str]] = {}
    for item in data:  # older API: [{"config": .., "split": .., "url": ..}]
        if item.get("config") == config:
            out.setdefault(item["split"], []).append(item["url"])
    return {s: sorted(u) for s, u in out.items()}


def download(op, url: str, dst: Path) -> Path:
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    with op.open(url, timeout=600) as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dst)
    return dst


def scan(files: list[Path], bbox_format: str, split: str) -> list[dict]:
    """Candidates passing the filter, without loading image bytes: {image_id, raw_image_id, file, row, w, h, box}."""
    import pyarrow.parquet as pq

    out = []
    for f in files:
        pf = pq.ParquetFile(f)
        row = 0
        for batch in pf.iter_batches(columns=["image_id", "width", "height", "objects"], batch_size=2048):
            for rec in batch.to_pylist():
                w, h = int(rec["width"]), int(rec["height"])
                boxes = (rec.get("objects") or {}).get("bbox") or []
                if bbox_format == "xywh":
                    boxes = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in boxes]
                box = ta.keep_candidate(boxes, w, h)
                if box is not None:
                    raw_id = str(rec["image_id"])
                    out.append({"image_id": f"{split}_{raw_id}", "raw_image_id": raw_id,
                                "file": f, "row": row, "w": w, "h": h, "box": box})
                row += 1
    return out


def check_bbox_format(files: list[Path]) -> None:
    """xyxy boxes must have x2 > x1 and y2 > y1; xywh boxes often do not. Stop instead of guessing."""
    import pyarrow.parquet as pq

    bad = total = 0
    for batch in pq.ParquetFile(files[0]).iter_batches(columns=["objects"], batch_size=512):
        for rec in batch.to_pylist():
            for b in (rec.get("objects") or {}).get("bbox") or []:
                total += 1
                bad += not (b[2] > b[0] and b[3] > b[1])
        break
    if total and bad / total > 0.05:
        raise SystemExit(f"{bad}/{total} boxes are not xyxy in {files[0].name}; rerun with --bbox-format xywh")


def write_images(chosen: list[dict], split: str, base: Path) -> None:
    import pyarrow.parquet as pq
    from PIL import Image

    by_file: dict[Path, dict[int, dict]] = {}
    for c in chosen:
        by_file.setdefault(c["file"], {})[c["row"]] = c
    for f, rows in by_file.items():
        row = 0
        for batch in pq.ParquetFile(f).iter_batches(columns=["image"], batch_size=256):
            for rec in batch.to_pylist():
                c = rows.get(row)
                if c is not None:
                    dst = base / "images" / split / f"{c['image_id']}.jpg"
                    if not dst.is_file():
                        raw = rec["image"]["bytes"] if isinstance(rec["image"], dict) else rec["image"]
                        with Image.open(io.BytesIO(raw)) as im:
                            if im.size != (c["w"], c["h"]):
                                raise AssertionError(f"{c['image_id']}: image {im.size} != table {(c['w'], c['h'])}")
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            if im.format == "JPEG":
                                dst.write_bytes(raw)
                            else:
                                im.convert("RGB").save(dst, quality=95)
                    c["sha256"] = ta.sha256_file(dst)
                row += 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-dir", type=Path, default=ta.DEFAULT_BASE)
    ap.add_argument("--proxy", default=os.environ.get("TRACK_A_PROXY", "http://127.0.0.1:7890"),
                    help="proxy for huggingface.co ('' = direct)")
    ap.add_argument("--config", default="detection")
    ap.add_argument("--bbox-format", choices=["xyxy", "xywh"], default="xyxy")
    ap.add_argument("--seed", type=int, default=ta.SEED)
    a = ap.parse_args(argv)
    base = a.base_dir
    if (base / "manifest.json").is_file():
        print(f"[skip] {base / 'manifest.json'} exists; delete it to rebuild")
        return 0
    op = opener(a.proxy)
    urls = parquet_urls(op, a.config)
    print(f"[parquet] splits: { {s: len(u) for s, u in urls.items()} }", flush=True)

    files: dict[str, list[Path]] = {}
    for split, hf in ta.HF_SPLIT.items():
        if hf not in urls:
            raise SystemExit(f"split {hf!r} missing from the parquet listing: {sorted(urls)}")
        files[split] = [download(op, u, base / "raw_parquet" / hf / f"{k:04d}_{Path(u).name}") for k, u in enumerate(urls[hf])]
    check_bbox_format(files["train"])

    chosen: dict[str, list[dict]] = {}
    for split, n in ta.SPLIT_SIZES.items():
        cands = scan(files[split], a.bbox_format, split)
        chosen[split] = ta.sample_split(cands, n, a.seed, split)
        print(f"[{split}] {len(cands)} images pass the filter -> {n} sampled", flush=True)
    ta.assert_disjoint({s: [c["image_id"] for c in cs] for s, cs in chosen.items()})
    for split, cs in chosen.items():
        write_images(cs, split, base)
    seen_sha: dict[str, str] = {}
    for s, cs in chosen.items():
        for h in {c["sha256"] for c in cs}:
            if h in seen_sha:
                raise AssertionError(f"image sha256 {h} is in both {seen_sha[h]} and {s}")
            seen_sha[h] = s

    v4 = load_v4()
    rng = random.Random(a.seed)
    defects = ta.defect_list(a.seed)
    items = []
    for split, cs in chosen.items():
        for k, c in enumerate(sorted(cs, key=lambda c: c["image_id"])):
            gt = v4.clamp_xyxy(c["box"], c["w"], c["h"])
            ta.write_label(base / "labels_oracle" / split / f"{c['image_id']}.txt", gt, c["w"], c["h"])
            item = {"image_id": c["image_id"], "raw_image_id": c["raw_image_id"], "split": split, "w": c["w"], "h": c["h"], "gt_bbox": gt,
                    "sha256": c["sha256"], "source": f"{Path(c['file']).parent.name}/{Path(c['file']).name}#{c['row']}"}
            if split == "train":
                d = defects[k]
                dirty = v4.inject_defect(gt, d, c["w"], c["h"], rng)
                ta.write_label(base / "labels_dirty" / "train" / f"{c['image_id']}.txt", dirty, c["w"], c["h"])
                item.update(defect=d, dirty_bbox=dirty, iou_dirty=round(ta.iou(dirty, gt), 4))
            items.append(item)
    manifest = {"dataset": "aegean-ai/dut-anti-uav", "config": a.config, "seed": a.seed, "bbox_format": a.bbox_format,
                "filter": "single target; short>=25px; long<=0.85*min(w,h); >=3px from borders",
                "defect_schedule": ta.DEFECT_SCHEDULE, "label": ta.LABEL, "items": items}
    (base / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    tr = [i for i in items if i["split"] == "train"]
    print(f"[done] {len(items)} images; train dirty mean IoU {ta.mean(i['iou_dirty'] for i in tr):.4f} -> {base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
