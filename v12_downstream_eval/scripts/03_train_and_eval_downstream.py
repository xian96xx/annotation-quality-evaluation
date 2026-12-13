"""Track A step 3: train YOLO11s on dirty / qwen4_cleaned / clean_oracle train labels and score all three on the
untouched 400-image test split.

Arms differ only in the train labels (val and test use the human boxes everywhere). Each arm gets its own
arms/<arm>/{images,labels}/{train,val,test}: images are hard links to the shared images/ (no extra space), labels are
per-arm copies. Hard links, not NTFS junctions: Ultralytics resolves dataset paths (Path.resolve follows junctions on
Windows), which would send all arms back to one shared labels/ folder. Before training, every arm is checked with
Ultralytics' own img2label_paths: each image must map to that arm's label file with the intended content.

Same hyper-parameters for all arms: yolo11s.pt, imgsz 640, epochs 50, batch 32, seed 42, deterministic, patience 50,
device 0. On CUDA OOM the run stops and asks to rerun every arm with --batch 16, so the arms stay comparable.

Scoring on test for best.pt and last.pt: Ultralytics mAP50 / mAP50-95 / mAP75 / precision / recall, the gap recovery
of the cleaned arm, and paired bootstrap 95 % CIs (test images resampled) on AP computed from per-image predictions.

Run with the YOLO env, after stopping Basalt (GPU memory is exclusive):
    <yolo-env>\\Scripts\\python.exe v12_downstream_eval/scripts/03_train_and_eval_downstream.py
Outputs: results/track_a_metrics.{csv,json} and REPORT.md (generated) in v12_downstream_eval/.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track_a_common as ta  # noqa: E402

HP = {"imgsz": 640, "epochs": 50, "batch": 32, "seed": 42, "deterministic": True, "patience": 50, "device": 0}


# ---------------------------------------------------------------- arm folders
def build_arm(base: Path, arm: str, items: list[dict]) -> Path:
    root = base / "arms" / arm
    kinds = {"link": 0, "copy": 0, "exists": 0}
    for it in items:
        split, iid = it["split"], it["image_id"]
        kinds[ta.link_or_copy(base / "images" / split / f"{iid}.jpg", root / "images" / split / f"{iid}.jpg")] += 1
        src = base / ta.arm_label_source(arm, split) / split / f"{iid}.txt"
        dst = root / "labels" / split / f"{iid}.txt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    for c in root.rglob("*.cache"):
        c.unlink()
    (root / "data.yaml").write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: {ta.LABEL}\n",
        encoding="utf-8")
    print(f"[arm {arm}] images {kinds} -> {root}", flush=True)
    return root


def verify_arm(base: Path, arm: str, root: Path, items: list[dict]) -> None:
    """Map every image the way Ultralytics will (resolved dataset dir + img2label_paths) and compare label text."""
    try:
        from ultralytics.data.utils import img2label_paths
    except ImportError:  # unit tests without ultralytics
        def img2label_paths(paths):
            return [ta.img2label_path(p) for p in paths]
    for it in items:
        split, iid = it["split"], it["image_id"]
        img = str((root / "images" / split).resolve() / f"{iid}.jpg")
        lab = Path(img2label_paths([img])[0])
        want_dir = (root / "labels" / split).resolve()
        if lab.parent != want_dir:
            raise AssertionError(f"{arm}: {img} maps to {lab}, not into {want_dir} (labels would be shared)")
        want = (base / ta.arm_label_source(arm, split) / split / f"{iid}.txt").read_text(encoding="utf-8")
        if lab.read_text(encoding="utf-8") != want:
            raise AssertionError(f"{arm}: {lab} does not hold the {ta.arm_label_source(arm, split)} label")


# ---------------------------------------------------------------- training / scoring (needs torch + ultralytics)
def finished_epochs(run_dir: Path) -> int:
    """Rows in Ultralytics' results.csv (one per finished epoch); 0 when absent."""
    p = run_dir / "results.csv"
    if not (p.is_file() and (run_dir / "weights" / "last.pt").is_file()):
        return 0
    with p.open(encoding="utf-8") as f:
        return max(0, sum(1 for line in f if line.strip()) - 1)


def train_arm(base: Path, arm: str, root: Path, hp: dict, workers: int) -> dict:
    import torch
    from ultralytics import YOLO

    out = base / "runs" / arm
    if finished_epochs(out) >= hp["epochs"]:
        print(f"[train {arm}] already trained ({hp['epochs']} epochs) -> {out}", flush=True)
        return {"run_dir": str(out), "reused": True}
    if out.exists():
        shutil.rmtree(out)  # an interrupted run would resume with a different schedule: start the arm again
    weights = base / "yolo11s.pt"
    if not weights.is_file():
        raise SystemExit(f"put the pretrained yolo11s.pt at {weights} (kept on D:, not in Git)")
    t0 = time.time()
    try:
        YOLO(str(weights)).train(
            data=str(root / "data.yaml"), project=str(base / "runs"), name=arm, exist_ok=True, workers=workers,
            plots=False, verbose=False, **hp)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise SystemExit(f"CUDA OOM at batch {hp['batch']} on arm {arm}: delete {base / 'runs'} and rerun ALL arms "
                         "with --batch 16 so the arms keep identical hyper-parameters") from None
    return {"run_dir": str(out), "reused": False, "train_minutes": round((time.time() - t0) / 60.0, 1)}


def ultra_metrics(weights: Path, root: Path, hp: dict) -> dict:
    from ultralytics import YOLO

    m = YOLO(str(weights)).val(data=str(root / "data.yaml"), split="test", imgsz=hp["imgsz"], batch=hp["batch"],
                               device=hp["device"], plots=False, verbose=False)
    b = m.box
    return {"map50": float(b.map50), "map50_95": float(b.map), "map75": float(b.map75), "precision": float(b.mp),
            "recall": float(b.mr)}


def test_predictions(weights: Path, items: list[dict], base: Path, hp: dict) -> dict[str, list[dict]]:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    out = {}
    for it in items:
        r = model.predict(source=str(base / "images" / "test" / f"{it['image_id']}.jpg"), imgsz=hp["imgsz"],
                          conf=0.001, iou=0.7, max_det=10, device=hp["device"], verbose=False)[0]
        preds = []
        if r.boxes is not None and len(r.boxes):
            preds = [{"box": [float(v) for v in b], "conf": float(c)}
                     for b, c in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist())]
        out[it["image_id"]] = preds
    return out


# ---------------------------------------------------------------- report
def build_rows(ultra: dict, own: dict) -> list[dict]:
    rows = []
    for arm in ta.ARMS:
        for w in ("best", "last"):
            u, o = ultra[arm][w], own[arm][w]
            rows.append({"arm": arm, "weights": w, **{k: round(v, 4) for k, v in u.items()},
                         **{f"own_{k}": round(v, 4) for k, v in o.items()}})
    for w in ("best", "last"):
        get = {r["arm"]: r for r in rows if r["weights"] == w}
        for k in ("map50", "map50_95", "map75"):
            g = ta.gap_recovery(get["dirty"][k], get["qwen4_cleaned"][k], get["clean_oracle"][k])
            get["qwen4_cleaned"][f"gap_recovery_{k}"] = None if g is None else round(g, 1)
    return rows


def write_report(rows: list[dict], cis: dict, meta: dict, path: Path) -> str:
    def f(v):
        return "—" if v is None else f"{v:.4f}"

    L = ["# v12 报告：下游 YOLO11s 端到端收益（DUT Anti-UAV，Track A）", "",
         "> 本文件由 `scripts/03_train_and_eval_downstream.py` 生成；预注册见 [PREREG.md](PREREG.md)。", "",
         "- 训练集 1000 张（70% 合成缺陷），验证 200 张、测试 400 张均为人工真值，三组只差训练标签。",
         f"- 超参（三组相同）：`{json.dumps(meta['hp'])}`；Ultralytics {meta.get('ultralytics', '?')}，"
         f"torch {meta.get('torch', '?')}，GPU {meta.get('gpu', '?')}。",
         f"- 清洗：v5 `qwen_native`（T = {meta['cleaning'].get('keep_guardrail_iou')}），训练标签均值 IoU "
         f"{meta['cleaning'].get('mean_iou_dirty')} → {meta['cleaning'].get('mean_iou_cleaned')}；"
         f"保好框 {meta['cleaning'].get('clean_gt_kept_ge_090')}，缺陷修到 ≥0.75 {meta['cleaning'].get('defects_fixed_ge_075')}。",
         "", "## 1. 测试集指标（Ultralytics val，split=test）", "",
         "| 组 | 权重 | mAP50 | mAP50-95 | mAP75 | Precision | Recall | Gap Recovery（mAP50-95） |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        g = r.get("gap_recovery_map50_95")
        L.append(f"| {r['arm']} | {r['weights']} | {r['map50']:.4f} | {r['map50_95']:.4f} | {r['map75']:.4f} | "
                 f"{r['precision']:.4f} | {r['recall']:.4f} | {'—' if g is None else f'{g:.1f}%'} |")
    L += ["", "Gap Recovery = (cleaned − dirty) / (oracle − dirty)。", "",
          "## 2. 配对 bootstrap（按测试图重采样，自算 AP；不含训练随机性）", "",
          "| 权重 | 对比 | 指标 | 差值 | 95% CI |", "|---|---|---|---:|---|"]
    for w, comps in cis.items():
        for comp, ms in comps.items():
            for k, v in ms.items():
                L.append(f"| {w} | {comp} | {k} | {v['diff']:+.4f} | [{v['lo']:+.4f}, {v['hi']:+.4f}] |")
    best = {r["arm"]: r for r in rows if r["weights"] == "best"}
    ci = cis["best"]["qwen4_cleaned − dirty"]["ap50_95"]
    g = best["qwen4_cleaned"].get("gap_recovery_map50_95")
    h1 = ci["lo"] > 0
    h2 = g is not None and g >= 50.0
    L += ["", "## 3. 预注册判定（best.pt）", "",
          f"- H1 清洗有下游收益（cleaned − dirty 的 AP50-95 配对 CI 下界 > 0）：[{ci['lo']:+.4f}, {ci['hi']:+.4f}] → "
          f"**{'PASS' if h1 else 'FAIL'}**",
          f"- H2 Gap Recovery（Ultralytics mAP50-95）≥ 50%：{f(g) if g is None else f'{g:.1f}%'} → **{'PASS' if h2 else 'FAIL'}**",
          "", "## 4. 局限", "",
          "- 每组只训一次（seed 42）；bootstrap 只反映测试集抽样，不反映训练随机性。",
          "- 缺陷是合成的（v4 `inject_defect`），真实标注错误的分布可能不同；只有单类、单目标的 DUT 图像。",
          "- 自算 AP（单目标、全点插值）与 Ultralytics 的 mAP 定义不完全相同，只用于配对区间。", ""]
    md = "\n".join(L)
    path.write_text(md, encoding="utf-8")
    return md


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-dir", type=Path, default=ta.DEFAULT_BASE)
    ap.add_argument("--batch", type=int, default=HP["batch"])
    ap.add_argument("--epochs", type=int, default=HP["epochs"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--prepare-only", action="store_true", help="build and verify the arm folders, train nothing")
    a = ap.parse_args(argv)
    base = a.base_dir
    hp = {**HP, "batch": a.batch, "epochs": a.epochs}
    items = ta.load_manifest(base)["items"]
    if not (base / "labels_cleaned" / "train").is_dir():
        raise SystemExit("labels_cleaned/train is missing: run 02_clean_with_qwen4.py first")
    roots = {}
    for arm in ta.ARMS:
        roots[arm] = build_arm(base, arm, items)
        verify_arm(base, arm, roots[arm], items)
    print("[verify] every arm maps each image to its own labels", flush=True)
    if a.prepare_only:
        return 0

    import torch
    import ultralytics

    meta = {"hp": hp, "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cleaning": json.loads((base / "cleaning_summary.json").read_text(encoding="utf-8"))}
    test = sorted((i for i in items if i["split"] == "test"), key=lambda i: i["image_id"])
    ultra, own, recs = {}, {}, {}
    for arm in ta.ARMS:
        meta[f"train_{arm}"] = train_arm(base, arm, roots[arm], hp, a.workers)
        ultra[arm], own[arm], recs[arm] = {}, {}, {}
        for w in ("best", "last"):
            wp = base / "runs" / arm / "weights" / f"{w}.pt"
            ultra[arm][w] = ultra_metrics(wp, roots[arm], hp)
            preds = test_predictions(wp, test, base, hp)
            recs[arm][w] = [ta.image_records(preds[i["image_id"]], i["gt_bbox"]) for i in test]
            own[arm][w] = ta.summary_metrics(recs[arm][w])
            print(f"[{arm}/{w}] {ultra[arm][w]}", flush=True)
    cis = {w: {"qwen4_cleaned − dirty": ta.paired_bootstrap(recs["dirty"][w], recs["qwen4_cleaned"][w], a.bootstrap),
               "clean_oracle − dirty": ta.paired_bootstrap(recs["dirty"][w], recs["clean_oracle"][w], a.bootstrap),
               "clean_oracle − qwen4_cleaned": ta.paired_bootstrap(recs["qwen4_cleaned"][w], recs["clean_oracle"][w], a.bootstrap)}
           for w in ("best", "last")}
    rows = build_rows(ultra, own)
    res = ta.V12 / "results"
    res.mkdir(exist_ok=True)
    with (res / "track_a_metrics.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("arm", "weights"), k))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    meta_public = {k: v for k, v in meta.items() if not k.startswith("train_")}
    meta_public["train"] = {arm: {k: v for k, v in meta[f"train_{arm}"].items() if k != "run_dir"} for arm in ta.ARMS}
    (res / "track_a_metrics.json").write_text(json.dumps({"meta": meta_public, "rows": rows, "bootstrap": cis},
                                                         indent=2, ensure_ascii=False), encoding="utf-8")
    print(write_report(rows, cis, meta, ta.V12 / "REPORT.md"))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
