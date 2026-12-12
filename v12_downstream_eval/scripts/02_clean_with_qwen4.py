"""Track A step 2: clean the 1000 dirty train labels with the v5 production pipeline (Qwen-native protocol).

Runs `v5_prod_pipeline` itself (Pipeline + RunConfig, protocol qwen_native, D1 keep-good-box guardrail T = 0.80,
OpenAI-compatible provider with reasoning_effort "none", loopback without proxy) on the train images with the dirty
boxes as a tasks CSV, then writes the final boxes as YOLO labels. The run directory (SQLite answer cache, views,
review images) is resumable: rerun the same command after an interruption.

Needs Basalt (Qwen4-35B-A3B) on --base-url and the output of 01_prepare_dut_track_a.py. Writes under --base-dir:
  v5_clean_run/   labels_cleaned/train/<id>.txt   cleaning_summary.json
Only the summary numbers are meant for the repository (03 copies them into the report).

    python -I v12_downstream_eval/scripts/02_clean_with_qwen4.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track_a_common as ta  # noqa: E402

sys.path.insert(0, str(ta.REPO / "v5_prod_pipeline"))
from aqe_pipeline import native  # noqa: E402
from aqe_pipeline import providers as pv  # noqa: E402
from aqe_pipeline.engine import Pipeline, RunConfig  # noqa: E402
from aqe_pipeline.triage import TriageConfig  # noqa: E402


def write_tasks(items: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "label", "x1", "y1", "x2", "y2"])
        for it in items:
            w.writerow([f"{it['image_id']}.jpg", ta.LABEL, *it["dirty_bbox"]])


def final_boxes(conn) -> dict[str, dict]:
    """{image_id: row} from the finished v5 run (one refine box per image)."""
    out = {}
    for r in conn.execute("SELECT b.*, i.rel_path FROM boxes b JOIN images i ON i.image_id = b.image_id"):
        out[Path(r["rel_path"]).stem] = dict(r)
    return out


def summarize(items: list[dict], rows: dict[str, dict], latencies: list[float], guardrail: float) -> dict:
    per = []
    for it in items:
        r = rows[it["image_id"]]
        final = json.loads(r["final_bbox_json"])
        note = r["guardrail_note"] or ""
        per.append({"image_id": it["image_id"], "defect": it["defect"], "iou_dirty": ta.iou(it["dirty_bbox"], it["gt_bbox"]),
                    "iou_cleaned": ta.iou(final, it["gt_bbox"]), "action": r["r1_action"],
                    "guardrail_keep": "guardrail_keep" in note, "fallback": "guardrail_fallback" in note or "parse_error" in note,
                    "needs_review": bool(r["needs_review"])})
    by = {}
    for d in ta.DEFECT_SCHEDULE:
        g = [p for p in per if p["defect"] == d]
        by[d] = {"n": len(g), "iou_dirty": round(ta.mean(p["iou_dirty"] for p in g), 4) if g else None,
                 "iou_cleaned": round(ta.mean(p["iou_cleaned"] for p in g), 4) if g else None,
                 "refined": sum(p["action"] == "refine" for p in g), "guardrail_keep": sum(p["guardrail_keep"] for p in g)}
    clean = [p for p in per if p["defect"] == "clean_gt"]
    bad = [p for p in per if p["defect"] != "clean_gt"]
    return {
        "n": len(per), "keep_guardrail_iou": guardrail,
        "mean_iou_dirty": round(ta.mean(p["iou_dirty"] for p in per), 4),
        "mean_iou_cleaned": round(ta.mean(p["iou_cleaned"] for p in per), 4),
        "share_iou_ge_075": {"dirty": round(ta.mean(p["iou_dirty"] >= 0.75 for p in per), 4),
                             "cleaned": round(ta.mean(p["iou_cleaned"] >= 0.75 for p in per), 4)},
        "clean_gt_kept_ge_090": f"{sum(p['iou_cleaned'] >= 0.90 for p in clean)}/{len(clean)}",
        "defects_fixed_ge_075": f"{sum(p['iou_cleaned'] >= 0.75 for p in bad)}/{len(bad)}",
        "actions": dict(Counter(p["action"] for p in per)),
        "guardrail_keeps": sum(p["guardrail_keep"] for p in per),
        "fallbacks_or_parse_errors": sum(p["fallback"] for p in per),
        "triage_needs_review": sum(p["needs_review"] for p in per),
        "by_defect": by,
        "latency_s": {"mean": round(ta.mean(latencies), 3) if latencies else None, "n_calls": len(latencies)},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-dir", type=Path, default=ta.DEFAULT_BASE)
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--reasoning-effort", default=native.DEFAULT_REASONING_EFFORT)
    ap.add_argument("--keep-guardrail-iou", type=float, default=native.DEFAULT_KEEP_GUARDRAIL_IOU)
    ap.add_argument("--workers", type=int, default=1, help="concurrent calls (1 = what Track D measured)")
    ap.add_argument("--timeout", type=float, default=180.0)
    a = ap.parse_args(argv)
    base = a.base_dir
    items = [i for i in ta.load_manifest(base)["items"] if i["split"] == "train"]
    run_dir = base / "v5_clean_run"
    tasks = run_dir / "tasks.csv"
    write_tasks(items, tasks)

    provider = pv.OpenAICompatProvider(a.model, os.environ.get("OPENAI_API_KEY", "not-needed"), a.base_url, a.timeout,
                                       json_mode=False, reasoning_effort=a.reasoning_effort,
                                       max_tokens=native.DEFAULT_MAX_TOKENS)
    cfg = RunConfig(workdir=run_dir, inputs=[str(base / "images" / "train")], tasks_csv=str(tasks),
                    workers=a.workers, protocol="qwen_native", keep_guardrail_iou=a.keep_guardrail_iou,
                    triage=TriageConfig(audit_rate=0.0))
    t0 = time.time()
    with Pipeline(cfg, provider) as pipe:
        pipe.ingest()
        out = pipe.advance()
        if out["errors"]:
            print(f"[clean] {len(out['errors'])} call(s) failed; rerun to resume. First: {out['errors'][0][1]}")
            return 1
        pipe.finalize()
        rows = final_boxes(pipe.conn)
        lat = [r["latency_ms"] / 1000.0 for r in pipe.conn.execute(
            "SELECT latency_ms FROM vlm_calls WHERE status = 'done' AND latency_ms IS NOT NULL")]
    missing = [i["image_id"] for i in items if i["image_id"] not in rows or not rows[i["image_id"]]["final_bbox_json"]]
    if missing:
        raise SystemExit(f"{len(missing)} train images have no final box, e.g. {missing[:3]}")
    for it in items:
        ta.write_label(base / "labels_cleaned" / "train" / f"{it['image_id']}.txt",
                       json.loads(rows[it["image_id"]]["final_bbox_json"]), it["w"], it["h"])
    summ = summarize(items, rows, lat, a.keep_guardrail_iou)
    summ.update(model=a.model, reasoning_effort=a.reasoning_effort, provider=provider.cache_id,
                wall_minutes_this_run=round((time.time() - t0) / 60.0, 1))
    (base / "cleaning_summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summ, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
