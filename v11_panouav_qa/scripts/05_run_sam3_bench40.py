"""Run v5 (--geometry sam3) on bench40 full-ERP frames and local clean crops."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

MODULE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODULE_ROOT.parent
V5_ROOT = REPO_ROOT / "v5_prod_pipeline"
if str(V5_ROOT) not in sys.path:
    sys.path.insert(0, str(V5_ROOT))

from aqe_pipeline.sam3_geometry import (
    DEFAULT_MODEL,
    Sam3Runner,
    decide_refine,
    decide_zero_box,
)


def _eval_mode(
    records: list[dict[str, Any]],
    runner: Sam3Runner,
    work_dir: Path,
    *,
    mode: str,
    label: str = "drone",
) -> dict[str, Any]:
    requests: list[dict[str, Any]] = []
    for rec in records:
        img_key = "image_path" if mode == "full_erp" else "local_clean_path"
        requests.append(
            {
                "id": rec["sample_id"],
                "image": rec[img_key],
                "label": label,
            }
        )

    responses = runner.run(requests, work_dir / mode)
    per_sample: dict[str, dict[str, Any]] = {}
    for rec in records:
        sid = rec["sample_id"]
        inst = responses.get(sid, {}).get("instances", [])
        box_key = "candidate_erp_box" if mode == "full_erp" else "candidate_crop_box_448"
        coarse = rec.get(box_key)
        if rec["is_empty"] or coarse is None:
            decision, out_box, info = decide_zero_box(inst)
            task_type = "zero_box"
        else:
            decision, out_box, info = decide_refine(inst, coarse)
            task_type = "refine"

        per_sample[sid] = {
            "sample_id": sid,
            "mode": mode,
            "task_type": task_type,
            "decision": decision,
            "out_box": out_box,
            "info": info,
            "instances_count": len(inst),
            "top_instances": inst[:5],
        }
    return {
        "meta": runner.meta,
        "samples": per_sample,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SAM 3 + v10 frozen triage rule on bench40.")
    parser.add_argument("--sam3-env", default=r"D:\GPU-Workspace\Tools\sam3_env")
    parser.add_argument("--hf-cache", default=r"D:\GPU-Workspace\Models\hf_cache")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--label", default="drone")
    parser.add_argument("--skip-local-crop", action="store_true")
    args = parser.parse_args()

    out_dir = MODULE_ROOT / "results" / "bench40"
    manifest_path = out_dir / "bench40_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}; run 04_build_v11_bench40.py first.")

    os.environ["HF_HUB_CACHE"] = str(args.hf_cache)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    records = json.loads(manifest_path.read_text(encoding="utf-8"))

    runner = Sam3Runner.from_env_dir(args.sam3_env, model=args.model, device=args.device)
    work_dir = out_dir / "sam3_work"

    try:
        full_res = _eval_mode(records, runner, work_dir, mode="full_erp", label=args.label)
        crop_res = None
        if not args.skip_local_crop:
            crop_res = _eval_mode(records, runner, work_dir, mode="local_crop", label=args.label)
    except RuntimeError as exc:
        msg = str(exc)
        if "401" in msg or "403" in msg or "gated" in msg.lower() or "token" in msg.lower():
            print(
                "\n[AUTH REQUIRED] Hugging Face authentication is required for gated model facebook/sam3.\n"
                "Please run:\n"
                f"  {args.sam3_env}\\Scripts\\hf.exe auth login\n"
                "Then re-run this script.\n",
                file=sys.stderr,
            )
            return 2
        raise

    payload = {
        "model": args.model,
        "label": args.label,
        "full_erp": full_res,
        "local_crop": crop_res,
    }
    res_path = out_dir / "sam3_results.json"
    res_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    for mode_name, block in (("full_erp", full_res), ("local_crop", crop_res)):
        if block is None:
            continue
        counts: dict[str, int] = {}
        for s in block["samples"].values():
            counts[s["decision"]] = counts.get(s["decision"], 0) + 1
        print(f"SAM 3 [{mode_name}] meta={block['meta']} decisions={counts}")
    print(f"Saved SAM 3 results -> {res_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
