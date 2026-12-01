"""Run the v5 production pipeline (rule E1: R1 -> guarded SAM, R2 skipped) on the v6/v7 eval sets.

    D:\\dev\\python\\python.exe v8_local_vlm/scripts/01_run_sets.py --answerer claude-cache --sam-env <dir>
    D:\\dev\\python\\python.exe v8_local_vlm/scripts/01_run_sets.py --answerer ollama --model gemma4:12b-it-q4_K_M \\
        --think off --ollama-host http://127.0.0.1:11435 --sam-env <dir>

claude-cache  provider local_client + --warm-cache <original Claude run.sqlite>. Claude's stored S1/R1 answers are
              reused only for byte-identical requests (same stage, prompt and rendered view), so no answer is
              written by hand; exit code 10 would mean a request missed the cache, i.e. the exam changed.
ollama        provider ollama (v5 OllamaProvider, the deployable path), one worker, OLLAMA_THINK as given.

Every set reuses the config stored in its original Claude run (inputs, tasks CSV, route, seed, tiny_px,
review_confidence, audit_rate). Workdir: v8_local_vlm/runs/<set>__<tag>, with v8_run.log and v8_receipt.json.
Re-running resumes: finished answers are cached in the workdir.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lvlm_common import REPO, SETS, V8, claude_run, run_config  # noqa: E402

AQE = REPO / "v5_prod_pipeline" / "aqe.py"


def tag_for(answerer: str, model: str | None, think: str) -> str:
    if answerer == "claude-cache":
        return "claude_e1"
    safe = model.replace(":", "-").replace("/", "-")
    return f"{safe}_think-{think}_e1"


def build_cmd(name: str, answerer: str, workdir: Path, sam_env: str, sam_device: str,
              model: str | None = None, timeout: float = 300.0, python: str = sys.executable) -> list[str]:
    src = claude_run(name)
    cfg = run_config(src / "run.sqlite")
    cmd = [python, str(AQE), "run", "--workdir", str(workdir)]
    for inp in cfg["inputs"]:
        cmd += ["--input", inp]
    if cfg.get("tasks_csv"):
        cmd += ["--tasks", cfg["tasks_csv"]]
    if cfg.get("zero_box_classes"):
        cmd += ["--zero-box-classes", ",".join(cfg["zero_box_classes"])]
    if cfg.get("sequence"):
        cmd.append("--sequence")
    cmd += ["--route", cfg["route"], "--seed", str(cfg["seed"]), "--tiny-px", str(cfg["tiny_px"]),
            "--review-confidence", cfg["review_confidence"], "--audit-rate", str(cfg["audit_rate"]),
            "--sam-env", sam_env, "--sam-device", sam_device]
    if answerer == "claude-cache":
        cmd += ["--provider", "local_client", "--warm-cache", str(src / "run.sqlite")]
    else:
        cmd += ["--provider", "ollama", "--model", model, "--workers", "1", "--timeout", str(timeout)]
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answerer", choices=["claude-cache", "ollama"], required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--think", choices=["on", "off", "default"], default="off")
    ap.add_argument("--ollama-host", default="http://127.0.0.1:11435")
    ap.add_argument("--sam-env", required=True, help="SAM env dir made by v7_sam_refine/env/setup_sam_env.py")
    ap.add_argument("--sam-device", default="cpu", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--sets", default=",".join(SETS))
    args = ap.parse_args()
    if args.answerer == "ollama" and not args.model:
        ap.error("--model is required with --answerer ollama")
    tag = tag_for(args.answerer, args.model, args.think)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")  # progress lines reach v8_run.log live
    if args.answerer == "ollama":
        env["OLLAMA_HOST"] = args.ollama_host
        if args.think == "default":
            env.pop("OLLAMA_THINK", None)
        else:
            env["OLLAMA_THINK"] = args.think
    failed = []
    for name in args.sets.split(","):
        if name not in SETS:
            ap.error(f"unknown set {name}")
        workdir = V8 / "runs" / f"{name}__{tag}"
        workdir.mkdir(parents=True, exist_ok=True)
        cmd = build_cmd(name, args.answerer, workdir, args.sam_env, args.sam_device, args.model, args.timeout)
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        t0 = time.time()
        with (workdir / "v8_run.log").open("a", encoding="utf-8") as log:
            log.write(f"\n=== {started} {subprocess.list2cmdline(cmd)}\n")
            log.flush()
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(REPO))
            rc = proc.wait()
        wall = round(time.time() - t0, 1)
        rec_path = workdir / "v8_receipt.json"
        receipts = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.is_file() else []
        receipts.append({"set": name, "tag": tag, "answerer": args.answerer, "model": args.model,
                         "think": args.think if args.answerer == "ollama" else None,
                         "ollama_host": args.ollama_host if args.answerer == "ollama" else None,
                         "cmd": cmd, "exit_code": rc, "started_utc": started, "wall_s": wall})
        rec_path.write_text(json.dumps(receipts, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{name}: exit {rc} in {wall:.0f}s -> {workdir}", flush=True)
        if rc != 0:
            failed.append((name, rc))
    if failed:
        print("not finished:", failed, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
