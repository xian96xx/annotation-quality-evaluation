"""v5 end-to-end annotation pipeline CLI.

    python v5_prod_pipeline/aqe.py run    --input <img dir | video | ...> --workdir <run dir> --provider gemini|openai|ollama|local_client|mock
    python v5_prod_pipeline/aqe.py run    --input <img dir> --workdir <run dir> --provider openai --protocol qwen_native   (Basalt / Qwen4, 0..1000)
    python v5_prod_pipeline/aqe.py run    --input <img dir> --workdir <run dir> --geometry sam3 --sam3-env <SAM 3 venv>   (no LLM)
    python v5_prod_pipeline/aqe.py run    --input <img dir> --workdir <run dir> --geometry yolo --yolo-env <venv> --yolo-weights <best.pt>   (no LLM)
    python v5_prod_pipeline/aqe.py import --workdir <run dir> --answers <queue/round_xxx/answers.json>
    python v5_prod_pipeline/aqe.py status --workdir <run dir>
    python v5_prod_pipeline/aqe.py review --workdir <run dir> [--port 8768]
    python v5_prod_pipeline/aqe.py export --workdir <run dir> [--export-dir <dir>]

Exit codes of ``run``: 0 finished, 10 waiting for local-client answers, 1 some calls failed (rerun to
resume), 2 usage / input error.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aqe_pipeline import store  # noqa: E402
from aqe_pipeline.engine import Pipeline, RunConfig  # noqa: E402
from aqe_pipeline.exporter import export_run  # noqa: E402
from aqe_pipeline import native  # noqa: E402
from aqe_pipeline.providers import OpenAICompatProvider, ProviderError, env_flag, load_env_file, make_provider  # noqa: E402
from aqe_pipeline.report import compute_stats, write_report  # noqa: E402
from aqe_pipeline.triage import TriageConfig  # noqa: E402

EXIT_DONE, EXIT_ERRORS, EXIT_USAGE, EXIT_WAITING = 0, 1, 2, 10


def _stdout_utf8():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _split(v: str | None) -> list[str]:
    return [x.strip() for x in (v or "").split(",") if x.strip()]


def build_config(args, stored: dict | None) -> RunConfig:
    s = stored or {}
    tri = TriageConfig(
        tiny_px=args.tiny_px if args.tiny_px is not None else s.get("tiny_px", 35.0),
        review_confidence=args.review_confidence or s.get("review_confidence", "low"),
        audit_rate=args.audit_rate if args.audit_rate is not None else s.get("audit_rate", 0.15),
        seed=args.seed if args.seed is not None else s.get("seed", 20261130),
    )
    return RunConfig(
        workdir=Path(args.workdir).resolve(),
        inputs=[str(Path(p).resolve()) for p in args.input] if args.input else s.get("inputs", []),
        tasks_csv=str(Path(args.tasks).resolve()) if args.tasks else s.get("tasks_csv"),
        zero_box_classes=_split(args.zero_box_classes) if args.zero_box_classes else s.get("zero_box_classes", []),
        video_every=args.video_every if args.video_every is not None else s.get("video_every"),
        video_fps=args.video_fps if args.video_fps is not None else s.get("video_fps"),
        video_max_frames=args.video_max_frames if args.video_max_frames is not None else s.get("video_max_frames"),
        route=args.route or s.get("route", "all"),
        sequence=bool(args.sequence or s.get("sequence", False)),
        sam_env=str(Path(args.sam_env).resolve()) if args.sam_env else s.get("sam_env"),
        sam_device=args.sam_device or s.get("sam_device", "auto"),
        sam_keyframe_calib=bool(args.sam_keyframe_calib or s.get("sam_keyframe_calib", False)),
        keyframe_max_gap=args.keyframe_max_gap if args.keyframe_max_gap is not None else s.get("keyframe_max_gap", 16),
        geometry=args.geometry or s.get("geometry", "vlm"),
        sam3_env=str(Path(args.sam3_env).resolve()) if args.sam3_env else s.get("sam3_env"),
        sam3_model=args.sam3_model or s.get("sam3_model", "facebook/sam3"),
        yolo_env=str(Path(args.yolo_env).resolve()) if args.yolo_env else s.get("yolo_env"),
        yolo_weights=str(Path(args.yolo_weights).resolve()) if args.yolo_weights else s.get("yolo_weights"),
        yolo_conf=args.yolo_conf if args.yolo_conf is not None else s.get("yolo_conf", 0.25),
        yolo_imgsz=args.yolo_imgsz if args.yolo_imgsz is not None else s.get("yolo_imgsz", 448),
        yolo_crop_mode=args.yolo_crop_mode or s.get("yolo_crop_mode", "local_crop"),
        protocol=args.protocol or s.get("protocol", "ruler"),
        keep_guardrail_iou=(args.keep_guardrail_iou if args.keep_guardrail_iou is not None
                            else s.get("keep_guardrail_iou")),
        workers=args.workers,
        rpm=args.rpm,
        max_attempts=args.max_attempts,
        seed=tri.seed,
        triage=tri,
    )


def cmd_run(args) -> int:
    if args.env_file:
        keys = load_env_file(args.env_file)
        if keys:
            print(f"[env] loaded {len(keys)} variable(s) from env file (values not shown)")
    workdir = Path(args.workdir).resolve()
    conn = store.connect(workdir / "run.sqlite")
    stored = store.get_meta(conn, "config")
    conn.close()
    cfg = build_config(args, stored)
    if not cfg.inputs:
        print("error: --input is required on the first run of a workdir", file=sys.stderr)
        return EXIT_USAGE
    if cfg.sam_keyframe_calib and not cfg.sam_env:
        print("error: --sam-keyframe-calib needs --sam-env (it calibrates SAM boxes)", file=sys.stderr)
        return EXIT_USAGE
    if cfg.geometry == "sam3" and not cfg.sam3_env:
        print("error: --geometry sam3 needs --sam3-env (the SAM 3 venv directory or its python)", file=sys.stderr)
        return EXIT_USAGE
    if cfg.geometry in ("sam3", "yolo") and (cfg.sam_env or cfg.sam_keyframe_calib):
        print(f"error: --sam-env / --sam-keyframe-calib belong to the VLM geometry; leave them out with --geometry {cfg.geometry}",
              file=sys.stderr)
        return EXIT_USAGE
    if cfg.geometry == "yolo" and not (cfg.yolo_env and cfg.yolo_weights):
        print("error: --geometry yolo needs --yolo-env (the YOLO venv directory or its python) and --yolo-weights",
              file=sys.stderr)
        return EXIT_USAGE
    if cfg.geometry != "yolo" and any(v is not None for v in (args.yolo_env, args.yolo_weights, args.yolo_conf,
                                                               args.yolo_imgsz, args.yolo_crop_mode)):
        print("error: --yolo-* options belong to --geometry yolo", file=sys.stderr)
        return EXIT_USAGE
    if cfg.geometry != "sam3" and (args.sam3_env or args.sam3_model):
        print("error: --sam3-env / --sam3-model belong to --geometry sam3", file=sys.stderr)
        return EXIT_USAGE
    if cfg.geometry == "yolo" and not (0.0 < cfg.yolo_conf < 1.0 and cfg.yolo_imgsz >= 32):
        print("error: --yolo-conf must be in (0, 1) and --yolo-imgsz >= 32", file=sys.stderr)
        return EXIT_USAGE
    if cfg.protocol == "qwen_native" and cfg.geometry != "vlm":
        print("error: --protocol qwen_native is a VLM protocol; it cannot be combined with --geometry "
              f"{cfg.geometry} (no LLM)", file=sys.stderr)
        return EXIT_USAGE
    if cfg.protocol == "qwen_native" and (cfg.sam_env or cfg.sam_keyframe_calib):
        print("error: SAM 2.1 snapping (--sam-env, v7 rule E1) was confirmed with the ruler protocol only; "
              "leave it out with --protocol qwen_native", file=sys.stderr)
        return EXIT_USAGE
    if cfg.keep_guardrail_iou is not None and not 0.0 <= cfg.keep_guardrail_iou <= 1.0:
        print("error: --keep-guardrail-iou must be in [0, 1] (0 switches the guardrail off)", file=sys.stderr)
        return EXIT_USAGE
    if cfg.protocol == "ruler" and cfg.guardrail_iou > 0:
        print("error: --keep-guardrail-iou belongs to --protocol qwen_native (v8 Track D1)", file=sys.stderr)
        return EXIT_USAGE
    if args.reasoning_effort and args.provider != "openai":
        print("error: --reasoning-effort applies to --provider openai (OpenAI-compatible servers such as Basalt)",
              file=sys.stderr)
        return EXIT_USAGE
    try:
        provider = make_provider(args.provider, args.model, args.timeout, reasoning_effort=args.reasoning_effort)
    except ProviderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if cfg.protocol == "qwen_native" and isinstance(provider, OpenAICompatProvider):
        # send what v8 Track D sent: thinking off, no response_format, max_tokens 1024 (explicit settings win)
        if provider.reasoning_effort is None:
            provider.reasoning_effort = native.DEFAULT_REASONING_EFFORT
            print(f"[qwen_native] reasoning_effort={native.DEFAULT_REASONING_EFFORT} (Track D default; "
                  "set --reasoning-effort or OPENAI_REASONING_EFFORT to change)")
        try:
            jm = env_flag("OPENAI_JSON_MODE")
        except ProviderError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_USAGE
        provider.json_mode = bool(jm) if jm is not None else False
        provider.max_tokens = provider.max_tokens or native.DEFAULT_MAX_TOKENS

    with Pipeline(cfg, provider) as pipe:
        return _run_pipeline(pipe, cfg, provider, stored, args)


def _run_pipeline(pipe, cfg, provider, stored, args) -> int:
    if stored is None:
        store.set_meta(pipe.conn, "config", {
            "inputs": cfg.inputs, "tasks_csv": cfg.tasks_csv, "zero_box_classes": cfg.zero_box_classes,
            "video_every": cfg.video_every, "video_fps": cfg.video_fps, "video_max_frames": cfg.video_max_frames,
            "route": cfg.route, "sequence": cfg.sequence, "sam_env": cfg.sam_env, "sam_device": cfg.sam_device,
            "sam_keyframe_calib": cfg.sam_keyframe_calib, "keyframe_max_gap": cfg.keyframe_max_gap,
            "geometry": cfg.geometry, "sam3_env": cfg.sam3_env, "sam3_model": cfg.sam3_model,
            "yolo_env": cfg.yolo_env, "yolo_weights": cfg.yolo_weights, "yolo_conf": cfg.yolo_conf,
            "yolo_imgsz": cfg.yolo_imgsz, "yolo_crop_mode": cfg.yolo_crop_mode,
            "protocol": cfg.protocol, "keep_guardrail_iou": cfg.keep_guardrail_iou,
            "tiny_px": cfg.triage.tiny_px,
            "review_confidence": cfg.triage.review_confidence, "audit_rate": cfg.triage.audit_rate, "seed": cfg.seed})
        pipe.conn.commit()
    if cfg.geometry == "sam3":
        provider_id = f"sam3:{cfg.sam3_model}"
    elif cfg.geometry == "yolo":
        provider_id = f"yolo:{Path(cfg.yolo_weights).name}:{cfg.yolo_crop_mode}:conf={cfg.yolo_conf}"
    else:
        provider_id = provider.cache_id + (f":{cfg.protocol}:guard={cfg.guardrail_iou:.2f}"
                                           if cfg.protocol == "qwen_native" else "")
    store.set_meta(pipe.conn, "last_provider", provider_id)
    if args.warm_cache:
        try:
            n = pipe.warm_cache_from(Path(args.warm_cache))
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_USAGE
        print(f"[cache] {n} finished VLM answer(s) available from {args.warm_cache} (copied only when used)")
    try:
        pipe.ingest()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if cfg.geometry == "sam3":  # no LLM: SAM 3 instances + the v10 triage rule
        from aqe_pipeline.sam3_geometry import Sam3Runner

        try:
            pipe.sam3_stage(Sam3Runner.from_env_dir(cfg.sam3_env, cfg.sam3_model, cfg.sam_device))
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            print(f"error: SAM 3 stage failed: {exc}", file=sys.stderr)
            return EXIT_ERRORS
        out = {"pending": [], "errors": [], "passes": 0}
    elif cfg.geometry == "yolo":  # no LLM: trained YOLO detector + the same rule shape
        from aqe_pipeline.yolo_geometry import YoloRunner

        try:
            pipe.yolo_stage(YoloRunner.from_env_dir(cfg.yolo_env, cfg.yolo_weights, cfg.sam_device, cfg.yolo_conf,
                                                    cfg.yolo_imgsz, cfg.yolo_crop_mode))
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            print(f"error: YOLO stage failed: {exc}", file=sys.stderr)
            return EXIT_ERRORS
        out = {"pending": [], "errors": [], "passes": 0}
    else:
        out = pipe.advance()
        if cfg.sam_env:
            from aqe_pipeline.sam_snap import SamSnapper

            try:
                pipe.sam_stage(SamSnapper.from_env_dir(cfg.sam_env, cfg.sam_device))
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                print(f"error: SAM stage failed: {exc}", file=sys.stderr)
                return EXIT_ERRORS
    fin = pipe.finalize()
    st = write_report(pipe.conn, cfg.workdir, provider_id)
    print(f"[run] final boxes={fin['final']} needs_review={fin['needs_review']} "
          f"vlm_auto_accepted={st['vlm_auto_accepted']} calls={st['vlm_calls']}")

    if out["pending"]:
        qdir = pipe.export_queue(out["pending"])
        print(f"[local_client] {len(out['pending'])} request(s) waiting -> {qdir}")
        print(f"  1) answer every alias in {qdir / 'manifest.json'} into {qdir / 'answers.json'}")
        print(f"  2) python v5_prod_pipeline/aqe.py import --workdir \"{cfg.workdir}\" --answers \"{qdir / 'answers.json'}\"")
        print(f"  3) python v5_prod_pipeline/aqe.py run --workdir \"{cfg.workdir}\" --provider local_client")
        return EXIT_WAITING
    if out["errors"]:
        print(f"[run] {len(out['errors'])} call(s) failed; rerun the same command to resume. First error: {out['errors'][0][1]}")
        return EXIT_ERRORS
    export_dir = Path(args.export_dir).resolve() if args.export_dir else cfg.workdir / "export"
    try:
        ex = export_run(pipe.conn, cfg.workdir, export_dir)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print(f"[export] {ex['json_files']} X-AnyLabeling JSON -> {ex['export_dir']} ; review queue: {ex['review_queue_csv']}")
    print(f"[report] {cfg.workdir / 'report' / 'summary.md'}")
    print(f"[review] python v5_prod_pipeline/aqe.py review --workdir \"{cfg.workdir}\"")
    return EXIT_DONE


def cmd_import(args) -> int:
    workdir = Path(args.workdir).resolve()
    if not (workdir / "run.sqlite").is_file():
        print(f"error: no run at {workdir}", file=sys.stderr)
        return EXIT_USAGE
    cfg = RunConfig(workdir=workdir)
    total = {"imported": 0, "invalid": [], "unknown_alias": []}
    with Pipeline(cfg, make_provider("local_client")) as pipe:
        for p in args.answers:
            doc = json.loads(Path(p).read_text(encoding="utf-8-sig"))
            res = pipe.import_answers(doc.get("results", doc) if isinstance(doc, dict) else {})
            total["imported"] += res["imported"]
            total["invalid"] += res["invalid"]
            total["unknown_alias"] += res["unknown_alias"]
    print(f"[import] stored {total['imported']} answer(s)")
    for alias, err in total["invalid"]:
        print(f"  invalid {alias}: {err}")
    if total["unknown_alias"]:
        print(f"  unknown aliases: {', '.join(total['unknown_alias'][:10])}")
    return EXIT_USAGE if total["invalid"] else EXIT_DONE


def cmd_status(args) -> int:
    db = Path(args.workdir).resolve() / "run.sqlite"
    if not db.is_file():
        print(f"error: no run at {db.parent}", file=sys.stderr)
        return EXIT_USAGE
    conn = store.connect(db)
    try:
        print(json.dumps(compute_stats(conn), ensure_ascii=False, indent=2))
    finally:
        conn.close()
    return EXIT_DONE


def cmd_review(args) -> int:
    from aqe_pipeline.workbench import serve

    serve(Path(args.workdir).resolve(), args.host, args.port)
    return EXIT_DONE


def cmd_export(args) -> int:
    workdir = Path(args.workdir).resolve()
    conn = store.connect(workdir / "run.sqlite")
    try:
        ex = export_run(conn, workdir, Path(args.export_dir).resolve() if args.export_dir else workdir / "export")
    finally:
        conn.close()
    print(json.dumps(ex, ensure_ascii=False, indent=2))
    return EXIT_DONE


def main(argv=None) -> int:
    _stdout_utf8()
    ap = argparse.ArgumentParser(description="v5 end-to-end VLM box refinement / zero-box / triage pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="ingest -> L1 rules -> VLM stages -> triage -> export")
    r.add_argument("--input", action="append", help="image folder, image file or video file (repeatable)")
    r.add_argument("--workdir", required=True)
    r.add_argument("--provider", default="local_client", choices=["local_client", "ollama", "mock", "gemini", "openai"],
                   help="zero-API first: local_client (default) / ollama (self-hosted); cloud APIs gemini/openai are optional")
    r.add_argument("--model", default=None)
    r.add_argument("--workers", type=int, default=4, help="concurrent API calls")
    r.add_argument("--rpm", type=float, default=0.0, help="max requests per minute (0 = unlimited)")
    r.add_argument("--max-attempts", type=int, default=4)
    r.add_argument("--timeout", type=float, default=90.0)
    r.add_argument("--tasks", default=None, help="CSV image,label[,x1,y1,x2,y2][,track_id]")
    r.add_argument("--zero-box-classes", default=None, help="comma list for images without any annotation")
    r.add_argument("--video-every", type=int, default=None, help="keep one frame every N (default 15)")
    r.add_argument("--video-fps", type=float, default=None)
    r.add_argument("--video-max-frames", type=int, default=None)
    r.add_argument("--route", choices=["all", "flagged"], default=None, help="all (default) or only L1-flagged boxes")
    r.add_argument("--sequence", action="store_true",
                   help="treat each image folder as ordered video frames (enables v1 temporal rules); videos always are")
    r.add_argument("--warm-cache", default=None,
                   help="reuse finished VLM answers from another run.sqlite (content-addressed, read-only)")
    r.add_argument("--sam-env", default=None,
                   help="enable SAM 2.1 boundary snapping (v7 rule E1: R1 -> SAM, R2 skipped); "
                        "dir made by v7_sam_refine/env/setup_sam_env.py")
    r.add_argument("--sam-device", default=None, choices=["auto", "cpu", "cuda"])
    r.add_argument("--sam-keyframe-calib", action="store_true",
                   help="v7 round-5 rule A1: tiny snapped boxes take the SAM->human offsets measured on the nearest "
                        "human keyframes (aqe_skip boxes) of the same track; needs --sam-env and --sequence or video")
    r.add_argument("--keyframe-max-gap", type=int, default=None,
                   help="max frames between a box and a usable keyframe (default 16, the confirmed distance)")
    r.add_argument("--protocol", choices=list(native.PROTOCOLS), default=None,
                   help="VLM answer protocol. ruler (default): v4 0~100 ruler pair, R1 + R2. qwen_native: single clean "
                        "512x512 crop / full frame, 0..1000 bbox_2d, no R2, keep-good-box guardrail (v8 Track D; "
                        "Basalt Qwen4 via --provider openai)")
    r.add_argument("--keep-guardrail-iou", type=float, default=None,
                   help="qwen_native: keep the original box when IoU(original, model box) >= this "
                        "(default 0.80, v8 Track D1; 0 = off)")
    r.add_argument("--reasoning-effort", default=None,
                   help="--provider openai: request reasoning_effort (also OPENAI_REASONING_EFFORT); "
                        "qwen_native defaults to 'none'")
    r.add_argument("--geometry", choices=["vlm", "sam3", "yolo"], default=None,
                   help="vlm (default): the LLM stages above; sam3: no LLM - SAM 3 finds the class instances and the "
                        "v10 triage rule keeps / replaces / sends each box to review (needs --sam3-env); yolo: no LLM - "
                        "a trained YOLO detector with the same rule shape (needs --yolo-env and --yolo-weights)")
    r.add_argument("--sam3-env", default=None,
                   help="SAM 3 venv directory (or its python) with torch + transformers >= 5.27; the weights come from "
                        "Hugging Face facebook/sam3 (gated: request access and log in once; set HF_HUB_CACHE)")
    r.add_argument("--sam3-model", default=None, help="Hugging Face model id for SAM 3 (default facebook/sam3)")
    r.add_argument("--yolo-env", default=None, help="YOLO venv directory (or its python) with torch + ultralytics")
    r.add_argument("--yolo-weights", default=None, help="Ultralytics detection weights (e.g. Track B best.pt)")
    r.add_argument("--yolo-conf", type=float, default=None, help="keep detections with conf >= this (default 0.25)")
    r.add_argument("--yolo-imgsz", type=int, default=None, help="inference size (default 448, the Track B crop size)")
    r.add_argument("--yolo-crop-mode", choices=["local_crop", "full"], default=None,
                   help="local_crop (default): 1.6x square crop around each box, resized to imgsz; full: whole frame")
    r.add_argument("--audit-rate", type=float, default=None, help="random audit share of auto-accepted boxes (default 0.15)")
    r.add_argument("--review-confidence", choices=["low", "medium"], default=None)
    r.add_argument("--tiny-px", type=float, default=None)
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--export-dir", default=None)
    r.add_argument("--env-file", default=None, help="optional KEY=VALUE file for API keys (never printed)")
    r.set_defaults(func=cmd_run)

    i = sub.add_parser("import", help="store local-client answers")
    i.add_argument("--workdir", required=True)
    i.add_argument("--answers", nargs="+", required=True)
    i.set_defaults(func=cmd_import)

    s = sub.add_parser("status")
    s.add_argument("--workdir", required=True)
    s.set_defaults(func=cmd_status)

    v = sub.add_parser("review", help="start the triage workbench")
    v.add_argument("--workdir", required=True)
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8768)
    v.set_defaults(func=cmd_review)

    e = sub.add_parser("export")
    e.add_argument("--workdir", required=True)
    e.add_argument("--export-dir", default=None)
    e.set_defaults(func=cmd_export)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
