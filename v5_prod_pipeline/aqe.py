"""v5 end-to-end annotation pipeline CLI.

    python v5_prod_pipeline/aqe.py run    --input <img dir | video | ...> --workdir <run dir> --provider gemini|openai|ollama|local_client|mock
    python v5_prod_pipeline/aqe.py run    --input <img dir> --workdir <run dir> --geometry sam3 --sam3-env <SAM 3 venv>   (no LLM)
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
from aqe_pipeline.providers import ProviderError, load_env_file, make_provider  # noqa: E402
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
    if cfg.geometry == "sam3" and (cfg.sam_env or cfg.sam_keyframe_calib):
        print("error: --sam-env / --sam-keyframe-calib belong to the VLM geometry; leave them out with --geometry sam3",
              file=sys.stderr)
        return EXIT_USAGE
    try:
        provider = make_provider(args.provider, args.model, args.timeout)
    except ProviderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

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
            "tiny_px": cfg.triage.tiny_px,
            "review_confidence": cfg.triage.review_confidence, "audit_rate": cfg.triage.audit_rate, "seed": cfg.seed})
        pipe.conn.commit()
    provider_id = f"sam3:{cfg.sam3_model}" if cfg.geometry == "sam3" else provider.cache_id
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
    r.add_argument("--geometry", choices=["vlm", "sam3"], default=None,
                   help="vlm (default): the LLM stages above; sam3: no LLM - SAM 3 finds the class instances and the "
                        "v10 triage rule keeps / replaces / sends each box to review (needs --sam3-env)")
    r.add_argument("--sam3-env", default=None,
                   help="SAM 3 venv directory (or its python) with torch + transformers >= 5.27; the weights come from "
                        "Hugging Face facebook/sam3 (gated: request access and log in once; set HF_HUB_CACHE)")
    r.add_argument("--sam3-model", default=None, help="Hugging Face model id for SAM 3 (default facebook/sam3)")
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
