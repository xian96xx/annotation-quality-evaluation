"""Run VLM-as-a-Judge QA via local multimodal client (zero-API default) or overseas APIs.

Supported providers:
  - local_client (default): Zero-API workflow for native multimodal clients (e.g. Antigravity).
      1) --export-queue exports a strictly blind JSON manifest (frame_id + image_path only,
         no v1 alerts or human ground truth) for pending frames.
      2) --import-results validates client-produced JSON judgments with the exact same schema
         parser and stores them into v2_vlm_judge/results/review_log.sqlite.
  - gemini / openai: Direct overseas multimodal API batch calls with breakpoint resume.
"""

import argparse
import base64
import json
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

V2_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = V2_ROOT / "results" / "review_log.sqlite"
PROMPT_PATH = V2_ROOT / "prompts" / "vlm_qa_prompt.md"
ENV_PATH = V2_ROOT / ".env"

VALID_DEFECTS = {"none", "loose_box", "missed_target", "occlusion_error", "offset_drift", "other"}
VALID_CONFIDENCE = {"high", "medium", "low"}
DEFAULT_MODELS = {
    "local_client": "Gemini 4 Neon (antigravity_blind_pilot)",
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o",
}


def load_dotenv(path: Path):
    """Minimal .env reader (does not override already-set environment variables)."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def resolve_image_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (V2_ROOT / p)


def build_prompt(base_prompt: str, mode: str) -> str:
    if mode == "full_frame":
        mode_note = (
            "\n\n[当前输入模式：full_frame] 图像为完整原始视频帧，目标标注框以红框和 `box_1` 标出。"
            "请严格输出单个合法 JSON 对象。"
        )
    else:
        mode_note = (
            "\n\n[当前输入模式：crop_context] 图像为左右拼接图：左侧为目标框外扩 2.5 倍后的局部放大图（含红框与 `box_1`），"
            "右侧为带红框定位的原图缩略图。请以左侧放大图为主判断目标边界与贴合度，以右侧缩略图辅助确认全局位置，严格输出单个合法 JSON 对象。"
        )
    return base_prompt.strip() + mode_note


def call_gemini(api_key: str, model: str, prompt: str, img_b64: str, timeout: int) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError(f"Empty Gemini candidates: {json.dumps(data, ensure_ascii=False)[:400]}")
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()


def call_openai(
    api_key: str,
    base_url: str,
    model: str,
    prompt: str,
    img_b64: str,
    timeout: int,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                    },
                ],
            }
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choices = data.get("choices") or []
    if not choices:
        raise ValueError(f"Empty OpenAI choices: {json.dumps(data, ensure_ascii=False)[:400]}")
    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if isinstance(c, dict)).strip()
    return str(content).strip()


def parse_vlm_json(raw_text: str) -> tuple[dict | None, str]:
    """Extract and validate required JSON schema; return (parsed_dict, error_message)."""
    if not raw_text or not raw_text.strip():
        return None, "Empty model response"

    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fence.group(1) if fence else cleaned
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]

    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, f"JSON decode error: {exc}"

    if not isinstance(obj, dict):
        return None, "Response JSON is not an object"

    is_valid = obj.get("is_valid")
    defect_type = str(obj.get("defect_type", "")).strip().lower()
    confidence = str(obj.get("confidence", "")).strip().lower()
    reason = str(obj.get("reason", "")).strip()

    if not isinstance(is_valid, bool):
        return None, f"Invalid is_valid type: {type(is_valid).__name__}"
    if defect_type not in VALID_DEFECTS:
        return None, f"Invalid defect_type: {defect_type!r}"
    if confidence not in VALID_CONFIDENCE:
        return None, f"Invalid confidence: {confidence!r}"
    if not reason:
        return None, "Missing non-empty reason"

    return {
        "is_valid": 1 if is_valid else 0,
        "defect_type": defect_type,
        "confidence": confidence,
        "reason": reason,
    }, ""


def upsert_vlm_run(
    conn: sqlite3.Connection,
    frame_id: str,
    mode: str,
    provider: str,
    model: str,
    raw_text: str,
    parsed: dict | None,
    parse_err: str,
    latency_ms: int,
):
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    parse_failed = 0 if parsed is not None else 1
    conn.execute(
        """
        INSERT INTO vlm_runs (
            frame_id, mode, provider, model, raw_response,
            is_valid, defect_type, confidence, reason,
            parse_failed, error_message, latency_ms, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(frame_id, mode, model) DO UPDATE SET
            provider = excluded.provider,
            raw_response = excluded.raw_response,
            is_valid = excluded.is_valid,
            defect_type = excluded.defect_type,
            confidence = excluded.confidence,
            reason = excluded.reason,
            parse_failed = excluded.parse_failed,
            error_message = excluded.error_message,
            latency_ms = excluded.latency_ms,
            created_at = excluded.created_at
        """,
        (
            frame_id,
            mode,
            provider,
            model,
            raw_text,
            parsed["is_valid"] if parsed else None,
            parsed["defect_type"] if parsed else "",
            parsed["confidence"] if parsed else "",
            parsed["reason"] if parsed else "",
            parse_failed,
            parse_err,
            latency_ms,
            now_iso,
        ),
    )


def run_local_client_mode(conn: sqlite3.Connection, args, model: str, path_col: str):
    """Zero-API workflow: export strictly blind image queues or import client judgments."""
    provider_tag = args.source or "antigravity_blind_pilot"

    if args.import_results:
        src = Path(args.import_results)
        if not src.exists():
            sys.exit(f"Error: Import JSON file not found: {src}")
        payload = json.loads(src.read_text(encoding="utf-8-sig"))
        items = payload["results"] if isinstance(payload, dict) and "results" in payload else payload
        if not isinstance(items, list):
            sys.exit("Error: Expected a JSON list (or object with 'results' list).")

        known_frames = {r[0] for r in conn.execute("SELECT frame_id FROM frames").fetchall()}
        done_ids = {
            r[0]
            for r in conn.execute(
                "SELECT frame_id FROM vlm_runs WHERE mode = ? AND model = ?",
                (args.mode, model),
            ).fetchall()
        }

        ok_count = parse_fail_count = skipped = 0
        for item in items:
            fid = str(item["frame_id"])
            if fid not in known_frames:
                print(f"  [WARN] Unknown frame_id skipped: {fid}")
                continue
            if not args.force and fid in done_ids:
                skipped += 1
                continue
            if "raw_response" in item and isinstance(item["raw_response"], str):
                raw_text = item["raw_response"]
            else:
                obj = item.get("judgment", item)
                raw_text = json.dumps(
                    {
                        "is_valid": obj.get("is_valid"),
                        "defect_type": obj.get("defect_type"),
                        "confidence": obj.get("confidence"),
                        "reason": obj.get("reason"),
                    },
                    ensure_ascii=False,
                )
            parsed, parse_err = parse_vlm_json(raw_text)
            upsert_vlm_run(conn, fid, args.mode, provider_tag, model, raw_text, parsed, parse_err, 0)
            if parsed is None:
                parse_fail_count += 1
                print(f"  {fid} | PARSE_FAILED | {parse_err}")
            else:
                ok_count += 1
                print(
                    f"  {fid} | valid={bool(parsed['is_valid'])} | "
                    f"defect={parsed['defect_type']} | conf={parsed['confidence']}"
                )
        conn.commit()
        print(
            f"\nImported local_client results ({args.mode}, model={model}): "
            f"parsed_ok={ok_count}, parse_failed={parse_fail_count}, skipped={skipped}"
        )
        return

    # Default action for local_client: export strictly blind queue (frame_id + image_path only!)
    frames = conn.execute(f"SELECT frame_id, {path_col} AS img_path FROM frames ORDER BY frame_id").fetchall()
    done_ids = {
        r[0]
        for r in conn.execute(
            "SELECT frame_id FROM vlm_runs WHERE mode = ? AND model = ?",
            (args.mode, model),
        ).fetchall()
    }
    todo = [f for f in frames if args.force or f["frame_id"] not in done_ids]
    skipped = len(frames) - len(todo)
    if args.limit is not None:
        todo = todo[: args.limit]

    out_path = Path(args.export_queue) if args.export_queue else (V2_ROOT / "results" / f"blind_queue_{args.mode}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    queue_doc = {
        "mode": args.mode,
        "provider": provider_tag,
        "model": model,
        "prompt_path": str(PROMPT_PATH.resolve()),
        "blind_isolation_note": "Contains frame_id and visual input image paths ONLY. Do not read selected_frames.csv or v1 alerts.",
        "pending_count": len(todo),
        "items": [
            {
                "frame_id": r["frame_id"],
                "image_path": str(resolve_image_path(r["img_path"]).resolve()),
            }
            for r in todo
        ],
    }
    out_path.write_text(json.dumps(queue_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[local_client] Exported blind queue: {out_path}\n"
        f"  Mode={args.mode} | Model={model} | Pending={len(todo)} | AlreadyDone(skipped)={skipped}"
    )
    if todo:
        print("  Next: Have your native multimodal client inspect ONLY the images in this queue, then run:")
        print(
            f'    python v2_vlm_judge/scripts/02_run_vlm_judge.py --provider local_client '
            f'--mode {args.mode} --import-results <results.json> --model "{model}"'
        )


def main():
    load_dotenv(ENV_PATH)

    ap = argparse.ArgumentParser(
        description="Run VLM-as-a-Judge QA via local multimodal client (default, no API key) or Gemini/OpenAI API."
    )
    ap.add_argument(
        "--provider",
        choices=["local_client", "gemini", "openai"],
        default="local_client",
        help="Execution backend: local_client (zero-API default), gemini, or openai.",
    )
    ap.add_argument(
        "--mode",
        choices=["full_frame", "crop_context"],
        default="full_frame",
        help="Visual input mode to evaluate (default: full_frame).",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of pending frames to export/call in this run (default: all pending).",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Re-run/re-export/overwrite existing results for the same (frame_id, mode, model).",
    )
    ap.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name override (default: VLM_MODEL env var, else provider default).",
    )
    ap.add_argument(
        "--source",
        type=str,
        default=None,
        help="Optional provider source label for local_client (default: antigravity_blind_pilot).",
    )
    ap.add_argument(
        "--export-queue",
        type=str,
        default=None,
        help="[local_client] Output path for strictly blind pending-frames JSON queue.",
    )
    ap.add_argument(
        "--import-results",
        type=str,
        default=None,
        help="[local_client] Import validated JSON results produced by native multimodal client.",
    )
    ap.add_argument("--timeout", type=int, default=60, help="HTTP timeout in seconds (default: 60).")
    ap.add_argument("--delay", type=float, default=0.3, help="Delay between API calls in seconds (default: 0.3).")
    args = ap.parse_args()

    model = args.model or os.environ.get("VLM_MODEL", "").strip() or DEFAULT_MODELS[args.provider]

    if not DB_PATH.exists():
        sys.exit(f"Error: SQLite database not found: {DB_PATH}\nPlease run 01_prepare_inputs.py first.")
    if not PROMPT_PATH.exists():
        sys.exit(f"Error: Prompt file not found: {PROMPT_PATH}")

    path_col = "full_frame_path" if args.mode == "full_frame" else "crop_context_path"

    if args.provider == "local_client":
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        try:
            run_local_client_mode(conn, args, model, path_col)
        finally:
            conn.close()
        return

    # Validate API key for external API providers
    if args.provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            sys.exit(
                "Error: 缺少环境变量 GEMINI_API_KEY。\n"
                "请先配置 Gemini API Key（或在 v2_vlm_judge/.env 中写入 GEMINI_API_KEY=...）：\n"
                '  PowerShell: $env:GEMINI_API_KEY="your-key"\n'
                '  Bash      : export GEMINI_API_KEY="your-key"\n'
                "或者改用免 API 的本地客户端盲审模式：--provider local_client"
            )
        base_url = ""
    else:
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            sys.exit(
                "Error: 缺少环境变量 OPENAI_API_KEY。\n"
                "请先配置 OpenAI 兼容 API Key（或在 v2_vlm_judge/.env 中写入 OPENAI_API_KEY=...）：\n"
                '  PowerShell: $env:OPENAI_API_KEY="your-key"\n'
                '  Bash      : export OPENAI_API_KEY="your-key"\n'
                "可选配置 OPENAI_BASE_URL（默认 https://api.openai.com/v1），或改用 --provider local_client。"
            )
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()

    prompt = build_prompt(PROMPT_PATH.read_text(encoding="utf-8"), args.mode)

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        frames = conn.execute(
            f"SELECT frame_id, {path_col} AS img_path FROM frames ORDER BY frame_id"
        ).fetchall()
        if not frames:
            sys.exit("Error: No frames found in review_log.sqlite. Run 01_prepare_inputs.py first.")

        done_ids = {
            r[0]
            for r in conn.execute(
                "SELECT frame_id FROM vlm_runs WHERE mode = ? AND model = ?",
                (args.mode, model),
            ).fetchall()
        }

        todo = [f for f in frames if args.force or f["frame_id"] not in done_ids]
        skipped = len(frames) - len(todo)
        if args.limit is not None:
            todo = todo[: args.limit]

        print(
            f"Provider={args.provider} | Model={model} | Mode={args.mode} | "
            f"Pending={len(todo)} | Skipped(resumed)={skipped}"
        )
        if not todo:
            print("All frames already processed for this (mode, model). Use --force to re-run.")
            return

        ok_count = 0
        parse_fail_count = 0
        api_err_count = 0

        for idx, row in enumerate(todo, 1):
            fid = row["frame_id"]
            img_file = resolve_image_path(row["img_path"])
            if not img_file.exists():
                print(f"  [{idx}/{len(todo)}] {fid} | SKIP (image missing: {img_file})")
                api_err_count += 1
                continue

            img_b64 = base64.b64encode(img_file.read_bytes()).decode("ascii")
            t0 = time.perf_counter()
            raw_text = ""
            err_msg = ""

            try:
                if args.provider == "gemini":
                    raw_text = call_gemini(api_key, model, prompt, img_b64, args.timeout)
                else:
                    raw_text = call_openai(api_key, base_url, model, prompt, img_b64, args.timeout)
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:400]
                err_msg = f"HTTP {exc.code}: {body}"
                if exc.code in (401, 403):
                    sys.exit(f"Authentication failed ({exc.code}): {body}")
            except Exception as exc:
                err_msg = f"Request error: {exc}"

            latency_ms = round((time.perf_counter() - t0) * 1000)

            if err_msg:
                api_err_count += 1
                print(f"  [{idx}/{len(todo)}] {fid} | API_ERROR ({latency_ms}ms) | {err_msg}")
                continue

            parsed, parse_err = parse_vlm_json(raw_text)
            upsert_vlm_run(conn, fid, args.mode, args.provider, model, raw_text, parsed, parse_err, latency_ms)
            conn.commit()

            if parsed is None:
                parse_fail_count += 1
                print(f"  [{idx}/{len(todo)}] {fid} | PARSE_FAILED ({latency_ms}ms) | {parse_err}")
            else:
                ok_count += 1
                print(
                    f"  [{idx}/{len(todo)}] {fid} | valid={bool(parsed['is_valid'])} | "
                    f"defect={parsed['defect_type']} | conf={parsed['confidence']} | {latency_ms}ms"
                )

            if args.delay > 0 and idx < len(todo):
                time.sleep(args.delay)

        print(
            f"\nFinished batch: parsed_ok={ok_count}, parse_failed={parse_fail_count}, "
            f"api_errors={api_err_count}, skipped={skipped}"
        )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
