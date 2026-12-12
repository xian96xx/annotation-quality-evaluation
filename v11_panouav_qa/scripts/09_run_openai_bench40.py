"""Run an OpenAI-compatible VLM server (e.g., local Basalt) on bench40 blind queues."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.error
import urllib.request

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from panouav_qa.store import QAStore, validate_vlm_verdict


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from model output, tolerating think blocks and fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    if not cleaned:
        raise ValueError("Empty model response")

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidate = cleaned[start : end + 1]
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj

    raise ValueError(f"Could not parse JSON object from response: {text[:240]!r}")


def _encode_image_data_url(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    if not mime:
        mime = "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _openai_chat(
    base_url: str,
    api_key: str,
    model: str,
    prompt_text: str,
    image_path: Path,
    *,
    reasoning_effort: str = "none",
    max_tokens: int = 1024,
    timeout: int = 180,
) -> tuple[str, float, dict[str, Any]]:
    url = base_url.rstrip("/") + "/chat/completions"
    data_url = _encode_image_data_url(image_path)
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    t0 = time.perf_counter()
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        err_body = err.read().decode("utf-8", errors="replace")
        if err.code == 400 and "reasoning_effort" in body and "reasoning_effort" in err_body.lower():
            body.pop("reasoning_effort", None)
            req2 = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req2, timeout=timeout) as resp2:
                payload = json.loads(resp2.read().decode("utf-8"))
        else:
            raise RuntimeError(f"OpenAI API HTTP {err.code}: {err_body}") from err

    elapsed = time.perf_counter() - t0
    choices = payload.get("choices") or []
    message = choices[0].get("message", {}) if choices else {}
    content = message.get("content") or ""
    usage = payload.get("usage") or {}
    return content, elapsed, usage


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OpenAI-compatible VLM on bench40 blind queues.")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "not-needed"))
    parser.add_argument("--provider", default="basalt")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--model-label", default="", help="Optional model label stored in SQLite and latency filename.")
    parser.add_argument("--variants", nargs="+", default=["baseline", "pvr_ctm_gts"])
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--force", action="store_true", help="Re-run already stored samples.")
    args = parser.parse_args()
    model_label = args.model_label.strip() or args.model

    out_dir = MODULE_ROOT / "results" / "bench40"
    store = QAStore(out_dir / "bench40.sqlite")
    latency_log: list[dict[str, Any]] = []

    try:
        for variant in args.variants:
            q_path = out_dir / "queue" / f"blind_queue_{variant}.json"
            if not q_path.exists():
                raise FileNotFoundError(f"Missing blind queue {q_path}")
            items = json.loads(q_path.read_text(encoding="utf-8"))

            existing_ids = {
                r["sample_id"]
                for r in store.list_verdicts(variant=variant)
                if r["provider"] == args.provider and r["model"] == model_label
            }

            ok_count = 0
            err_count = 0
            skipped = 0
            total_s = 0.0

            for idx, item in enumerate(items, start=1):
                sid = item["sample_id"]
                if not args.force and sid in existing_ids:
                    skipped += 1
                    continue

                prompt_text = Path(item["prompt_path"]).read_text(encoding="utf-8")
                mode_hint = (
                    "\n\n[CURRENT ITEM MODE]: EMPTY (NO BOX) — judge true_empty vs missed_target."
                    if item["candidate_mode"] == "empty"
                    else "\n\n[CURRENT ITEM MODE]: BOXED — inspect the 1px red dashed candidate box."
                )

                parsed: dict[str, Any] | None = None
                last_err: str | None = None
                elapsed = 0.0
                last_usage: dict[str, Any] = {}
                for attempt in range(2):
                    extra = (
                        "\n\n[FORMAT REMINDER]: Output strictly ONE valid JSON object with no extra prose."
                        if attempt > 0
                        else ""
                    )
                    raw_text, dt, usage = _openai_chat(
                        args.base_url,
                        args.api_key,
                        args.model,
                        prompt_text + mode_hint + extra,
                        Path(item["image_path"]),
                        reasoning_effort=args.reasoning_effort,
                        max_tokens=args.max_tokens,
                        timeout=args.timeout,
                    )
                    elapsed += dt
                    last_usage = usage
                    try:
                        obj = extract_json_object(raw_text)
                        validate_vlm_verdict(obj)
                        parsed = obj
                        break
                    except Exception as exc:
                        last_err = f"{type(exc).__name__}: {exc}"

                total_s += elapsed
                if parsed is not None:
                    store.upsert_verdict(
                        sample_id=sid,
                        variant=variant,
                        provider=args.provider,
                        model=model_label,
                        verdict=parsed,
                    )
                    ok_count += 1
                else:
                    fallback = {
                        "recognized": False,
                        "is_same_as_anchor": "uncertain",
                        "motion_consistent": "uncertain",
                        "is_valid": False,
                        "defect_type": "unrecognizable",
                        "confidence": "low",
                        "reason": f"PARSE_ERROR: {last_err}",
                    }
                    store.upsert_verdict(
                        sample_id=sid,
                        variant=variant,
                        provider=args.provider,
                        model=model_label,
                        verdict=fallback,
                    )
                    err_count += 1

                latency_log.append(
                    {
                        "sample_id": sid,
                        "variant": variant,
                        "seconds": round(elapsed, 2),
                        "parse_ok": parsed is not None,
                        "usage": last_usage,
                    }
                )
                print(
                    f"[{variant} {idx}/{len(items)}] {sid}: "
                    f"{'OK' if parsed is not None else 'PARSE_ERR'} ({elapsed:.2f}s)"
                )

            print(
                f"Finished {variant} ({args.provider}/{model_label}): ok={ok_count}, parse_err={err_count}, "
                f"skipped={skipped}, total_s={total_s:.1f}s"
            )
    finally:
        store.close()

    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model_label)
    lat_path = out_dir / f"openai_latency_{args.provider}_{safe_model}.json"
    lat_path.write_text(json.dumps(latency_log, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
