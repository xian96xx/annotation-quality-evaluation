"""Run local Ollama VLM (e.g., gemma4:12b-it-q4_K_M) on bench40 blind queues."""

from __future__ import annotations

import argparse
import base64
import json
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
    """Extract and parse a JSON object from model output (tolerating code fences and wrapper text)."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Empty model response")

    # Strip fenced markdown code blocks if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost {...}
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidate = cleaned[start : end + 1]
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj

    raise ValueError(f"Could not parse JSON object from response: {text[:240]!r}")


def _ollama_chat(
    host: str,
    model: str,
    prompt_text: str,
    image_path: Path,
    *,
    think: bool = False,
    timeout: int = 120,
) -> tuple[str, float]:
    img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    url = host.rstrip("/") + "/api/chat"
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt_text,
                "images": [img_b64],
            }
        ],
        "stream": False,
        "think": think,
        "options": {"temperature": 0.0},
    }

    t0 = time.perf_counter()
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        err_body = err.read().decode("utf-8", errors="replace")
        # Fallback if an older Ollama version rejects 'think'
        if err.code == 400 and "think" in err_body.lower():
            body.pop("think", None)
            req2 = urllib.request.Request(
                url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req2, timeout=timeout) as resp2:
                payload = json.loads(resp2.read().decode("utf-8"))
        else:
            raise RuntimeError(f"Ollama HTTP {err.code}: {err_body}") from err

    elapsed = time.perf_counter() - t0
    content = (payload.get("message") or {}).get("content", "")
    return content, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local Ollama VLM on bench40 blind queues.")
    parser.add_argument("--model", default="gemma4:12b-it-q4_K_M")
    parser.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    parser.add_argument("--variants", nargs="+", default=["baseline", "pvr_ctm_gts"])
    parser.add_argument("--think", action="store_true", help="Enable model thinking if supported.")
    parser.add_argument("--force", action="store_true", help="Re-run already stored samples.")
    args = parser.parse_args()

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
                if r["provider"] == "ollama" and r["model"] == args.model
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
                for attempt in range(2):
                    extra = (
                        "\n\n[FORMAT REMINDER]: Output strictly ONE valid JSON object with no extra prose."
                        if attempt > 0
                        else ""
                    )
                    raw_text, dt = _ollama_chat(
                        args.host,
                        args.model,
                        prompt_text + mode_hint + extra,
                        Path(item["image_path"]),
                        think=args.think,
                    )
                    elapsed += dt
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
                        provider="ollama",
                        model=args.model,
                        verdict=parsed,
                    )
                    ok_count += 1
                else:
                    # Store explicit parse failure verdict so progress is tracked cleanly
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
                        provider="ollama",
                        model=args.model,
                        verdict=fallback,
                    )
                    err_count += 1

                latency_log.append(
                    {
                        "sample_id": sid,
                        "variant": variant,
                        "seconds": round(elapsed, 2),
                        "parse_ok": parsed is not None,
                    }
                )
                print(
                    f"[{variant} {idx}/{len(items)}] {sid}: "
                    f"{'OK' if parsed is not None else 'PARSE_ERR'} ({elapsed:.2f}s)"
                )

            print(
                f"Finished {variant} ({args.model}): ok={ok_count}, parse_err={err_count}, "
                f"skipped={skipped}, total_s={total_s:.1f}s"
            )
    finally:
        store.close()

    lat_path = out_dir / f"ollama_latency_{args.model.replace(':', '_')}.json"
    lat_path.write_text(json.dumps(latency_log, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
