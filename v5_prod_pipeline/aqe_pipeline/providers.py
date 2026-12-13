"""VLM providers with retries, rate limiting and usage accounting (stdlib HTTP only).

Providers:
* ``mock``          deterministic no-vision answers (keep / pass / not found, confidence=low) for dry runs.
* ``local_client``  zero-API mode: requests are exported to an anonymized queue, a multimodal client
                    (a person or an agent) writes answers.json, ``aqe.py import`` stores them.
* ``gemini``        Google Generative Language REST ``generateContent`` (key via header, not URL).
* ``openai``        any OpenAI-compatible ``/chat/completions`` endpoint (OpenAI, vLLM, LM Studio...).
* ``ollama``        native Ollama ``/api/chat`` with base64 images (local / tunnelled models).

API keys are read from environment variables only and are never logged or stored.
"""

from __future__ import annotations

import base64
import json
import os
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class PendingExternal(Exception):
    """Raised by local_client: the answer must come from an external client via `aqe.py import`."""


class ProviderError(Exception):
    """Non-retryable provider failure (bad request, auth error, malformed response)."""


class RetryableError(Exception):
    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


@dataclass
class ProviderResult:
    text: str
    usage: dict = field(default_factory=dict)
    latency_ms: float = 0.0
    attempts: int = 1


class RateLimiter:
    """Thread-safe minimum interval between request starts (requests per minute; 0 = unlimited)."""

    def __init__(self, rpm: float = 0.0):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next = 0.0

    def acquire(self):
        if not self.interval:
            return
        with self._lock:
            now = time.monotonic()
            wait = self._next - now
            self._next = max(now, self._next) + self.interval
        if wait > 0:
            time.sleep(wait)


def _redact(text: str, secrets: list[str]) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "[REDACTED]")
    return text


LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def is_loopback_url(url: str) -> bool:
    try:
        host = (urllib.parse.urlsplit(url).hostname or "").lower()
    except ValueError:
        return False
    return host in LOOPBACK_HOSTS


def _open(req: urllib.request.Request, timeout: float):
    """Loopback servers (Basalt, Ollama, vLLM on this machine) bypass any system / environment proxy: a desktop
    proxy such as 127.0.0.1:7890 otherwise intercepts the request to 127.0.0.1:8080 and the call fails."""
    if is_loopback_url(req.full_url):
        return _NO_PROXY_OPENER.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def http_post_json(url: str, payload: dict, headers: dict, timeout: float, secrets: list[str]) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with _open(req, timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        msg = _redact(f"HTTP {exc.code}: {body[:300]}", secrets)
        if exc.code in RETRYABLE_STATUS:
            ra = exc.headers.get("Retry-After") if exc.headers else None
            try:
                ra_val = float(ra) if ra is not None else None
            except ValueError:
                ra_val = None
            raise RetryableError(msg, ra_val) from None
        raise ProviderError(msg) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise RetryableError(_redact(f"network error: {exc}", secrets)) from None
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        raise ProviderError(_redact(f"non-JSON response: {body[:200]}", secrets)) from None


class BaseProvider:
    name = "base"
    is_external_queue = False

    def __init__(self, model: str = "", timeout: float = 90.0):
        self.model = model
        self.timeout = timeout

    @property
    def cache_id(self) -> str:
        return f"{self.name}:{self.model}"

    def complete(self, prompt: str, image_bytes: bytes, stage: str = "", mime: str = "image/jpeg") -> ProviderResult:
        raise NotImplementedError


class MockProvider(BaseProvider):
    """No visual inference: keeps boxes, passes R2, abstains on zero-box. Everything gets low confidence.
    Prompts of the Qwen-native protocol (they ask for ``bbox_2d``) get answers in that schema."""

    name = "mock"

    def __init__(self, model: str = "mock-v1", timeout: float = 1.0):
        super().__init__(model or "mock-v1", timeout)

    def complete(self, prompt, image_bytes, stage="", mime="image/jpeg"):
        if "bbox_2d" in prompt:
            if stage == "S1":
                obj = {"found": False, "bbox_2d": None, "confidence": "low", "reason": "mock provider: no visual inference"}
            else:
                obj = {"action": "keep", "bbox_2d": None, "confidence": "low", "reason": "mock provider: no visual inference"}
            return ProviderResult(text=json.dumps(obj, ensure_ascii=False), usage={}, latency_ms=0.0)
        if stage == "S1":
            obj = {"found": False, "object_desc": "mock provider", "coarse_box_100": None,
                   "confidence": "low", "reason": "mock provider: no visual inference"}
        elif stage == "R2":
            obj = {"edges": {}, "action": "pass", "final_box_100": None, "confidence": "low",
                   "reason": "mock provider: no visual inference"}
        else:
            obj = {"target_recognized": False, "action": "keep", "refined_box_100": None, "confidence": "low",
                   "reason": "mock provider: no visual inference"}
        return ProviderResult(text=json.dumps(obj, ensure_ascii=False), usage={}, latency_ms=0.0)


class LocalClientProvider(BaseProvider):
    name = "local_client"
    is_external_queue = True

    def __init__(self, model: str = "local_client", timeout: float = 0.0):
        super().__init__(model or "local_client", timeout)

    def complete(self, prompt, image_bytes, stage="", mime="image/jpeg"):
        raise PendingExternal("answer must be imported from the local client queue")


class GeminiProvider(BaseProvider):
    name = "gemini"

    def __init__(self, model: str, api_key: str, base_url: str = "https://generativelanguage.googleapis.com",
                 timeout: float = 90.0):
        super().__init__(model, timeout)
        if not api_key:
            raise ProviderError("GEMINI_API_KEY is not set")
        self._key = api_key
        self.base_url = base_url.rstrip("/")

    def complete(self, prompt, image_bytes, stage="", mime="image/jpeg"):
        payload = {
            "contents": [{"role": "user", "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": mime, "data": base64.b64encode(image_bytes).decode("ascii")}},
            ]}],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }
        url = f"{self.base_url}/v1beta/models/{self.model}:generateContent"
        data = http_post_json(url, payload, {"x-goog-api-key": self._key}, self.timeout, [self._key])
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError, TypeError):
            raise ProviderError(f"unexpected Gemini response: {str(data)[:200]}") from None
        um = data.get("usageMetadata", {}) or {}
        return ProviderResult(text=text, usage={"input_tokens": um.get("promptTokenCount"),
                                                "output_tokens": um.get("candidatesTokenCount")})


class OpenAICompatProvider(BaseProvider):
    name = "openai"

    def __init__(self, model: str, api_key: str, base_url: str = "https://api.openai.com/v1", timeout: float = 90.0,
                 json_mode: bool = True, reasoning_effort: str | None = None, max_tokens: int | None = None):
        super().__init__(model, timeout)
        self._key = api_key
        self.base_url = base_url.rstrip("/")
        self.json_mode = json_mode
        # e.g. "none" for Basalt / Qwen4 (v8 Track D: thinking off is better and ~6x faster than "high")
        self.reasoning_effort = (reasoning_effort or "").strip() or None
        self.max_tokens = max_tokens

    @property
    def cache_id(self) -> str:
        base = f"{self.name}:{self.model}"
        return base if self.reasoning_effort is None else f"{base}:re={self.reasoning_effort}"

    def complete(self, prompt, image_bytes, stage="", mime="image/jpeg"):
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(image_bytes).decode('ascii')}"}},
            ]}],
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.max_tokens:
            payload["max_tokens"] = int(self.max_tokens)
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        data = http_post_json(f"{self.base_url}/chat/completions", payload, headers, self.timeout, [self._key])
        try:
            text = str(data["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError):
            raise ProviderError(f"unexpected OpenAI-compatible response: {str(data)[:200]}") from None
        u = data.get("usage", {}) or {}
        return ProviderResult(text=text, usage={"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")})


class OllamaProvider(BaseProvider):
    name = "ollama"

    def __init__(self, model: str, host: str = "http://127.0.0.1:11434", timeout: float = 180.0,
                 think: bool | None = None):
        super().__init__(model, timeout)
        self.host = host.rstrip("/")
        self.think = think  # None = server default; False switches thinking off on thinking-capable models

    @property
    def cache_id(self) -> str:
        base = f"{self.name}:{self.model}"
        return base if self.think is None else f"{base}:think={'on' if self.think else 'off'}"

    def complete(self, prompt, image_bytes, stage="", mime="image/jpeg"):
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
            "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(image_bytes).decode("ascii")]}],
        }
        if self.think is not None:
            payload["think"] = self.think
        data = http_post_json(f"{self.host}/api/chat", payload, {}, self.timeout, [])
        try:
            text = str(data["message"]["content"]).strip()
        except (KeyError, TypeError):
            raise ProviderError(f"unexpected Ollama response: {str(data)[:200]}") from None
        return ProviderResult(text=text, usage={"input_tokens": data.get("prompt_eval_count"),
                                                "output_tokens": data.get("eval_count")})


def call_with_retries(provider: BaseProvider, prompt: str, image_bytes: bytes, stage: str,
                      limiter: RateLimiter | None = None, max_attempts: int = 4, base_delay: float = 1.0,
                      max_delay: float = 30.0, sleep=time.sleep) -> ProviderResult:
    """Exponential backoff with jitter on retryable errors; honours Retry-After when given."""
    last: Exception | None = None
    for attempt in range(1, max(1, max_attempts) + 1):
        if limiter:
            limiter.acquire()
        t0 = time.perf_counter()
        try:
            res = provider.complete(prompt, image_bytes, stage=stage)
            res.latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            res.attempts = attempt
            return res
        except RetryableError as exc:
            last = exc
            if attempt >= max_attempts:
                break
            delay = exc.retry_after if exc.retry_after is not None else min(max_delay, base_delay * (2 ** (attempt - 1)))
            sleep(max(0.0, delay) + random.uniform(0, 0.25 * base_delay))
    raise ProviderError(f"gave up after {max_attempts} attempts: {last}")


def env_flag(var: str) -> bool | None:
    """Optional on/off switch from the environment: unset or empty -> None (keep the default)."""
    raw = os.environ.get(var, "").strip().lower()
    if not raw:
        return None
    if raw in ("1", "true", "on", "yes"):
        return True
    if raw in ("0", "false", "off", "no"):
        return False
    raise ProviderError(f"{var} must be on/off (got {raw!r})")


def make_provider(name: str, model: str | None = None, timeout: float = 90.0,
                  reasoning_effort: str | None = None) -> BaseProvider:
    name = (name or "mock").strip().lower()
    env_model = os.environ.get("VLM_MODEL", "").strip()
    if name == "mock":
        return MockProvider(model or "mock-v1")
    if name == "local_client":
        return LocalClientProvider(model or "local_client")
    if name == "gemini":
        return GeminiProvider(model or env_model or "gemini-2.5-flash", os.environ.get("GEMINI_API_KEY", "").strip(),
                              os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com").strip(),
                              timeout)
    if name == "openai":
        effort = reasoning_effort or os.environ.get("OPENAI_REASONING_EFFORT", "").strip() or None
        return OpenAICompatProvider(model or env_model or "gpt-4o", os.environ.get("OPENAI_API_KEY", "").strip(),
                                    os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip(), timeout,
                                    reasoning_effort=effort)
    if name == "ollama":
        return OllamaProvider(model or env_model or "qwen2.5vl:7b",
                              os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip(), max(timeout, 180.0),
                              think=env_flag("OLLAMA_THINK"))
    raise ProviderError(f"unknown provider: {name}")


def load_env_file(path) -> list[str]:
    """Minimal KEY=VALUE reader; never overrides existing variables; returns the keys it set (not values)."""
    from pathlib import Path

    p = Path(path)
    if not p.is_file():
        return []
    set_keys = []
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v
            set_keys.append(k)
    return set_keys
