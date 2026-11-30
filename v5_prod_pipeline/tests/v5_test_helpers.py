"""Shared fixtures for v5 tests: synthetic images/annotations and a fake multi-provider VLM server."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageDraw

V5_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = V5_ROOT.parent
if str(V5_ROOT) not in sys.path:
    sys.path.insert(0, str(V5_ROOT))

TEST_KEY = "test-key-not-a-secret-123"

R1_ANSWER = {"target_recognized": True, "edge_readings": "synthetic", "action": "refine",
             "refined_box_100": [20, 22, 80, 78], "confidence": "high", "reason": "synthetic refine"}
R2_ANSWER = {"edges": {"top": "tight", "bottom": "tight", "left": "tight", "right": "tight"}, "action": "pass",
             "final_box_100": [20, 22, 80, 78], "confidence": "high", "reason": "synthetic pass"}
S1_ANSWER = {"found": True, "object_desc": "synthetic", "coarse_box_100": [40, 40, 62, 64], "confidence": "high",
             "reason": "synthetic"}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stage_answer(prompt: str) -> dict:
    if "Round 2" in prompt:
        return R2_ANSWER
    if "Stage 1" in prompt:
        return S1_ANSWER
    return R1_ANSWER


def make_image(path: Path, size=(640, 480), obj=(200, 150, 300, 240), color=(220, 60, 40)):
    im = Image.new("RGB", size, (96, 110, 120))
    ImageDraw.Draw(im).rectangle(obj, fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=95)


def rect_shape(label, b, **extra):
    x1, y1, x2, y2 = b
    shp = {"label": label, "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], "group_id": None,
           "description": "", "shape_type": "rectangle", "flags": {}}
    shp.update(extra)
    return shp


def write_sidecar(img_path: Path, shapes: list[dict], size=(640, 480)):
    doc = {"version": "2.4.4", "flags": {}, "shapes": shapes, "imagePath": img_path.name, "imageData": None,
           "imageHeight": size[1], "imageWidth": size[0]}
    img_path.with_suffix(".json").write_text(json.dumps(doc, indent=2), encoding="utf-8")


def build_dataset(root: Path) -> dict:
    """5 images covering refine / protected keyframe / P0 / out-of-bounds / zero-box via tasks CSV."""
    d = root / "frames"
    make_image(d / "a_loose.jpg", obj=(200, 150, 300, 240))
    write_sidecar(d / "a_loose.jpg", [rect_shape("car", [180, 130, 330, 265])])
    make_image(d / "b_keyframe.jpg", obj=(100, 100, 220, 200))
    write_sidecar(d / "b_keyframe.jpg", [rect_shape("car", [100, 100, 220, 200], flags={"aqe_skip": True}),
                                         rect_shape("car", [400, 300, 470, 360]),
                                         {"label": "lane", "points": [[0, 0], [10, 10], [0, 20]], "shape_type": "polygon",
                                          "flags": {}, "group_id": None, "description": ""}])
    make_image(d / "c_invalid.jpg")
    write_sidecar(d / "c_invalid.jpg", [rect_shape("car", [250, 150, 250, 240])])
    make_image(d / "d_oob.jpg", obj=(560, 300, 640, 400))
    write_sidecar(d / "d_oob.jpg", [rect_shape("car", [560, 290, 660, 410])])
    make_image(d / "e_zero.jpg", obj=(260, 200, 380, 300), color=(40, 200, 60))
    tasks = root / "tasks.csv"
    tasks.write_text("image,label\ne_zero.jpg,truck\n", encoding="utf-8")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir()}
    return {"frames": d, "tasks": tasks, "hashes": hashes}


class FakeVLMServer:
    """Fake Gemini / OpenAI-compatible / Ollama endpoints with delay, failure injection and concurrency stats."""

    def __init__(self, delay: float = 0.0, fail_first: int = 0, fail_status: int = 429):
        self.delay = delay
        self.fail_first = fail_first
        self.fail_status = fail_status
        self.lock = threading.Lock()
        self.inflight = 0
        self.max_inflight = 0
        self.calls = 0
        self.failures_sent = 0
        self.errors: list[str] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                return

            def _send(self, status, obj, headers=None):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
                with outer.lock:
                    outer.calls += 1
                    outer.inflight += 1
                    outer.max_inflight = max(outer.max_inflight, outer.inflight)
                    fail = outer.failures_sent < outer.fail_first
                    if fail:
                        outer.failures_sent += 1
                try:
                    time.sleep(outer.delay)
                    if fail:
                        self._send(outer.fail_status, {"error": f"injected failure, key echo {TEST_KEY}"},
                                   {"Retry-After": "0"})
                        return
                    if self.path.startswith("/v1beta/models/") and self.path.endswith(":generateContent"):
                        if self.headers.get("x-goog-api-key") != TEST_KEY or "key=" in self.path:
                            outer.errors.append("gemini auth")
                        parts = body["contents"][0]["parts"]
                        img = base64.b64decode(parts[1]["inline_data"]["data"])
                        if not img.startswith(b"\xff\xd8"):
                            outer.errors.append("gemini image")
                        ans = stage_answer(parts[0]["text"])
                        self._send(200, {"candidates": [{"content": {"parts": [{"text": json.dumps(ans)}]}}],
                                         "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 50}})
                    elif self.path == "/v1/chat/completions":
                        if self.headers.get("Authorization") != f"Bearer {TEST_KEY}":
                            outer.errors.append("openai auth")
                        content = body["messages"][0]["content"]
                        if not content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"):
                            outer.errors.append("openai image")
                        if body.get("response_format", {}).get("type") != "json_object":
                            outer.errors.append("openai json mode")
                        ans = stage_answer(content[0]["text"])
                        self._send(200, {"choices": [{"message": {"content": "```json\n" + json.dumps(ans) + "\n```"}}],
                                         "usage": {"prompt_tokens": 900, "completion_tokens": 40}})
                    elif self.path == "/api/chat":
                        msg = body["messages"][0]
                        if not base64.b64decode(msg["images"][0]).startswith(b"\xff\xd8") or body.get("format") != "json":
                            outer.errors.append("ollama payload")
                        self._send(200, {"message": {"content": json.dumps(stage_answer(msg["content"]))},
                                         "prompt_eval_count": 800, "eval_count": 30})
                    else:
                        self._send(404, {"error": "unknown path"})
                finally:
                    with outer.lock:
                        outer.inflight -= 1

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
