"""Provider wire formats, retries, secret redaction, rate limiting and real thread-pool concurrency.

All HTTP traffic goes to a local fake server; no external API is contacted and no real key is used.
"""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from v5_test_helpers import TEST_KEY, FakeVLMServer, build_dataset, make_image, rect_shape, write_sidecar

from aqe_pipeline import providers as pv
from aqe_pipeline.engine import Pipeline, RunConfig
from aqe_pipeline.triage import TriageConfig

JPEG = b"\xff\xd8\xff\xe0" + b"0" * 64


class TestProviderWireFormats(unittest.TestCase):
    def test_gemini_openai_ollama_roundtrip(self):
        with FakeVLMServer() as srv:
            gem = pv.GeminiProvider("gemini-test", TEST_KEY, base_url=srv.base, timeout=5)
            oai = pv.OpenAICompatProvider("gpt-test", TEST_KEY, base_url=f"{srv.base}/v1", timeout=5)
            oll = pv.OllamaProvider("qwen-test", host=srv.base, timeout=5)
            r1 = gem.complete("Round 1 prompt", JPEG, stage="R1")
            r2 = oai.complete("Round 2 prompt", JPEG, stage="R2")
            r3 = oll.complete("Stage 1 prompt", JPEG, stage="S1")
        self.assertEqual(srv.errors, [])
        self.assertIn('"refine"', r1.text)
        self.assertEqual(r1.usage, {"input_tokens": 1000, "output_tokens": 50})
        self.assertIn('"pass"', r2.text)
        self.assertEqual(r2.usage["input_tokens"], 900)
        self.assertIn('"found": true', r3.text)
        self.assertEqual(r3.usage["output_tokens"], 30)

    def test_retry_on_429_then_success_and_secret_redaction(self):
        with FakeVLMServer(fail_first=2, fail_status=429) as srv:
            oai = pv.OpenAICompatProvider("gpt-test", TEST_KEY, base_url=f"{srv.base}/v1", timeout=5)
            res = pv.call_with_retries(oai, "Round 1", JPEG, "R1", max_attempts=4, base_delay=0.01, sleep=lambda s: None)
            self.assertEqual(res.attempts, 3)
            self.assertEqual(srv.calls, 3)
        with FakeVLMServer(fail_first=5, fail_status=400) as srv:
            oai = pv.OpenAICompatProvider("gpt-test", TEST_KEY, base_url=f"{srv.base}/v1", timeout=5)
            with self.assertRaises(pv.ProviderError) as ctx:
                pv.call_with_retries(oai, "Round 1", JPEG, "R1", max_attempts=4, base_delay=0.01, sleep=lambda s: None)
            self.assertEqual(srv.calls, 1, "400 must not be retried")
            self.assertNotIn(TEST_KEY, str(ctx.exception))
            self.assertIn("[REDACTED]", str(ctx.exception))

    def test_rate_limiter_spacing(self):
        lim = pv.RateLimiter(rpm=600)  # 0.1 s between starts
        t0 = time.perf_counter()
        for _ in range(5):
            lim.acquire()
        self.assertGreaterEqual(time.perf_counter() - t0, 0.38)

    def test_missing_key_is_usage_error(self):
        with self.assertRaises(pv.ProviderError):
            pv.GeminiProvider("gemini-test", "")

    def test_ollama_think_switch_payload_and_cache_id(self):
        sent = []

        def fake_post(url, payload, headers, timeout, secrets):
            sent.append(payload)
            return {"message": {"content": "{}"}, "prompt_eval_count": 1, "eval_count": 1}

        with mock.patch.object(pv, "http_post_json", fake_post):
            with mock.patch.dict(os.environ, {"OLLAMA_THINK": ""}):
                default = pv.make_provider("ollama", "m")
            with mock.patch.dict(os.environ, {"OLLAMA_THINK": "off"}):
                off = pv.make_provider("ollama", "m")
            default.complete("p", JPEG)
            off.complete("p", JPEG)
        self.assertNotIn("think", sent[0], "unset switch must keep the server default")
        self.assertIs(sent[1]["think"], False)
        self.assertEqual(default.cache_id, "ollama:m", "default cache key must not change")
        self.assertEqual(off.cache_id, "ollama:m:think=off")
        with mock.patch.dict(os.environ, {"OLLAMA_THINK": "maybe"}):
            with self.assertRaises(pv.ProviderError):
                pv.make_provider("ollama", "m")


class TestConcurrentPipelineOverHTTP(unittest.TestCase):
    def test_thread_pool_runs_calls_in_parallel_and_finishes_pipeline(self):
        with tempfile.TemporaryDirectory() as td, FakeVLMServer(delay=0.25) as srv:
            frames = Path(td) / "frames"
            for i in range(8):
                p = frames / f"img_{i:02d}.jpg"
                make_image(p, obj=(200 + i, 150, 300 + i, 240))
                write_sidecar(p, [rect_shape("car", [180 + i, 130, 330 + i, 265])])
            cfg = RunConfig(workdir=Path(td) / "run", inputs=[str(frames)], workers=4,
                            triage=TriageConfig(audit_rate=0.0))
            prov = pv.OpenAICompatProvider("gpt-test", TEST_KEY, base_url=f"{srv.base}/v1", timeout=10)
            pipe = Pipeline(cfg, prov, log=lambda *a: None)
            pipe.ingest()
            t0 = time.perf_counter()
            out = pipe.advance()
            elapsed = time.perf_counter() - t0
            pipe.finalize()
            states = [r[0] for r in pipe.conn.execute("SELECT state FROM boxes").fetchall()]
            calls_first = srv.calls
            # rerun: everything is cached -> no new HTTP calls
            with Pipeline(cfg, prov, log=lambda *a: None) as again:
                again.advance()
            pipe.conn.close()
        self.assertEqual(srv.errors, [])
        self.assertEqual(out["errors"], [])
        self.assertEqual(states, ["final"] * 8)
        self.assertEqual(calls_first, 16)  # 8 x (R1 + R2)
        self.assertEqual(srv.calls, 16, "cached rerun must not call the API again")
        self.assertGreaterEqual(srv.max_inflight, 3)
        self.assertLess(elapsed, 16 * 0.25 * 0.6, "4 workers should beat sequential time clearly")

    def test_gemini_provider_end_to_end_on_fixture(self):
        with tempfile.TemporaryDirectory() as td, FakeVLMServer() as srv:
            ds = build_dataset(Path(td))
            cfg = RunConfig(workdir=Path(td) / "run", inputs=[str(ds["frames"])], tasks_csv=str(ds["tasks"]),
                            workers=3, triage=TriageConfig(audit_rate=0.0))
            pipe = Pipeline(cfg, pv.GeminiProvider("gemini-test", TEST_KEY, base_url=srv.base, timeout=10),
                            log=lambda *a: None)
            pipe.ingest()
            out = pipe.advance()
            pipe.finalize()
            n_final = pipe.conn.execute("SELECT COUNT(*) FROM boxes WHERE state='final'").fetchone()[0]
            n_total = pipe.conn.execute("SELECT COUNT(*) FROM boxes").fetchone()[0]
            pipe.conn.close()
        self.assertEqual(out["errors"], [])
        self.assertEqual(n_final, n_total)
        self.assertEqual(srv.errors, [])


if __name__ == "__main__":
    unittest.main()
