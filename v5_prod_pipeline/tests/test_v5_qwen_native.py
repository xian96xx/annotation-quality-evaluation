"""--protocol qwen_native: parity with the v8 Track D scripts (prompts and views), the 0..1000 box check, the D1
keep-good-box guardrail, <think> stripping, the openai payload (reasoning_effort, loopback without proxy), the
local-client queue and the CLI usage rules. No model and no GPU: answers come from a scripted provider or a fake
OpenAI-compatible server on 127.0.0.1."""

import io
import json
import os
import re
import sqlite3
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

from v5_test_helpers import REPO_ROOT, V5_ROOT, load_module, make_image, rect_shape, write_sidecar

from aqe_pipeline import geometry as geo
from aqe_pipeline import native
from aqe_pipeline import providers as pv
from aqe_pipeline import render
from aqe_pipeline.engine import Pipeline, RunConfig
from aqe_pipeline.triage import TriageConfig

V8_SCRIPTS = REPO_ROOT / "v8_local_vlm" / "scripts"
W, H = 640, 480
LOOSE_ORIG, LOOSE_OBJ = [180, 130, 330, 265], [200, 150, 300, 240]
NEAR_ORIG, NEAR_OBJ = [199, 149, 302, 242], [200, 150, 300, 240]
ZERO_OBJ, ZERO_S1 = [260, 200, 380, 300], [258.0, 198.0, 382.0, 302.0]


def to_1000_in_crop(box, ref):
    crop = geo.compute_square_crop(ref, W, H)
    return [round(v * 10.0, 1) for v in geo.bbox_px_to_100(box, crop)]


def native_dataset(root: Path) -> dict:
    d = root / "frames"
    make_image(d / "a_loose.jpg", obj=tuple(LOOSE_OBJ))
    write_sidecar(d / "a_loose.jpg", [rect_shape("car", LOOSE_ORIG)])
    make_image(d / "k_near.jpg", obj=tuple(NEAR_OBJ))
    write_sidecar(d / "k_near.jpg", [rect_shape("car", NEAR_ORIG)])
    make_image(d / "z_zero.jpg", obj=tuple(ZERO_OBJ), color=(40, 200, 60))
    tasks = root / "tasks.csv"
    tasks.write_text("image,label\nz_zero.jpg,truck\n", encoding="utf-8")
    return {"frames": d, "tasks": tasks}


def scripted_answers() -> dict:
    """candidate-in-prompt -> answer text. The loose box answer hides a decoy JSON in a <think> block."""
    s1_1000 = [ZERO_S1[0] / W * 1000, ZERO_S1[1] / H * 1000, ZERO_S1[2] / W * 1000, ZERO_S1[3] / H * 1000]
    loose = {"action": "refine", "bbox_2d": to_1000_in_crop(LOOSE_OBJ, LOOSE_ORIG), "confidence": "high", "reason": "t"}
    return {
        str(native.candidate_1000(LOOSE_ORIG, geo.compute_square_crop(LOOSE_ORIG, W, H))):
            "<think>decoy {\"action\": \"keep\"} more</think>\n" + json.dumps(loose),
        str(native.candidate_1000(NEAR_ORIG, geo.compute_square_crop(NEAR_ORIG, W, H))):
            json.dumps({"action": "refine", "bbox_2d": to_1000_in_crop(NEAR_OBJ, NEAR_ORIG), "confidence": "high", "reason": "t"}),
        str(native.candidate_1000(ZERO_S1, geo.compute_square_crop(ZERO_S1, W, H))):
            json.dumps({"action": "refine", "bbox_2d": to_1000_in_crop(ZERO_OBJ, ZERO_S1), "confidence": "medium", "reason": "t"}),
        "S1": json.dumps({"found": True, "bbox_2d": s1_1000, "confidence": "high", "reason": "t"}),
    }


def answer_for(prompt: str, answers: dict) -> str:
    if "full-frame image" in prompt:
        return answers["S1"]
    m = re.search(r"\[x1, y1, x2, y2\]: (\[[^\]]*\])", prompt)
    return answers[m.group(1)]


class ScriptedNative(pv.BaseProvider):
    name = "scripted"

    def __init__(self):
        super().__init__("scripted-v1")
        self.answers = scripted_answers()
        self.prompts: list[tuple[str, str]] = []

    def complete(self, prompt, image_bytes, stage="", mime="image/jpeg"):
        self.prompts.append((stage, prompt))
        return pv.ProviderResult(text=answer_for(prompt, self.answers))


class TestParityWithTrackD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m06 = load_module(V8_SCRIPTS / "06_run_basalt_native_r1.py", "v8_06_for_v5_native")
        cls.m07 = load_module(V8_SCRIPTS / "07_run_track_d_zerobox.py", "v8_07_for_v5_native")

    def test_prompts_are_verbatim(self):
        for label, cand in (("car", [12, 40, 980, 1000]), ("drone", [400, 410, 600, 590])):
            self.assertEqual(native.build_r1_prompt(label, cand), self.m06.build_native_prompt(label, cand))
            self.assertEqual(native.build_s1_prompt(label), self.m07.build_s1_prompt(label))

    def test_views_are_pixel_identical(self):
        im = Image.new("RGB", (W, H), (96, 110, 120))
        im.paste((220, 60, 40), (200, 150, 300, 240))
        for box in (LOOSE_ORIG, [5, 5, 60, 40], [600, 400, 639, 479]):
            crop = geo.compute_square_crop(box, W, H)
            self.assertEqual(render.render_native_crop(im, crop, box).tobytes(),
                             self.m06.render_single_crop(im, crop, box).tobytes())
        for size in ((W, H), (1920, 960), (300, 900)):
            big = im.resize(size)
            buf = io.BytesIO()
            render.render_native_fullframe(big).save(buf, format="JPEG", quality=92)
            self.assertEqual(buf.getvalue(), self.m07._encode_fullframe_jpeg(big))

    def test_candidate_rounding_matches_06(self):
        crop = geo.compute_square_crop(LOOSE_ORIG, W, H)
        want = [int(round(v * 10.0)) for v in geo.bbox_px_to_100(LOOSE_ORIG, crop)]
        self.assertEqual(native.candidate_1000(LOOSE_ORIG, crop), want)


class TestBox1000(unittest.TestCase):
    def test_validate_box_1000(self):
        self.assertEqual(geo.validate_box_1000([0, 10, 1000, 990]), [0.0, 1.0, 100.0, 99.0])
        self.assertEqual(geo.validate_box_1000(["5", 6, 7.5, 8]), [0.5, 0.6, 0.75, 0.8])
        for bad in (None, [1, 2, 3], [10, 10, 5, 20], [0, 0, 1001, 10], [-1, 0, 5, 5], [True, 0, 5, 5],
                    [0, 0, float("nan"), 5], ["a", 0, 5, 5], "1,2,3,4"):
            self.assertIsNone(geo.validate_box_1000(bad), bad)

    def test_strip_think(self):
        self.assertEqual(native.strip_think("<THINK>x\n{y}</think> {\"a\": 1}"), "{\"a\": 1}")
        self.assertEqual(native.strip_think(None), "")

    def test_guardrail_and_fallbacks(self):
        crop = geo.compute_square_crop(NEAR_ORIG, W, H)
        near = {"action": "refine", "bbox_2d": to_1000_in_crop(NEAR_OBJ, NEAR_ORIG)}
        act, box, note = native.interpret_r1(near, "", crop, W, H, NEAR_ORIG, 0.80, True)
        self.assertEqual((act, box), ("keep", NEAR_ORIG))
        self.assertTrue(note.startswith("ok(guardrail_keep:iou="), note)
        act, box, note = native.interpret_r1(near, "", crop, W, H, NEAR_ORIG, 0.0, True)  # guardrail off
        self.assertEqual((act, note), ("refine", "ok"))
        self.assertGreater(geo.box_iou(box, NEAR_OBJ), 0.98)
        act, box, note = native.interpret_r1(near, "", crop, W, H, NEAR_ORIG, 0.80, False)  # zero-box R1: no guardrail
        self.assertEqual(act, "refine")
        self.assertEqual(native.interpret_r1({"action": "refine", "bbox_2d": [5, 5, 1, 1]}, "", crop, W, H, NEAR_ORIG, 0.8, True),
                         ("refine", NEAR_ORIG, "guardrail_fallback:invalid_bbox_2d"))
        self.assertEqual(native.interpret_r1({"action": "move"}, "", crop, W, H, NEAR_ORIG, 0.8, True)[2],
                         "parse_error(invalid action 'move')")
        self.assertEqual(native.interpret_r1(None, "boom", crop, W, H, NEAR_ORIG, 0.8, True)[2], "parse_error(boom)")
        self.assertEqual(native.interpret_s1({"found": True, "bbox_2d": [0, 0, 500, 1000]}, W, H), (True, [0.0, 0.0, 320.0, 480.0], "ok"))
        self.assertEqual(native.interpret_s1({"found": False, "bbox_2d": None}, W, H), (False, None, "abstained(not_found)"))
        self.assertEqual(native.interpret_s1({"found": True, "bbox_2d": None}, W, H)[2], "guardrail_fallback:invalid_bbox_2d")

    def test_import_schema(self):
        self.assertIsNone(native.validate_answer("S1", {"found": False, "bbox_2d": None}))
        self.assertIsNone(native.validate_answer("R1", {"action": "keep", "bbox_2d": None}))
        self.assertIn("bbox_2d", native.validate_answer("R1", {"action": "refine", "bbox_2d": [0, 0, 2000, 5]}))
        self.assertIn("not part", native.validate_answer("R2", {"action": "pass"}))


class TestNativeEngine(unittest.TestCase):
    def run_native(self, td, guardrail=None):
        ds = native_dataset(Path(td))
        cfg = RunConfig(workdir=Path(td) / "run", inputs=[str(ds["frames"])], tasks_csv=str(ds["tasks"]), workers=1,
                        triage=TriageConfig(audit_rate=0.0), protocol="qwen_native", keep_guardrail_iou=guardrail)
        prov = ScriptedNative()
        with Pipeline(cfg, prov, log=lambda *a: None) as pipe:
            pipe.ingest()
            out = pipe.advance()
            pipe.finalize()
            rows = {r["box_id"].split("/")[-1]: dict(r) for r in pipe.conn.execute("SELECT * FROM boxes")}
        return out, rows, prov

    def test_refine_guardrail_zero_box_and_no_r2(self):
        with tempfile.TemporaryDirectory() as td:
            out, rows, prov = self.run_native(td)
            views = sorted(p.relative_to(Path(td) / "run").as_posix() for p in (Path(td) / "run" / "views_native").rglob("*.jpg"))
        self.assertEqual(out["errors"], [])
        self.assertEqual(sorted(s for s, _ in prov.prompts), ["R1", "R1", "R1", "S1"])  # no R2 round
        a, k, z = rows["a_loose.jpg#0"], rows["k_near.jpg#0"], rows["z_zero.jpg#zb:truck"]
        self.assertEqual((a["r1_action"], a["guardrail_note"]), ("refine", "ok"))         # <think> decoy ignored
        self.assertGreater(geo.box_iou(json.loads(a["final_bbox_json"]), LOOSE_OBJ), 0.98)
        self.assertEqual(k["r1_action"], "keep")                                           # D1 guardrail
        self.assertEqual(json.loads(k["final_bbox_json"]), NEAR_ORIG)
        self.assertIn("guardrail_keep", k["guardrail_note"])
        self.assertEqual(json.loads(z["s1_bbox_json"]), ZERO_S1)
        self.assertEqual(z["r1_action"], "refine")                                         # no guardrail on zero-box
        self.assertGreater(geo.box_iou(json.loads(z["final_bbox_json"]), ZERO_OBJ), 0.98)
        for r in (a, k, z):
            self.assertEqual((r["state"], r["r2_action"]), ("final", "skipped(native)"))
            self.assertNotIn("guardrail_fallback", r["review_reasons_json"])
        self.assertEqual(len(views), 4)
        self.assertTrue(all(v.startswith("views_native/") for v in views))

    def test_guardrail_off(self):
        with tempfile.TemporaryDirectory() as td:
            _, rows, _ = self.run_native(td, guardrail=0.0)
        k = rows["k_near.jpg#0"]
        self.assertEqual((k["r1_action"], k["guardrail_note"]), ("refine", "ok"))
        self.assertGreater(geo.box_iou(json.loads(k["final_bbox_json"]), NEAR_OBJ), 0.98)

    def test_mock_native_answers_keep_and_abstain(self):
        with tempfile.TemporaryDirectory() as td:
            ds = native_dataset(Path(td))
            cfg = RunConfig(workdir=Path(td) / "run", inputs=[str(ds["frames"])], tasks_csv=str(ds["tasks"]),
                            triage=TriageConfig(audit_rate=0.0), protocol="qwen_native")
            with Pipeline(cfg, pv.MockProvider(), log=lambda *a: None) as pipe:
                pipe.ingest()
                pipe.advance()
                rows = {r["box_id"].split("/")[-1]: dict(r) for r in pipe.conn.execute("SELECT * FROM boxes")}
        self.assertEqual(rows["a_loose.jpg#0"]["guardrail_note"], "ok(keep)")
        self.assertEqual(rows["z_zero.jpg#zb:truck"]["guardrail_note"], "abstained(not_found)")


class RecordingOpenAI:
    """Fake OpenAI-compatible /v1/chat/completions on 127.0.0.1 that records request bodies."""

    def __init__(self):
        self.bodies: list[dict] = []
        self.answers = scripted_answers()
        outer = self

        class Hd(BaseHTTPRequestHandler):
            def log_message(self, *a):
                return

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
                outer.bodies.append(body)
                text = answer_for(body["messages"][0]["content"][0]["text"], outer.answers)
                raw = json.dumps({"choices": [{"message": {"content": text}}], "usage": {}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Hd)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


class EnvPatch:
    def __init__(self, **kv):
        self.kv = kv

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kv}
        for k, v in self.kv.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def __exit__(self, *exc):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


DEAD_PROXY = {k: "http://127.0.0.1:9" for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                                                "ALL_PROXY", "all_proxy")}
NO_NO_PROXY = {"NO_PROXY": None, "no_proxy": None}


class TestOpenAIPayloadAndLoopback(unittest.TestCase):
    def test_loopback_detection(self):
        for u in ("http://127.0.0.1:8080/v1", "http://localhost/v1", "http://[::1]:8080/v1", "http://LOCALHOST:1"):
            self.assertTrue(pv.is_loopback_url(u), u)
        for u in ("https://api.openai.com/v1", "http://127.0.0.2/v1", "http://10.0.0.1/", "not a url"):
            self.assertFalse(pv.is_loopback_url(u), u)

    def test_loopback_call_ignores_a_system_proxy(self):
        with RecordingOpenAI() as srv, EnvPatch(**DEAD_PROXY, **NO_NO_PROXY):
            prov = pv.OpenAICompatProvider("qwen4-35b-a3b", "", srv.base, timeout=10, json_mode=False,
                                           reasoning_effort="none", max_tokens=1024)
            prompt = native.build_s1_prompt("drone")
            res = prov.complete(prompt, b"\xff\xd8jpeg", stage="S1")
        self.assertEqual(json.loads(res.text)["found"], True)
        body = srv.bodies[0]
        self.assertEqual((body["reasoning_effort"], body["max_tokens"]), ("none", 1024))
        self.assertNotIn("response_format", body)
        self.assertEqual(prov.cache_id, "openai:qwen4-35b-a3b:re=none")
        self.assertEqual(pv.OpenAICompatProvider("m", "k").cache_id, "openai:m")  # unchanged without the option

    def test_make_provider_reads_the_env_or_the_argument(self):
        with EnvPatch(OPENAI_REASONING_EFFORT="low", OPENAI_API_KEY="k"):
            self.assertEqual(pv.make_provider("openai", "m").reasoning_effort, "low")
            self.assertEqual(pv.make_provider("openai", "m", reasoning_effort="none").reasoning_effort, "none")
        with EnvPatch(OPENAI_REASONING_EFFORT=None, OPENAI_API_KEY="k"):
            self.assertIsNone(pv.make_provider("openai", "m").reasoning_effort)


class TestCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.aqe = load_module(V5_ROOT / "aqe.py", "aqe_cli_for_native")

    def test_openai_qwen_native_end_to_end(self):
        with tempfile.TemporaryDirectory() as td, RecordingOpenAI() as srv, \
                EnvPatch(OPENAI_BASE_URL=srv.base, OPENAI_API_KEY="not-needed", OPENAI_REASONING_EFFORT=None,
                         OPENAI_JSON_MODE=None, **DEAD_PROXY, **NO_NO_PROXY):
            ds = native_dataset(Path(td))
            wd = Path(td) / "run"
            rc = self.aqe.main(["run", "--input", str(ds["frames"]), "--tasks", str(ds["tasks"]), "--workdir", str(wd),
                                "--provider", "openai", "--model", "qwen4-35b-a3b", "--protocol", "qwen_native",
                                "--audit-rate", "0", "--workers", "1"])
            conn = sqlite3.connect(wd / "run.sqlite")
            cfg = json.loads(conn.execute("SELECT value FROM meta WHERE key = 'config'").fetchone()[0])
            last = json.loads(conn.execute("SELECT value FROM meta WHERE key = 'last_provider'").fetchone()[0])
            k = conn.execute("SELECT final_bbox_json, r1_action FROM boxes WHERE box_id LIKE '%k_near%'").fetchone()
            conn.close()
            # a rerun resumes with the stored protocol and calls nothing new
            n = len(srv.bodies)
            rc2 = self.aqe.main(["run", "--workdir", str(wd), "--provider", "openai", "--model", "qwen4-35b-a3b"])
        self.assertEqual((rc, rc2), (0, 0))
        self.assertEqual(n, 4)
        self.assertEqual(len(srv.bodies), 4)
        self.assertTrue(all(b["reasoning_effort"] == "none" and "response_format" not in b and b["max_tokens"] == 1024
                            for b in srv.bodies))
        self.assertEqual((cfg["protocol"], cfg["keep_guardrail_iou"]), ("qwen_native", None))
        self.assertEqual(last, "openai:qwen4-35b-a3b:re=none:qwen_native:guard=0.80")
        self.assertEqual((json.loads(k[0]), k[1]), (NEAR_ORIG, "keep"))

    def test_local_client_queue_and_import(self):
        with tempfile.TemporaryDirectory() as td:
            ds = native_dataset(Path(td))
            wd = Path(td) / "run"
            base = ["run", "--input", str(ds["frames"]), "--tasks", str(ds["tasks"]), "--workdir", str(wd),
                    "--provider", "local_client", "--protocol", "qwen_native", "--audit-rate", "0"]
            answers = scripted_answers()
            for rnd in (1, 2):  # round 1: two R1 + one S1 ; round 2: the zero-box R1
                self.assertEqual(self.aqe.main(base), 10)
                qdir = wd / "queue" / f"round_{rnd:03d}"
                manifest = json.loads((qdir / "manifest.json").read_text(encoding="utf-8"))
                out = {}
                for alias, m in manifest.items():
                    prompt = (qdir / m["prompt_file"]).read_text(encoding="utf-8")
                    out[alias] = native.strip_think(answer_for(prompt, answers))
                (qdir / "answers.json").write_text(json.dumps(out), encoding="utf-8")
                self.assertEqual(self.aqe.main(["import", "--workdir", str(wd), "--answers", str(qdir / "answers.json")]), 0)
            self.assertEqual(len(manifest), 1)
            self.assertEqual(self.aqe.main(base), 0)
            bad = wd / "bad.json"
            bad.write_text(json.dumps({next(iter(manifest)): {"action": "refine", "bbox_2d": [1, 2, 3]}}), encoding="utf-8")
            self.assertEqual(self.aqe.main(["import", "--workdir", str(wd), "--answers", str(bad)]), 2)

    def test_usage_errors(self):
        with tempfile.TemporaryDirectory() as td:
            ds = native_dataset(Path(td))

            def run(i, *extra):
                return self.aqe.main(["run", "--input", str(ds["frames"]), "--workdir", str(Path(td) / f"w{i}"),
                                      "--provider", "mock", *extra])

            self.assertEqual(run(1, "--protocol", "qwen_native", "--geometry", "sam3", "--sam3-env", td), 2)
            self.assertEqual(run(2, "--keep-guardrail-iou", "0.8"), 2)                 # ruler protocol
            self.assertEqual(run(3, "--protocol", "qwen_native", "--keep-guardrail-iou", "1.5"), 2)
            self.assertEqual(run(4, "--reasoning-effort", "none"), 2)                  # not --provider openai
            self.assertEqual(run(5, "--protocol", "qwen_native", "--sam-env", td), 2)
            self.assertEqual(run(6, "--protocol", "qwen_native", "--audit-rate", "0"), 0)


class TestRulerPromptsUntouched(unittest.TestCase):
    def test_native_runs_never_read_the_ruler_prompts(self):
        prov = ScriptedNative()
        with tempfile.TemporaryDirectory() as td:
            ds = native_dataset(Path(td))
            cfg = RunConfig(workdir=Path(td) / "run", inputs=[str(ds["frames"])], tasks_csv=str(ds["tasks"]),
                            triage=TriageConfig(audit_rate=0.0), protocol="qwen_native")
            with Pipeline(cfg, prov, log=lambda *a: None) as pipe:
                pipe.ingest()
                pipe.advance()
        self.assertTrue(all("## 本次任务" not in p for _, p in prov.prompts))


if __name__ == "__main__":
    unittest.main()
