"""Engine, triage, export and CLI behaviour on synthetic fixtures (no network, no real model)."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from v5_test_helpers import V5_ROOT, build_dataset, load_module, make_image, rect_shape, stage_answer, write_sidecar

from aqe_pipeline import providers as pv
from aqe_pipeline import triage
from aqe_pipeline.engine import Pipeline, RunConfig
from aqe_pipeline.exporter import export_run
from aqe_pipeline.triage import TriageConfig

aqe_cli = load_module(V5_ROOT / "aqe.py", "aqe_cli_for_tests")
QUIET = lambda *a, **k: None  # noqa: E731


class ScriptedProvider(pv.BaseProvider):
    name = "scripted"

    def __init__(self):
        super().__init__("scripted-v1")
        self.calls = 0

    def complete(self, prompt, image_bytes, stage="", mime="image/jpeg"):
        self.calls += 1
        return pv.ProviderResult(text=json.dumps(stage_answer(prompt)))


def by_image(conn):
    rows = conn.execute("SELECT b.*, i.rel_path FROM boxes b JOIN images i ON i.image_id=b.image_id").fetchall()
    return {f"{r['rel_path']}#{r['shape_index'] if r['shape_index'] is not None else r['label']}": dict(r) for r in rows}


class TestPipelineEndToEnd(unittest.TestCase):
    def test_scripted_run_routes_triages_exports_and_resumes(self):
        with tempfile.TemporaryDirectory() as td:
            ds = build_dataset(Path(td))
            cfg = RunConfig(workdir=Path(td) / "run", inputs=[str(ds["frames"])], tasks_csv=str(ds["tasks"]),
                            triage=TriageConfig(audit_rate=0.0))
            prov = ScriptedProvider()
            pipe = Pipeline(cfg, prov, log=QUIET)
            pipe.ingest()
            out = pipe.advance()
            pipe.finalize()
            b = by_image(pipe.conn)
            ex = export_run(pipe.conn, cfg.workdir, cfg.workdir / "export")
            calls = prov.calls
            with Pipeline(cfg, prov, log=QUIET) as again:  # resume: all cached
                again.advance()
            self.assertEqual(prov.calls, calls)
            self.assertEqual(out["errors"], [])
            self.assertEqual(calls, 3 * 2 + 3)  # 3 refine boxes x (R1+R2) + zero-box (S1+R1+R2)

            self.assertEqual(b["a_loose.jpg#0"]["status"], "auto_accepted")
            self.assertEqual(json.loads(b["a_loose.jpg#0"]["final_bbox_json"]), [183.0, 130.8, 327.0, 265.2])
            self.assertEqual(b["b_keyframe.jpg#0"]["route"], "protected")
            self.assertEqual(b["b_keyframe.jpg#1"]["status"], "auto_accepted")
            self.assertEqual(b["c_invalid.jpg#0"]["route"], "p0")
            self.assertIn("p0_invalid_geometry", b["c_invalid.jpg#0"]["review_reasons_json"])
            self.assertIn("out_of_bounds_clamped", b["d_oob.jpg#0"]["review_reasons_json"])
            self.assertEqual(json.loads(b["d_oob.jpg#0"]["work_bbox_json"]), [560.0, 290.0, 640.0, 410.0])
            self.assertEqual(b["e_zero.jpg#truck"]["status"], "auto_accepted")

            # export: 4-point rectangles, tags, protected + polygon untouched, zero-box added
            exp = cfg.workdir / "export"
            self.assertEqual(ex["json_files"], 5)
            a_doc = json.loads((exp / "a_loose.json").read_text(encoding="utf-8"))
            self.assertEqual(a_doc["shapes"][0]["points"], [[183.0, 130.8], [327.0, 130.8], [327.0, 265.2], [183.0, 265.2]])
            self.assertIn("[aqe:auto_accepted]", a_doc["shapes"][0]["description"])
            self.assertEqual(a_doc["imageData"], None)
            self.assertTrue((exp / a_doc["imagePath"]).resolve().samefile(ds["frames"] / "a_loose.jpg"))
            b_src = json.loads((ds["frames"] / "b_keyframe.json").read_text(encoding="utf-8"))
            b_doc = json.loads((exp / "b_keyframe.json").read_text(encoding="utf-8"))
            self.assertEqual(b_doc["shapes"][0], b_src["shapes"][0])
            self.assertEqual(b_doc["shapes"][2], b_src["shapes"][2])
            c_doc = json.loads((exp / "c_invalid.json").read_text(encoding="utf-8"))
            self.assertIn("aqe:p0_invalid_geometry", c_doc["shapes"][0]["description"])
            e_doc = json.loads((exp / "e_zero.json").read_text(encoding="utf-8"))
            self.assertEqual([s["label"] for s in e_doc["shapes"]], ["truck"])
            queue = (exp / "review_queue.csv").read_text(encoding="utf-8-sig")
            self.assertIn("c_invalid.jpg", queue)
            self.assertIn("d_oob.jpg", queue)

            # originals untouched, nothing written into the input folder
            now = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ds["frames"].iterdir()}
            self.assertEqual(now, ds["hashes"])
            with self.assertRaises(ValueError):
                export_run(pipe.conn, cfg.workdir, ds["frames"])
            pipe.conn.close()

    def test_local_client_queue_cycle_through_cli(self):
        with tempfile.TemporaryDirectory() as td:
            ds = build_dataset(Path(td))
            wd = Path(td) / "run_lc"
            base = ["run", "--workdir", str(wd), "--provider", "local_client"]
            rc = aqe_cli.main(base + ["--input", str(ds["frames"]), "--tasks", str(ds["tasks"]), "--audit-rate", "0"])
            rounds = []
            while rc == aqe_cli.EXIT_WAITING:
                qdir = sorted((wd / "queue").iterdir())[-1]
                manifest = json.loads((qdir / "manifest.json").read_text(encoding="utf-8"))
                rounds.append(sorted(v["stage"] for v in manifest.values()))
                for alias, item in manifest.items():
                    self.assertEqual(set(item), {"image", "stage", "target_class", "prompt_file"})
                    self.assertTrue((qdir / item["image"]).is_file())
                    self.assertTrue((qdir / item["prompt_file"]).is_file())
                stage_prompt = {"R1": "Round 1", "R2": "Round 2", "S1": "Stage 1"}
                answers = {a: stage_answer(stage_prompt[m["stage"]]) for a, m in manifest.items()}
                (qdir / "answers.json").write_text(json.dumps(answers), encoding="utf-8")
                self.assertEqual(aqe_cli.main(["import", "--workdir", str(wd), "--answers", str(qdir / "answers.json")]), 0)
                rc = aqe_cli.main(base)
                self.assertLess(len(rounds), 6)
            self.assertEqual(rc, aqe_cli.EXIT_DONE)
            self.assertEqual(rounds, [["R1", "R1", "R1", "S1"], ["R1", "R2", "R2", "R2"], ["R2"]])
            stats = json.loads((wd / "report" / "stats.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["boxes_by_state"], {"final": 6})
            self.assertEqual(stats["needs_review"], 2)
            self.assertTrue((wd / "export" / "e_zero.json").is_file())

    def test_import_rejects_invalid_answers(self):
        with tempfile.TemporaryDirectory() as td:
            ds = build_dataset(Path(td))
            wd = Path(td) / "run_bad"
            rc = aqe_cli.main(["run", "--workdir", str(wd), "--provider", "local_client", "--input", str(ds["frames"])])
            self.assertEqual(rc, aqe_cli.EXIT_WAITING)
            qdir = sorted((wd / "queue").iterdir())[-1]
            alias = next(iter(json.loads((qdir / "manifest.json").read_text(encoding="utf-8"))))
            bad = qdir / "answers.json"
            bad.write_text(json.dumps({alias: {"action": "refine", "refined_box_100": [80, 10, 20, 50]}}), encoding="utf-8")
            self.assertEqual(aqe_cli.main(["import", "--workdir", str(wd), "--answers", str(bad)]), aqe_cli.EXIT_USAGE)


class TestTriageSignals(unittest.TestCase):
    def _box(self, bid, image="img1", label="car", mode="refine", route="vlm", ref=None, final=None, **kw):
        d = {"box_id": bid, "image_id": image, "label": label, "mode": mode, "route": route, "l1_flags": [],
             "guardrail_note": "ok", "orig_bbox": ref, "ref_bbox": ref, "final_bbox": final, "r1_bbox": final,
             "r2_action": "pass", "s1_confidence": "", "r1_confidence": "high", "r2_confidence": "high",
             "track_key": "", "frame_index": None, "img_width": 640, "img_height": 480}
        d.update(kw)
        return d

    def test_crowded_instance_jump_and_duplicates_are_flagged(self):
        cfg = TriageConfig(audit_rate=0.0)
        jumped = self._box("a", ref=[100, 100, 200, 200], final=[300, 100, 400, 200])
        neighbour = self._box("n", route="protected", ref=[305, 100, 400, 200], final=[305, 100, 400, 200])
        dup1 = self._box("d1", image="img2", ref=[10, 10, 110, 110], final=[50, 50, 150, 150])
        dup2 = self._box("d2", image="img2", ref=[60, 60, 160, 160], final=[52, 50, 150, 152])
        res = triage.triage_all([jumped, neighbour, dup1, dup2], cfg)
        self.assertIn("matches_other_instance", res["a"][1])
        self.assertIn("center_left_reference", res["a"][1])
        self.assertEqual(res["n"], (0, [], "protected"))
        self.assertIn("duplicate_of_other_box", res["d1"][1])
        self.assertIn("duplicate_of_other_box", res["d2"][1])

    def test_temporal_tiny_lowconf_and_audit(self):
        cfg = TriageConfig(audit_rate=0.0)
        track = [self._box(f"t{i}", image=f"f{i}", ref=b, final=b, track_key="seq|drone", frame_index=i)
                 for i, b in enumerate([[100, 100, 160, 150], [104, 100, 164, 150], [420, 100, 480, 150], [108, 100, 168, 150]])]
        tiny = self._box("tiny", image="x", ref=[10, 10, 40, 30], final=[12, 11, 38, 29])
        low = self._box("low", image="y", ref=[10, 10, 140, 130], final=[12, 12, 138, 128], r1_confidence="low")
        res = triage.triage_all(track + [tiny, low], cfg)
        self.assertEqual([res[f"t{i}"][0] for i in range(4)], [0, 0, 1, 1])
        self.assertIn("temporal_jump", res["t2"][1])
        self.assertIn("tiny_target", res["tiny"][1])
        self.assertIn("low_confidence", res["low"][1])
        self.assertTrue(triage.audit_pick("abc", 1, 1.0))
        self.assertFalse(triage.audit_pick("abc", 1, 0.0))
        self.assertEqual(triage.audit_pick("abc", 7, 0.5), triage.audit_pick("abc", 7, 0.5))


class TestSequenceModeAndWarmCache(unittest.TestCase):
    def test_temporal_rules_only_apply_to_declared_sequences(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "frames"
            for i, x in enumerate([100, 104, 420, 108]):  # frame 2 jumps away and back
                p = d / f"f{i:03d}.jpg"
                make_image(p, obj=(x, 150, x + 60, 200))
                write_sidecar(p, [rect_shape("drone", [x - 5, 145, x + 65, 205])])
            for seq, expected in ((False, 0), (True, 2)):
                cfg = RunConfig(workdir=Path(td) / f"run_{seq}", inputs=[str(d)], sequence=seq,
                                triage=TriageConfig(audit_rate=0.0))
                with Pipeline(cfg, ScriptedProvider(), log=QUIET) as p:
                    p.ingest()
                    p.advance()
                    p.finalize()
                    n = sum("temporal_jump" in r[0] for r in p.conn.execute("SELECT review_reasons_json FROM boxes"))
                self.assertEqual(n, expected, msg=f"sequence={seq}")

    def test_warm_cache_reuses_answers_without_model_calls(self):
        with tempfile.TemporaryDirectory() as td:
            ds = build_dataset(Path(td))
            kw = dict(inputs=[str(ds["frames"])], tasks_csv=str(ds["tasks"]), triage=TriageConfig(audit_rate=0.0))
            cfg_a = RunConfig(workdir=Path(td) / "a", **kw)
            with Pipeline(cfg_a, ScriptedProvider(), log=QUIET) as p:
                p.ingest()
                p.advance()
                p.finalize()
                finals_a = sorted(r[0] for r in p.conn.execute("SELECT final_bbox_json FROM boxes"))

            class Boom(ScriptedProvider):
                def complete(self, *a, **k):
                    raise AssertionError("cached run must not call the model")

            cfg_b = RunConfig(workdir=Path(td) / "b", **kw)
            with Pipeline(cfg_b, Boom(), log=QUIET) as p:
                self.assertEqual(p.warm_cache_from(cfg_a.db_path), 9)
                p.ingest()
                out = p.advance()
                p.finalize()
                finals_b = sorted(r[0] for r in p.conn.execute("SELECT final_bbox_json FROM boxes"))
        self.assertEqual(out["errors"], [])
        self.assertEqual(finals_a, finals_b)


class TestVideoInput(unittest.TestCase):
    def test_video_frames_are_sampled_and_zero_boxed(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("OpenCV not installed (video input then needs ffmpeg)")
        with tempfile.TemporaryDirectory() as td:
            vid = Path(td) / "clip.mp4"
            wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
            for i in range(30):
                fr = np.full((120, 160, 3), 90, np.uint8)
                cv2.rectangle(fr, (20 + 2 * i, 40), (60 + 2 * i, 80), (0, 0, 255), -1)
                wr.write(fr)
            wr.release()
            cfg = RunConfig(workdir=Path(td) / "run", inputs=[str(vid)], zero_box_classes=["thing"], video_every=10,
                            triage=TriageConfig(audit_rate=0.0))
            pipe = Pipeline(cfg, pv.MockProvider(), log=QUIET)
            pipe.ingest()
            pipe.advance()
            fin = pipe.finalize()
            frames = [r[0] for r in pipe.conn.execute("SELECT frame_index FROM images ORDER BY frame_index").fetchall()]
            pipe.conn.close()
        self.assertEqual(frames, [0, 10, 20])
        self.assertEqual(fin, {"final": 3, "needs_review": 3})  # mock abstains -> every zero-box goes to a human


if __name__ == "__main__":
    unittest.main()
