"""v12 Track A without GPU, network or the real dataset: sampling filter, defects, labels, split checks, per-arm label
isolation, AP / bootstrap / gap recovery, the report, step 1 on synthetic parquet files (needs pyarrow) and step 2
through the real v5 engine against a fake OpenAI-compatible server on 127.0.0.1."""

import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageDraw

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import track_a_common as ta  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), SCRIPTS / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


try:
    import pyarrow  # noqa: F401
    HAVE_ARROW = True
except ImportError:
    HAVE_ARROW = False


class TestSampling(unittest.TestCase):
    def test_filter(self):
        self.assertEqual(ta.keep_candidate([[10, 10, 60, 50]], 640, 480), [10.0, 10.0, 60.0, 50.0])
        self.assertIsNone(ta.keep_candidate([], 640, 480))
        self.assertIsNone(ta.keep_candidate([[10, 10, 60, 50], [100, 100, 150, 150]], 640, 480))  # two targets
        self.assertIsNone(ta.keep_candidate([[10, 10, 30, 50]], 640, 480))                        # short side 20
        self.assertIsNone(ta.keep_candidate([[10, 10, 420, 60]], 640, 480))                       # long > 0.85*480
        self.assertIsNone(ta.keep_candidate([[2, 10, 60, 50]], 640, 480))                         # 2 px from border
        self.assertIsNone(ta.keep_candidate([[10, 10, 60, 478]], 640, 480))
        self.assertIsNone(ta.keep_candidate([[60, 10, 10, 50]], 640, 480))                        # not xyxy
        self.assertEqual(ta.keep_candidate([[3, 3, 300, 300]], 640, 480), [3.0, 3.0, 300.0, 300.0])  # 3 px is allowed

    def test_sample_is_deterministic_and_order_free(self):
        cands = [{"image_id": str(i)} for i in range(50)]
        a = ta.sample_split(cands, 10, 1, "train")
        b = ta.sample_split(list(reversed(cands)), 10, 1, "train")
        self.assertEqual(a, b)
        self.assertNotEqual(a, ta.sample_split(cands, 10, 1, "val"))
        with self.assertRaises(ValueError):
            ta.sample_split(cands, 51, 1, "train")

    def test_disjoint(self):
        ta.assert_disjoint({"train": [1, 2], "val": [3], "test": ["4"]})
        with self.assertRaises(AssertionError):
            ta.assert_disjoint({"train": [1, 2], "test": ["2"]})
        with self.assertRaises(AssertionError):
            ta.assert_disjoint({"train": [1, 1]})

    def test_defect_schedule(self):
        d = ta.defect_list(ta.SEED)
        self.assertEqual(len(d), ta.SPLIT_SIZES["train"])
        self.assertEqual({k: d.count(k) for k in set(d)}, ta.DEFECT_SCHEDULE)
        self.assertEqual(d, ta.defect_list(ta.SEED))
        self.assertAlmostEqual(1 - d.count("clean_gt") / len(d), 0.70)


class TestLabels(unittest.TestCase):
    def test_round_trip(self):
        line = ta.xyxy_to_yolo([10, 20, 110, 70], 640, 480)
        self.assertEqual(line, "0 0.093750 0.093750 0.156250 0.104167")
        back = ta.yolo_to_xyxy(line, 640, 480)
        self.assertTrue(all(abs(x - y) < 0.01 for x, y in zip(back, [10, 20, 110, 70])))

    def test_ultralytics_label_rule_and_arm_sources(self):
        p = os.sep.join(["D:", "x", "arms", "dirty", "images", "train", "17.jpg"])
        self.assertEqual(ta.img2label_path(p), os.sep.join(["D:", "x", "arms", "dirty", "labels", "train", "17.txt"]))
        self.assertEqual(ta.arm_label_source("dirty", "train"), "labels_dirty")
        self.assertEqual(ta.arm_label_source("qwen4_cleaned", "train"), "labels_cleaned")
        self.assertEqual({ta.arm_label_source(a, s) for a in ta.ARMS for s in ("val", "test")}, {"labels_oracle"})


class TestMetrics(unittest.TestCase):
    def test_ap(self):
        perfect = [[(0.9, 1.0)], [(0.8, 0.9)]]
        self.assertAlmostEqual(ta.average_precision(perfect, 0.5), 1.0)
        self.assertAlmostEqual(ta.average_precision([[], []], 0.5), 0.0)
        # image 0: a high-confidence false positive, then the hit; image 1: a hit
        recs = [[(0.9, 0.1), (0.5, 0.8)], [(0.7, 0.9)]]
        # order 0.9 FP (p 0), 0.7 TP (r .5, p .5), 0.5 TP (r 1, p .667) -> envelope .667 for both steps
        self.assertAlmostEqual(ta.average_precision(recs, 0.5), 2 / 3)
        m = ta.summary_metrics(recs)
        self.assertAlmostEqual(m["top1_iou"], (0.1 + 0.9) / 2)
        self.assertAlmostEqual(m["top1_hit50"], 0.5)
        self.assertEqual(ta.image_records([{"box": [0, 0, 10, 10], "conf": 0.2}, {"box": [0, 0, 5, 5], "conf": 0.9}],
                                          [0, 0, 10, 10]), [(0.9, 0.25), (0.2, 1.0)])

    def test_bootstrap_and_gap(self):
        recs = [[(0.9, 0.8)], [(0.8, 0.3)], [(0.7, 0.95)]] * 5
        same = ta.paired_bootstrap(recs, recs, n=200)
        self.assertTrue(all(v["diff"] == v["lo"] == v["hi"] == 0 for v in same.values()))
        better = [[(0.9, 0.9)]] * 15
        ci = ta.paired_bootstrap(recs, better, n=200)
        self.assertGreater(ci["ap50"]["lo"], 0)
        with self.assertRaises(ValueError):
            ta.paired_bootstrap(recs, recs[:3], n=10)
        self.assertAlmostEqual(ta.gap_recovery(0.40, 0.55, 0.60), 75.0)
        self.assertIsNone(ta.gap_recovery(0.5, 0.6, 0.5))


def fake_image_bytes(w, h, box, fmt="JPEG"):
    im = Image.new("RGB", (w, h), (96, 110, 120))
    ImageDraw.Draw(im).rectangle(box, fill=(220, 60, 40))
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


def write_parquet(path: Path, rows: list[dict]):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


@unittest.skipUnless(HAVE_ARROW, "pyarrow not installed")
class TestPrepare(unittest.TestCase):
    def test_end_to_end_on_synthetic_parquet(self):
        m01 = load("01_prepare_dut_track_a.py")
        sizes = {"train": 10, "val": 3, "test": 4}
        sched = {"loose_box": 3, "clipped_edge": 2, "offset_drift": 2, "clean_gt": 3}
        old = (dict(ta.SPLIT_SIZES), dict(ta.DEFECT_SCHEDULE))
        ta.SPLIT_SIZES.clear()
        ta.SPLIT_SIZES.update(sizes)
        ta.DEFECT_SCHEDULE.clear()
        ta.DEFECT_SCHEDULE.update(sched)
        try:
            with tempfile.TemporaryDirectory() as td:
                raw = Path(td) / "src"
                files = {}
                nid = 0
                for split, hf in ta.HF_SPLIT.items():
                    rows = []
                    for k in range(sizes[split] + 4):
                        nid += 1
                        box = [40 + nid * 4, 80, 100 + nid * 4, 130]
                        bboxes = [box] if k % 5 else [box, [240, 180, 280, 220]]   # some two-target rows
                        if split == "val" and k == 1:
                            bboxes = [[1, 1, 40, 40]]                              # too close to the border
                        rows.append({"image": {"bytes": fake_image_bytes(320, 240, box, "PNG" if k == 2 else "JPEG"),
                                               "path": None},
                                     "image_id": f"{k + 1:05d}", "width": 320, "height": 240,
                                     "objects": {"bbox": bboxes, "category": [0] * len(bboxes)}})
                    files[hf] = raw / hf / "0.parquet"
                    write_parquet(files[hf], rows)
                m01.parquet_urls = lambda op, config: {hf: [str(p)] for hf, p in files.items()}
                m01.download = lambda op, url, dst: Path(url)
                base = Path(td) / "base"
                self.assertEqual(m01.main(["--base-dir", str(base), "--proxy", ""]), 0)
                man = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
                items = man["items"]
                self.assertEqual({s: sum(i["split"] == s for i in items) for s in sizes}, sizes)
                ta.assert_disjoint({s: [i["image_id"] for i in items if i["split"] == s] for s in sizes})
                tr = [i for i in items if i["split"] == "train"]
                self.assertEqual({d: sum(i["defect"] == d for i in tr) for d in sched}, sched)
                self.assertTrue(all(i["iou_dirty"] == 1.0 for i in tr if i["defect"] == "clean_gt"))
                self.assertTrue(all(i["iou_dirty"] < 1.0 for i in tr if i["defect"] != "clean_gt"))
                for i in items:
                    img = base / "images" / i["split"] / f"{i['image_id']}.jpg"
                    with Image.open(img) as im:
                        self.assertEqual((im.format, im.size), ("JPEG", (320, 240)))
                    self.assertEqual(ta.sha256_file(img), i["sha256"])
                    self.assertTrue((base / "labels_oracle" / i["split"] / f"{i['image_id']}.txt").is_file())
                self.assertEqual(len(list((base / "labels_dirty" / "train").glob("*.txt"))), sizes["train"])
                self.assertFalse((base / "labels_dirty" / "val").exists())
                self.assertEqual(m01.main(["--base-dir", str(base), "--proxy", ""]), 0)  # skip when built
        finally:
            ta.SPLIT_SIZES.clear()
            ta.SPLIT_SIZES.update(old[0])
            ta.DEFECT_SCHEDULE.clear()
            ta.DEFECT_SCHEDULE.update(old[1])

    def test_xywh_is_refused(self):
        m01 = load("01_prepare_dut_track_a.py")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.parquet"
            write_parquet(p, [{"image_id": 1, "width": 320, "height": 240,
                               "objects": {"bbox": [[100, 80, 40, 30]], "category": [0]}}])
            with self.assertRaises(SystemExit):
                m01.check_bbox_format([p])


def small_base(td: Path, n_train=3, n_val=1, n_test=2) -> Path:
    """A built base dir (as 01 would leave it) with dirty train labels."""
    base = td / "base"
    items = []
    k = 0
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        for _ in range(n):
            k += 1
            iid = str(1000 + k)
            obj = [200, 150, 300, 240]
            img = base / "images" / split / f"{iid}.jpg"
            img.parent.mkdir(parents=True, exist_ok=True)
            img.write_bytes(fake_image_bytes(640, 480, obj))
            ta.write_label(base / "labels_oracle" / split / f"{iid}.txt", obj, 640, 480)
            it = {"image_id": iid, "split": split, "w": 640, "h": 480, "gt_bbox": [float(v) for v in obj]}
            if split == "train":
                dirty = [180.0, 130.0, 330.0, 265.0]
                ta.write_label(base / "labels_dirty" / "train" / f"{iid}.txt", dirty, 640, 480)
                it.update(defect="loose_box", dirty_bbox=dirty)
            items.append(it)
    (base / "manifest.json").write_text(json.dumps({"items": items}), encoding="utf-8")
    return base


class KeepServer:
    """Fake OpenAI-compatible server: answers every native R1 with keep."""

    def __init__(self):
        self.bodies = []
        outer = self

        class Hd(BaseHTTPRequestHandler):
            def log_message(self, *a):
                return

            def do_POST(self):
                outer.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8")))
                raw = json.dumps({"choices": [{"message": {"content": "<think></think>{\"action\": \"keep\", "
                                                                      "\"bbox_2d\": null, \"confidence\": \"high\"}"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Hd)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class TestCleanStep(unittest.TestCase):
    def test_runs_the_v5_engine_and_writes_cleaned_labels(self):
        m02 = load("02_clean_with_qwen4.py")
        srv = KeepServer()
        try:
            with tempfile.TemporaryDirectory() as td:
                base = small_base(Path(td))
                rc = m02.main(["--base-dir", str(base), "--base-url", srv.url])
                summ = json.loads((base / "cleaning_summary.json").read_text(encoding="utf-8"))
                labels = sorted(p.name for p in (base / "labels_cleaned" / "train").glob("*.txt"))
                same = all((base / "labels_cleaned" / "train" / n).read_text() == (base / "labels_dirty" / "train" / n).read_text()
                           for n in labels)
                n_calls = len(srv.bodies)
                self.assertNotIn("NaN", (base / "cleaning_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(m02.main(["--base-dir", str(base), "--base-url", srv.url]), 0)  # resumes from cache
        finally:
            srv.close()
        self.assertEqual(rc, 0)
        self.assertEqual((len(labels), n_calls, len(srv.bodies)), (3, 3, 3))
        self.assertTrue(same)                                    # keep -> cleaned label = dirty label
        self.assertTrue(all(b["reasoning_effort"] == "none" and "response_format" not in b for b in srv.bodies))
        self.assertEqual(summ["actions"], {"keep": 3})
        self.assertEqual(summ["keep_guardrail_iou"], 0.8)
        self.assertEqual(summ["mean_iou_dirty"], summ["mean_iou_cleaned"])

    def test_summary_counts(self):
        m02 = load("02_clean_with_qwen4.py")
        items = [{"image_id": "a", "defect": "clean_gt", "dirty_bbox": [0, 0, 10, 10], "gt_bbox": [0, 0, 10, 10]},
                 {"image_id": "b", "defect": "loose_box", "dirty_bbox": [0, 0, 20, 20], "gt_bbox": [0, 0, 10, 10]}]
        rows = {"a": {"final_bbox_json": "[0, 0, 10, 10]", "guardrail_note": "ok(guardrail_keep:iou=0.9)", "r1_action": "keep",
                      "needs_review": 0},
                "b": {"final_bbox_json": "[0, 0, 10, 10]", "guardrail_note": "ok", "r1_action": "refine", "needs_review": 1}}
        s = m02.summarize(items, rows, [1.0, 2.0], 0.8)
        self.assertEqual((s["mean_iou_dirty"], s["mean_iou_cleaned"]), (0.625, 1.0))
        self.assertEqual((s["clean_gt_kept_ge_090"], s["defects_fixed_ge_075"], s["guardrail_keeps"]), ("1/1", "1/1", 1))
        self.assertEqual((s["triage_needs_review"], s["latency_s"]["mean"]), (1, 1.5))


class TestArmsAndReport(unittest.TestCase):
    def test_hardlinked_arms_read_their_own_labels(self):
        m03 = load("03_train_and_eval_downstream.py")
        with tempfile.TemporaryDirectory() as td:
            base = small_base(Path(td))
            for p in (base / "labels_dirty" / "train").glob("*.txt"):
                ta.write_label(base / "labels_cleaned" / "train" / p.name, [199, 149, 301, 241], 640, 480)
            items = ta.load_manifest(base)["items"]
            roots = {}
            for arm in ta.ARMS:
                roots[arm] = m03.build_arm(base, arm, items)
                m03.verify_arm(base, arm, roots[arm], items)
            self.assertEqual(m03.main(["--base-dir", str(base), "--prepare-only"]), 0)  # idempotent rebuild
            img = roots["dirty"] / "images" / "train" / f"{items[0]['image_id']}.jpg"
            self.assertEqual(os.stat(img).st_ino, os.stat(base / "images" / "train" / img.name).st_ino)  # hard link
            texts = {arm: (roots[arm] / "labels" / "train" / f"{items[0]['image_id']}.txt").read_text() for arm in ta.ARMS}
            self.assertEqual(len(set(texts.values())), 3)
            self.assertIn("path:", (roots["dirty"] / "data.yaml").read_text())

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_a_linked_images_folder_is_caught(self):
        m03 = load("03_train_and_eval_downstream.py")
        with tempfile.TemporaryDirectory() as td:
            base = small_base(Path(td))
            items = ta.load_manifest(base)["items"]
            root = base / "arms" / "dirty"
            (root / "images").mkdir(parents=True)
            os.symlink(base / "images" / "train", root / "images" / "train")  # what a junction amounts to
            for it in items:
                if it["split"] == "train":
                    ta.write_label(root / "labels" / "train" / f"{it['image_id']}.txt", it["dirty_bbox"], 640, 480)
            with self.assertRaises(AssertionError):
                m03.verify_arm(base, "dirty", root, [i for i in items if i["split"] == "train"])

    def test_report(self):
        m03 = load("03_train_and_eval_downstream.py")
        vals = {"dirty": 0.40, "qwen4_cleaned": 0.55, "clean_oracle": 0.60}
        ultra = {a: {w: {"map50": v + 0.3, "map50_95": v, "map75": v, "precision": 0.9, "recall": 0.8}
                     for w in ("best", "last")} for a, v in vals.items()}
        own = {a: {w: {"ap50": 0.9, "ap75": 0.5, "ap50_95": v, "top1_iou": 0.7, "top1_hit50": 0.9}
                   for w in ("best", "last")} for a, v in vals.items()}
        rows = m03.build_rows(ultra, own)
        cl = [r for r in rows if r["arm"] == "qwen4_cleaned" and r["weights"] == "best"][0]
        self.assertAlmostEqual(cl["gap_recovery_map50_95"], 75.0)
        ci = {"diff": 0.1, "lo": 0.02, "hi": 0.2}
        cis = {w: {c: {"ap50_95": ci} for c in ("qwen4_cleaned − dirty", "clean_oracle − dirty")} for w in ("best", "last")}
        meta = {"hp": m03.HP, "cleaning": {"keep_guardrail_iou": 0.8, "mean_iou_dirty": 0.6, "mean_iou_cleaned": 0.8}}
        with tempfile.TemporaryDirectory() as td:
            md = m03.write_report(rows, cis, meta, Path(td) / "REPORT.md")
        self.assertIn("H1", md)
        self.assertIn("75.0%", md)
        self.assertEqual(md.count("**PASS**"), 2)
        self.assertEqual(m03.HP, {"imgsz": 640, "epochs": 50, "batch": 32, "seed": 42, "deterministic": True,
                                  "patience": 50, "device": 0})

    def test_finished_epochs(self):
        m03 = load("03_train_and_eval_downstream.py")
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            self.assertEqual(m03.finished_epochs(run), 0)
            (run / "weights").mkdir()
            (run / "weights" / "last.pt").write_bytes(b"x")
            (run / "results.csv").write_text("epoch,loss\n1,0.5\n2,0.4\n", encoding="utf-8")
            self.assertEqual(m03.finished_epochs(run), 2)


if __name__ == "__main__":
    unittest.main()
