"""Track D3b script (07_qwen4_boxless_crosscheck.py) without a model: the frozen prompt, answer parsing, routing,
the auto-passed counts on the real SAM 3 outputs, and an end-to-end run on synthetic images with a scripted provider."""

import csv
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

V10 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V10.parent / "v5_prod_pipeline"))

from aqe_pipeline import providers as pv  # noqa: E402

_spec = importlib.util.spec_from_file_location("d3b", V10 / "scripts" / "07_qwen4_boxless_crosscheck.py")
d3b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d3b)


class Scripted(pv.BaseProvider):
    name = "openai"

    def __init__(self, answers):
        super().__init__("scripted")
        self.answers = answers  # list consumed in order
        self.calls = []

    def complete(self, prompt, image_bytes, stage="", mime="image/jpeg"):
        self.calls.append((prompt, image_bytes))
        return pv.ProviderResult(text=self.answers[len(self.calls) - 1])


def row(decision="KEEP", agree=0.9, found=True, crowded=False, iou_prop=0.9, case="normal"):
    return {"v10_decision": decision, "agree": agree, "qwen4_found": found, "qwen4_crowded": crowded,
            "proposed_box": [0, 0, 100, 100], "qwen4_box": [0, 0, 100, 100] if found else None,
            "gt_bbox": [0, 0, 100, 100 * iou_prop], "case": case}


class TestPromptAndParsing(unittest.TestCase):
    def test_prompt_is_frozen(self):
        p = d3b.build_boxless_prompt("car")
        self.assertNotIn("red", p.lower())
        self.assertIn("(500, 500)", p)
        self.assertIn("`crowded`", p)
        self.assertEqual(hashlib.sha256(p.encode("utf-8")).hexdigest()[:16], "23efaef10671ba6f")

    def test_parse(self):
        crop = [100, 100, 300, 300]
        p = d3b.parse_boxless('<think>{"found": false}</think>{"found": true, "bbox_2d": [250, 250, 750, 750], "crowded": true}',
                              crop, 640, 480)
        self.assertEqual(p, {"found": True, "box": [150.0, 150.0, 250.0, 250.0], "crowded": True, "note": "ok"})
        self.assertEqual(d3b.parse_boxless('{"found": false, "bbox_2d": null}', crop, 640, 480)["note"], "not_found")
        self.assertEqual(d3b.parse_boxless('{"found": true, "bbox_2d": [9, 9, 1, 1]}', crop, 640, 480)["note"], "invalid_bbox_2d")
        self.assertTrue(d3b.parse_boxless("nope", crop, 640, 480)["note"].startswith("parse_error"))
        self.assertFalse(d3b.parse_boxless('{"found": "yes", "bbox_2d": [1, 1, 9, 9]}', crop, 640, 480)["found"])


class TestRouting(unittest.TestCase):
    def test_routed(self):
        self.assertEqual(d3b.routed(row("REVIEW"), None, False), "REVIEW")
        self.assertEqual(d3b.routed(row(agree=0.1), None, False), "AUTO")           # baseline ignores Qwen4
        self.assertEqual(d3b.routed(row(agree=0.74), 0.75, False), "REVIEW")
        self.assertEqual(d3b.routed(row(agree=0.80), 0.75, False), "AUTO")
        self.assertEqual(d3b.routed(row(found=False, agree=0.0), 0.65, False), "REVIEW")
        self.assertEqual(d3b.routed(row(agree=0.80, crowded=True), 0.75, True), "REVIEW")
        self.assertEqual(d3b.routed(row(agree=0.90, crowded=True), 0.75, True), "AUTO")
        self.assertEqual(d3b.routed(row(agree=0.80, crowded=True), 0.75, False), "AUTO")

    def test_evaluate_and_verdict(self):
        rows = [row(iou_prop=0.9)] * 8 + [row(agree=0.5, iou_prop=0.4)] + [row("REVIEW")]
        base = d3b.evaluate(rows, None, False)
        self.assertEqual((base["review"], base["auto"], base["auto_bad"], base["auto_gross"]), (1, 9, 1, 1))
        prim = d3b.evaluate(rows, 0.75, True)
        self.assertEqual((prim["review"], prim["auto_bad"]), (2, 0))
        ok, ms = d3b.verdict({"fresh1": rows, "fresh2": rows})
        self.assertTrue(ok)
        self.assertEqual(d3b.PRIMARY, {"t": 0.75, "crowded": True})

    def test_ablation_boxes(self):
        r = row()
        r["qwen4_box"] = [10, 10, 110, 110]
        self.assertEqual(d3b.final_box(r, "none"), [0, 0, 100, 100])
        self.assertEqual(d3b.final_box(r, "qwen4"), [10, 10, 110, 110])
        self.assertEqual(d3b.final_box(r, "mean"), [5.0, 5.0, 105.0, 105.0])


@unittest.skipUnless((V10 / "results" / "sam3_outputs_fresh1.json").is_file(), "v10 results not present")
class TestRealCounts(unittest.TestCase):
    def test_auto_passed_counts_and_parity(self):
        want = {"fresh1": 157, "fresh2": 34}
        for s, n_auto in want.items():
            items = json.loads((V10 / "results" / f"sam3_outputs_{s}.json").read_text(encoding="utf-8"))["items"]
            with (V10 / "results" / f"confirm_{s}.csv").open(encoding="utf-8-sig") as f:
                confirm = {r["image"]: r for r in csv.DictReader(f)}
            gt = {k: {"gt_bbox": [0, 0, 1, 1], "case": v["case"], "defect_type": v["defect"]} for k, v in confirm.items()}
            rows = d3b.collect_rows(s, items, gt, confirm)  # raises on any decision mismatch
            self.assertEqual(sum(r["v10_decision"] != "REVIEW" for r in rows), n_auto, s)


class TestEndToEnd(unittest.TestCase):
    def test_cross_check_cache_and_report(self):
        with tempfile.TemporaryDirectory() as td:
            img_dir = Path(td) / "images"
            img_dir.mkdir()
            for name in ("a.jpg", "b.jpg", "c.jpg"):
                im = Image.new("RGB", (640, 480), (96, 110, 120))
                ImageDraw.Draw(im).rectangle((200, 150, 300, 240), fill=(220, 60, 40))
                im.save(img_dir / name, quality=95)
            items = [{"image": n, "label": "car", "coarse": [200, 150, 300, 240],
                      "instances": [{"box": [200, 150, 300, 240], "score": 0.9}]} for n in ("a.jpg", "b.jpg")]
            items.append({"image": "c.jpg", "label": "car", "coarse": [200, 150, 300, 240], "instances": []})  # REVIEW
            gt = {n: {"gt_bbox": [200, 150, 300, 240], "case": "normal", "defect_type": "clean_gt"} for n in ("a.jpg", "b.jpg", "c.jpg")}
            rows = d3b.collect_rows("fresh1", items, gt, {})
            crop = d3b.geo.compute_square_crop([200, 150, 300, 240], 640, 480)
            exact = [round(v * 10, 1) for v in d3b.geo.bbox_px_to_100([200, 150, 300, 240], crop)]
            prov = Scripted([json.dumps({"found": True, "bbox_2d": exact, "crowded": False}),
                             json.dumps({"found": False, "bbox_2d": None, "crowded": False})])
            cache = Path(td) / "runs" / "c.jsonl"
            d3b.cross_check(rows, img_dir, prov, cache, log=lambda *a: None)
            self.assertEqual(len(prov.calls), 2)                                   # REVIEW item is not asked
            with Image.open(__import__("io").BytesIO(prov.calls[0][1])) as v:
                self.assertEqual(v.size, (512, 512))
            a, b, c = rows
            self.assertGreater(a["agree"], 0.98)
            self.assertEqual((b["qwen4_found"], b["agree"], b["qwen4_note"]), (False, 0.0, "not_found"))
            self.assertIsNone(c["agree"])
            again = d3b.collect_rows("fresh1", items, gt, {})
            d3b.cross_check(again, img_dir, Scripted([]), cache, log=lambda *a: None)  # served from the cache
            self.assertEqual([r["agree"] for r in again], [r["agree"] for r in rows])
            md = d3b.write_outputs(rows, Path(td) / "results", "scripted", "none")
            self.assertIn("预注册判定", md)
            self.assertTrue((Path(td) / "results" / "track_d3b_boxless_crosscheck.csv").is_file())
            m = d3b.evaluate(rows, 0.75, True)
            self.assertEqual((m["review"], m["auto"]), (2, 1))


if __name__ == "__main__":
    unittest.main()
