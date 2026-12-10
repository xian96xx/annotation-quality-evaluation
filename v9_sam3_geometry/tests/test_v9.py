"""v9 selection rule and scoring helpers on synthetic data (no model, no real data)."""

import importlib.util
import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import v9_select as sel  # noqa: E402

spec = importlib.util.spec_from_file_location("v9_eval", SCRIPTS / "02_eval.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
spec_run = importlib.util.spec_from_file_location("v9_run", SCRIPTS / "01_run_sam3.py")
run = importlib.util.module_from_spec(spec_run)
spec_run.loader.exec_module(run)  # torch is imported only inside main()

A = {"box": [0, 0, 100, 100], "score": 0.9}     # target
B = {"box": [90, 0, 190, 100], "score": 0.95}   # neighbour, overlaps the target a little
LOW = {"box": [0, 0, 100, 100], "score": 0.2}   # below the threshold


class TestSelection(unittest.TestCase):
    def test_refine_picks_max_iou_with_coarse_box(self):
        coarse = [10, 10, 110, 110]
        self.assertEqual(sel.select([B, A], coarse), A)
        self.assertEqual(sel.final_box([B, A], coarse), A["box"])

    def test_refine_keeps_coarse_box_without_overlap_or_candidates(self):
        coarse = [500, 500, 600, 600]
        self.assertIsNone(sel.select([A, B], coarse))
        self.assertEqual(sel.final_box([A, B], coarse), coarse)
        self.assertEqual(sel.final_box([LOW], [0, 0, 100, 100]), [0, 0, 100, 100], "below-threshold instances are ignored")

    def test_zero_box_takes_top_score_or_nothing(self):
        self.assertEqual(sel.select([A, B], None), B)
        self.assertIsNone(sel.final_box([LOW], None))

    def test_ambiguity(self):
        loose = [0, 0, 190, 100]  # a loose coarse box covering target and neighbour
        self.assertTrue(sel.ambiguous([A, B], loose))
        self.assertFalse(sel.ambiguous([A, B], [0, 0, 100, 100]))


class TestFolderItems(unittest.TestCase):
    def test_reads_target_shape_and_skips_protected_neighbours(self):
        import json
        import tempfile

        def rect(label, b, skip=False):
            x1, y1, x2, y2 = b
            return {"label": label, "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], "flags": {"aqe_skip": True} if skip else {}}

        with tempfile.TemporaryDirectory() as td:
            doc = {"shapes": [rect("cat", [10, 20, 50, 60]), rect("cat", [55, 20, 90, 60], skip=True)], "imagePath": "a.jpg"}
            (Path(td) / "a.json").write_text(json.dumps(doc), encoding="utf-8")
            items = list(run.folder_items(Path(td), "fresh"))
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["coarse"], [10, 20, 50, 60])
        self.assertEqual((items[0]["label"], items[0]["image"], items[0]["set"], items[0]["mode"]), ("cat", "a.jpg", "fresh", "refine"))


class TestBuild(unittest.TestCase):
    def test_build_scores_selected_box_and_oracle(self):
        sam3 = {("s", "x.jpg"): {"instances": [B, A], "coarse": [10, 10, 110, 110], "label": "t", "seconds": 0.5}}
        v8rows = [{"set": "s", "image": "x.jpg", "domain": "coco", "mode": "refine", "defect": "loose_box",
                   "c_iou_r1": "0.8", "c_iou_e1": "0.85", "iou_input": "0.68"}]
        gts = {"s": {"x.jpg": {"gt_bbox": [0, 0, 100, 100]}}}
        recs = ev.build(sam3, v8rows, gts, {("s", "x.jpg"): [5, 5, 100, 100]})
        self.assertEqual(recs[0]["v9"], 1.0)
        self.assertEqual(recs[0]["oracle"], 1.0)
        self.assertEqual(recs[0]["sam2"], round(95 * 95 / 10000, 4))
        self.assertFalse(recs[0]["ambiguous"])


if __name__ == "__main__":
    unittest.main()
