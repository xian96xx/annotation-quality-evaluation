"""v10 triage rule on synthetic boxes (no model, no real data)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import triage_rule as tr  # noqa: E402

COARSE = [0, 0, 100, 100]
SAME = {"box": [2, 2, 98, 98], "score": 0.9}        # agrees with the coarse box (IoU 0.92)
FIX = {"box": [20, 20, 80, 80], "score": 0.9}       # a real fix of a loose box (IoU 0.36)
FAR = {"box": [70, 70, 160, 160], "score": 0.9}     # barely overlaps (IoU < 0.3)
NEAR2 = {"box": [10, 0, 110, 100], "score": 0.8}    # a second candidate overlapping the coarse box


class TestTriage(unittest.TestCase):
    def decide(self, inst):
        return tr.decide(inst, COARSE, **{k: v for k, v in tr.FROZEN.items()})

    def test_frozen_values(self):
        self.assertEqual(tr.FROZEN, {"t_keep": 0.85, "t_low": 0.30, "ambiguous_to_review": True, "tau": 0.5})

    def test_keep_when_sam3_agrees(self):
        self.assertEqual(self.decide([SAME]), ("KEEP", COARSE))

    def test_replace_on_moderate_agreement(self):
        d, box = self.decide([FIX])
        self.assertEqual((d, box), ("REPLACE", FIX["box"]))

    def test_review_when_not_found_low_agreement_or_ambiguous(self):
        self.assertEqual(self.decide([])[0], "REVIEW")
        self.assertEqual(self.decide([{"box": [500, 500, 600, 600], "score": 0.9}])[0], "REVIEW")
        self.assertEqual(self.decide([FAR])[0], "REVIEW")
        self.assertEqual(self.decide([SAME, NEAR2])[0], "REVIEW")

    def test_signals(self):
        s = tr.signals([FIX, FAR], COARSE)
        self.assertTrue(s["found"])
        self.assertEqual(s["box"], FIX["box"])
        self.assertEqual(s["n_overlap"], 1)
        self.assertAlmostEqual(s["a"], 0.36, places=2)


class TestConfirmHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location("v10_confirm", Path(__file__).resolve().parent.parent / "scripts" / "02_confirm.py")
        cls.cf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.cf)

    def test_binomial_tail(self):
        self.assertAlmostEqual(self.cf.binom_sf(0, 5, 0.3), 1.0)
        self.assertAlmostEqual(self.cf.binom_sf(3, 3, 0.5), 0.125)
        self.assertAlmostEqual(self.cf.binom_sf(2, 3, 0.5), 0.5)

    def test_summarize_counts(self):
        recs = [{"decision": "REVIEW", "iou_final": 0.6, "iou_sam3": 0.2},
                {"decision": "KEEP", "iou_final": 1.0, "iou_sam3": 0.9},
                {"decision": "REPLACE", "iou_final": 0.7, "iou_sam3": 0.7},
                {"decision": "REPLACE", "iou_final": 0.4, "iou_sam3": 0.4}]
        s = self.cf.summarize(recs)
        self.assertEqual((s["review"], s["auto"], s["auto_bad"], s["auto_gross"]), (1, 3, 2, 1))
        self.assertEqual((s["gross"], s["caught"]), (2, 1))
        self.assertAlmostEqual(s["final_fixed"], (1.0 + 0.7 + 0.4 + 1.0) / 4)


if __name__ == "__main__":
    unittest.main()
