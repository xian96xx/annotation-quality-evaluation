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


if __name__ == "__main__":
    unittest.main()
