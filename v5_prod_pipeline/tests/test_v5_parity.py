"""Protocol parity: v5 must reproduce the v4 ruler protocol, v4 guardrails/parser and the v1 rule."""

import hashlib
import random
import unittest

from PIL import Image, ImageChops, ImageDraw

from v5_test_helpers import REPO_ROOT, V5_ROOT, load_module

from aqe_pipeline import engine, geometry as geo, render, rules

V4 = REPO_ROOT / "v4_multi_dataset_bench"
v4_prep = load_module(V4 / "scripts" / "01_prepare_multidataset.py", "v4_prep_for_v5")
v4_score = load_module(V4 / "scripts" / "02_apply_and_score.py", "v4_score_for_v5")
v1_demo = load_module(REPO_ROOT / "frameguard-case" / "demo.py", "v1_demo_for_v5")


class TestV5ProtocolParity(unittest.TestCase):
    def test_geometry_matches_v4(self):
        rng = random.Random(7)
        for _ in range(300):
            w, h = rng.choice([(640, 480), (1920, 1080), (1360, 765)])
            x1, y1 = rng.uniform(-20, w - 10), rng.uniform(-20, h - 10)
            b = [x1, y1, x1 + rng.uniform(3, 400), y1 + rng.uniform(3, 300)]
            self.assertEqual(geo.compute_square_crop(b, w, h), v4_prep.compute_square_crop(b, w, h))
            self.assertEqual(geo.clamp_xyxy(b, w, h), v4_prep.clamp_xyxy(b, w, h))
            crop = geo.compute_square_crop(b, w, h)
            self.assertEqual(geo.bbox_px_to_100(b, crop), v4_prep.bbox_px_to_100(b, crop))
            r = [rng.uniform(0, 60), rng.uniform(0, 60), rng.uniform(61, 100), rng.uniform(61, 100)]
            self.assertEqual(geo.bbox_100_to_px(r, crop, w, h), v4_prep.bbox_100_to_px(r, crop, w, h))
            other = [b[0] + 5, b[1] - 3, b[2] + 9, b[3] + 2]
            self.assertEqual(geo.box_iou(b, other), v4_prep.box_iou(b, other))
            self.assertEqual(geo.size_bucket(b), v4_prep.size_bucket(b))

    def test_guardrails_and_parser_match_v4(self):
        fb = [100.0, 100.0, 200.0, 180.0]
        crop = geo.compute_square_crop(fb, 1280, 720)
        cases = [[18, 25, 82, 75], [50, 50, 51, 51], [0, 0, 100, 100], [-1, 10, 50, 60], [10, 10, 5, 60],
                 [10, 10, float("nan"), 60], ["a", 1, 2, 3], [1, 2, 3], None, [45, 45, 55, 55]]
        for c in cases:
            self.assertEqual(geo.validate_and_map_box(c, crop, 1280, 720, fb),
                             tuple(v4_score.validate_and_map_box(c, crop, 1280, 720, fb, v4_prep)), msg=str(c))
        texts = ['{"action": "keep"}', 'note ```json\n{"a": 1}\n``` tail', 'pre {"x": [1,2]} post', "[1,2]", "", "{bad"]
        for t in texts:
            self.assertEqual(engine.parse_json_obj(t)[0], v4_score.parse_json_obj(t)[0], msg=t)

    def test_ruler_views_pixel_identical_to_v4(self):
        im = Image.new("RGB", (960, 540), (70, 90, 110))
        ImageDraw.Draw(im).ellipse((400, 200, 520, 300), fill=(230, 200, 40))
        box = [395.0, 190.0, 530.0, 310.0]
        crop = geo.compute_square_crop(box, 960, 540)
        for style in ("red_dashed", "green_solid"):
            a = render.render_ruler_pair(im, crop, box, style, "drone")
            b = v4_prep.render_ruler_pair(im, crop, box, style, "drone")
            self.assertEqual(a.size, (1072, 552))
            self.assertIsNone(ImageChops.difference(a, b).getbbox(), msg=style)
        self.assertIsNone(ImageChops.difference(render.render_fullframe_ruler(im, "car"),
                                                v4_prep.render_fullframe_ruler(im, "car")).getbbox())

    def test_prompts_are_verbatim_v4_copies(self):
        for name in engine.PROMPT_FILES.values():
            v5 = hashlib.sha256((V5_ROOT / "prompts" / name).read_bytes()).hexdigest()
            v4 = hashlib.sha256((V4 / "prompts" / name).read_bytes()).hexdigest()
            self.assertEqual(v5, v4, msg=name)

    def test_v1_rule_port_matches_frameguard_demo(self):
        seq = v1_demo.demo_sequence()
        expected = [(f, t) for f, t, _ in v1_demo.inspect(seq)]
        self.assertEqual(rules.inspect_sequence(seq, v1_demo.WIDTH, v1_demo.HEIGHT, 120), expected)
        flagged = rules.temporal_jump_flags([(f"f{i}", i, b, 640, 360) for i, b in enumerate(seq)])
        self.assertEqual(sorted(flagged), sorted(f"f{f}" for f, t in expected if t == "large_jump"))
        self.assertEqual(rules.l1_box_flags([100, 80, 100, 120], 640, 360), ["invalid_geometry"])
        self.assertEqual(rules.l1_box_flags([-5, 80, 35, 120], 640, 360), ["out_of_bounds"])
        self.assertEqual(rules.l1_box_flags([10, 10, 40, 80], 640, 360), ["tiny_target"])


if __name__ == "__main__":
    unittest.main()
