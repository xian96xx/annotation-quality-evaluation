"""Offline unit tests for v11_panouav_qa."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from panouav_qa.dataset import find_anchor_frame, load_sequence, parse_frame_annotation
from panouav_qa.erp_geometry import (
    ErpBox,
    crop_erp_wraparound,
    erp_point_to_perspective,
    merge_labelme_shapes,
    perspective_point_to_erp,
    reproject_erp_to_perspective,
)
from panouav_qa.motion import circular_dx, compute_track_kinematics
from panouav_qa.store import QAStore, validate_vlm_verdict
from panouav_qa.visual_composer import compose_qa_view


def _write_labelme_json(
    path: Path,
    frame_idx: int,
    shapes: list[dict],
    tracking_info: dict | None = None,
    width: int = 320,
    height: int = 160,
) -> None:
    payload: dict = {
        "version": "4.0.0-beta.7",
        "flags": {},
        "checked": False,
        "shapes": shapes,
        "imagePath": f"frame_{frame_idx:06d}.jpg",
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }
    if tracking_info is not None:
        payload["tracking_info"] = tracking_info
    path.write_text(json.dumps(payload), encoding="utf-8")


def _rect_points(x1: float, y1: float, x2: float, y2: float) -> list[list[float]]:
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


class TestV11PanoUavQA(unittest.TestCase):
    def test_parse_manual_auto_and_empty_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p_man = tmp_dir / "frame_000001.json"
            p_auto = tmp_dir / "frame_000002.json"
            p_emp = tmp_dir / "frame_000003.json"

            _write_labelme_json(
                p_man,
                1,
                [{"label": "drone", "score": None, "points": _rect_points(10, 20, 40, 50), "attributes": {}}],
                tracking_info=None,
            )
            _write_labelme_json(
                p_auto,
                2,
                [
                    {
                        "label": "drone",
                        "score": 0.42,
                        "points": _rect_points(14, 21, 44, 51),
                        "group_id": 1,
                        "attributes": {"track_id": 1, "manual_anchor_frame": 1, "bbox_wraparound": False},
                    }
                ],
                tracking_info={"policy": "ost", "manual_anchor_frame": 1, "manual_empty_interval": False},
            )
            _write_labelme_json(
                p_emp,
                3,
                [],
                tracking_info={"policy": "ost", "manual_anchor_frame": 1, "manual_empty_interval": True},
            )

            f_man = parse_frame_annotation(p_man)
            f_auto = parse_frame_annotation(p_auto)
            f_emp = parse_frame_annotation(p_emp)

            self.assertTrue(f_man.is_manual)
            self.assertFalse(f_man.is_empty)
            self.assertIsNone(f_man.tracker_score)

            self.assertFalse(f_auto.is_manual)
            self.assertEqual(f_auto.manual_anchor_frame, 1)
            self.assertAlmostEqual(f_auto.tracker_score or 0.0, 0.42, places=4)

            self.assertFalse(f_emp.is_manual)
            self.assertTrue(f_emp.is_empty)
            self.assertTrue(f_emp.manual_empty_interval)

    def test_merge_wraparound_shapes_and_crop_pixels(self) -> None:
        width, height = 1920, 960
        shapes = [
            {
                "label": "drone",
                "score": 0.8,
                "points": _rect_points(1900, 460, 1920, 500),
                "group_id": 1,
                "attributes": {"track_id": 1, "bbox_wraparound": True, "bbox_segment_index": 0},
            },
            {
                "label": "drone",
                "score": 0.8,
                "points": _rect_points(0, 460, 25, 500),
                "group_id": 1,
                "attributes": {"track_id": 1, "bbox_wraparound": True, "bbox_segment_index": 1},
            },
        ]
        merged = merge_labelme_shapes(shapes, width, height)
        self.assertEqual(len(merged), 1)
        box: ErpBox = merged[0]["box"]
        self.assertTrue(box.wrapped)
        self.assertAlmostEqual(box.x1, 1900.0)
        self.assertAlmostEqual(box.x2, 1945.0)
        self.assertAlmostEqual(box.w, 45.0)

        # Build synthetic ERP image with distinct color at left (x < 30) and right (x >= 1890)
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[:, 1890:1920] = [200, 10, 10]  # Red on right side of image
        arr[:, 0:30] = [10, 200, 10]       # Green on left side of image
        img = Image.fromarray(arr, mode="RGB")

        crop, meta = crop_erp_wraparound(img, box, context_scale=2.5, min_crop_px=160)
        c_arr = np.asarray(crop)
        mid_y = c_arr.shape[0] // 2
        # Left of seam inside crop should be red, right of seam should be green
        self.assertGreater(int(c_arr[mid_y, c_arr.shape[1] // 2 - 10, 0]), 180)
        self.assertGreater(int(c_arr[mid_y, c_arr.shape[1] // 2 + 10, 1]), 180)
        bx1, _, bx2, _ = meta["box_in_view"]
        self.assertAlmostEqual(bx2 - bx1, 45.0, places=2)

    def test_perspective_reprojection_roundtrip(self) -> None:
        width, height = 1920, 960
        img = Image.new("RGB", (width, height), (120, 140, 160))

        # Test at equator, high elevation (+60 deg), low elevation (-60 deg), and ±180° seam
        test_centers = [
            (960.0, 480.0, 45.0),
            (600.0, 160.0, 40.0),   # el = +60 deg
            (1200.0, 800.0, 40.0),  # el = -60 deg
            (2.0, 480.0, 50.0),     # near seam
        ]
        for cx, cy, fov in test_centers:
            _, meta = reproject_erp_to_perspective(img, cx, cy, fov_deg=fov, out_size=448)
            for dx in (-15.0, 0.0, 15.0):
                for dy in (-10.0, 0.0, 10.0):
                    u_in = (cx + dx) % width
                    v_in = max(5.0, min(height - 5.0, cy + dy))
                    p = erp_point_to_perspective(u_in, v_in, width, height, meta)
                    self.assertIsNotNone(p)
                    u_out, v_out = perspective_point_to_erp(p[0], p[1], width, height, meta)
                    err_u = abs(circular_dx(u_in, u_out, width))
                    err_v = abs(v_in - v_out)
                    self.assertLess(err_u, 0.25)
                    self.assertLess(err_v, 0.25)

    def test_circular_motion_across_seam(self) -> None:
        self.assertAlmostEqual(circular_dx(1910.0, 10.0, 1920), 20.0)
        self.assertAlmostEqual(circular_dx(10.0, 1910.0, 1920), -20.0)

        with tempfile.TemporaryDirectory() as tmp:
            seq_dir = Path(tmp)
            # Create smooth seam-crossing trajectory frames 1, 3, 5, 7, 9
            positions = [(1, 1890), (3, 1900), (5, 1910), (7, 0), (9, 10)]
            for fidx, x1 in positions:
                Image.new("RGB", (1920, 960), (40, 50, 60)).save(seq_dir / f"frame_{fidx:06d}.jpg")
                is_man = fidx == 1
                if x1 + 20 > 1920:
                    shapes = [
                        {
                            "label": "drone",
                            "score": 0.9,
                            "points": _rect_points(x1, 460, 1920, 480),
                            "group_id": 1,
                            "attributes": {"track_id": 1, "manual_anchor_frame": 1, "bbox_wraparound": True},
                        },
                        {
                            "label": "drone",
                            "score": 0.9,
                            "points": _rect_points(0, 460, (x1 + 20) - 1920, 480),
                            "group_id": 1,
                            "attributes": {"track_id": 1, "manual_anchor_frame": 1, "bbox_wraparound": True},
                        },
                    ]
                else:
                    shapes = [
                        {
                            "label": "drone",
                            "score": None if is_man else 0.9,
                            "points": _rect_points(x1, 460, x1 + 20, 480),
                            "group_id": None if is_man else 1,
                            "attributes": {} if is_man else {"track_id": 1, "manual_anchor_frame": 1},
                        }
                    ]
                _write_labelme_json(
                    seq_dir / f"frame_{fidx:06d}.json",
                    fidx,
                    shapes,
                    tracking_info=None if is_man else {"policy": "ost", "manual_anchor_frame": 1},
                    width=1920,
                    height=960,
                )

            frames = load_sequence(seq_dir)
            kin = compute_track_kinematics(frames, 9, history_offsets=(-8, -6, -4, -2))
            self.assertNotIn("sudden_jump", kin["flags"])
            self.assertNotIn("direction_reversal", kin["flags"])
            self.assertLess(kin["max_speed_px_per_frame"], 6.0)
            self.assertIn("seam_crossing", kin["flags"])

    def test_visual_composer_and_store_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq_dir = root / "seq"
            seq_dir.mkdir()
            for fidx in (1, 3, 5, 7, 9, 10):
                arr = np.full((320, 640, 3), 60 + fidx * 5, dtype=np.uint8)
                Image.fromarray(arr).save(seq_dir / f"frame_{fidx:06d}.jpg")
                is_man = fidx == 1
                is_empty = fidx == 10
                shapes = (
                    []
                    if is_empty
                    else [
                        {
                            "label": "drone",
                            "score": None if is_man else 0.85,
                            "points": _rect_points(100 + fidx * 4, 40, 130 + fidx * 4, 65),
                            "attributes": {} if is_man else {"track_id": 1, "manual_anchor_frame": 1},
                        }
                    ]
                )
                _write_labelme_json(
                    seq_dir / f"frame_{fidx:06d}.json",
                    fidx,
                    shapes,
                    tracking_info=None if is_man else {"policy": "ost", "manual_anchor_frame": 1},
                    width=640,
                    height=320,
                )

            frames = load_sequence(seq_dir)
            self.assertIsNotNone(find_anchor_frame(frames, 9))

            p_base = root / "base.png"
            p_full = root / "full.png"
            p_persp = root / "persp.png"
            p_empty = root / "empty.png"

            m1 = compose_qa_view(frames, 9, p_base, variant="baseline")
            m2 = compose_qa_view(frames, 9, p_full, variant="pvr_ctm_gts", projection="erp")
            m3 = compose_qa_view(frames, 9, p_persp, variant="pvr_ctm_gts", projection="perspective")
            m4 = compose_qa_view(frames, 10, p_empty, variant="pvr_ctm_gts")

            for p in (p_base, p_full, p_persp, p_empty):
                self.assertTrue(p.exists())
                with Image.open(p) as im:
                    self.assertGreater(im.width, 400)
                    self.assertGreater(im.height, 400)

            self.assertEqual(m1["variant"], "baseline")
            self.assertEqual(m2["anchor_frame"], 1)
            self.assertEqual(m3["projection_used"], "perspective")
            self.assertTrue(m4["is_empty"])

            # Store & schema validation round-trip
            verdict = {
                "recognized": True,
                "is_same_as_anchor": "yes",
                "motion_consistent": "yes",
                "is_valid": True,
                "defect_type": "none",
                "confidence": "high",
                "reason": "Matches PVR anchor and smooth trajectory.",
            }
            norm = validate_vlm_verdict(verdict)
            self.assertEqual(norm["defect_type"], "none")

            store = QAStore(root / "qa.sqlite")
            try:
                store.upsert_sample(
                    {
                        "sample_id": "seq_f000009",
                        "camera": "CAM_001_1960",
                        "sequence": "seq",
                        "frame_index": 9,
                        "category": "review_segment",
                        "is_manual": False,
                        "is_empty": False,
                        "tracker_score": 0.85,
                        "next_anchor_iou": 0.15,
                        "elevation_deg": 45.0,
                        "is_seam_crossing": False,
                        "projection_used": "perspective",
                        "motion_flags": ["high_elevation"],
                        "view_paths": {"pvr_ctm_gts": str(p_persp)},
                    }
                )
                store.upsert_verdict("seq_f000009", "pvr_ctm_gts", "local_client", "test_model", verdict)
                self.assertEqual(len(store.list_samples()), 1)
                self.assertEqual(len(store.list_verdicts("pvr_ctm_gts")), 1)
            finally:
                store.close()

    def test_extract_json_object_and_scoring_math(self) -> None:
        def _load_script(name: str):
            spec = importlib.util.spec_from_file_location(name, MODULE_ROOT / "scripts" / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            return mod

        ollama_mod = _load_script("06_run_ollama_bench40")
        wb_mod = _load_script("07_human_gt_workbench")
        score_mod = _load_script("08_score_and_report")

        # extract_json_object edge cases
        raw1 = 'Here is result:\n```json\n{"recognized": true, "is_valid": false}\n```\nDone.'
        self.assertEqual(ollama_mod.extract_json_object(raw1)["is_valid"], False)
        raw2 = 'prefix {"recognized": false, "is_valid": true} suffix'
        self.assertEqual(ollama_mod.extract_json_object(raw2)["recognized"], False)
        with self.assertRaises(ValueError):
            ollama_mod.extract_json_object("no json here")

        # Human GT persistence round-trip
        with tempfile.TemporaryDirectory() as tmp:
            gt_p = Path(tmp) / "human_gt.json"
            sample_gt = {
                "s1": {"sample_id": "s1", "label": "good_box", "human_valid": True, "note": ""},
                "s2": {"sample_id": "s2", "label": "bad_box", "human_valid": False, "note": "drift"},
                "s3": {"sample_id": "s3", "label": "true_empty", "human_valid": True, "note": ""},
                "s4": {"sample_id": "s4", "label": "missed_target", "human_valid": False, "note": ""},
                "s5": {"sample_id": "s5", "label": "unrecognizable", "human_valid": None, "note": ""},
            }
            wb_mod.save_human_gt(gt_p, sample_gt)
            loaded = wb_mod.load_human_gt(gt_p)
            self.assertEqual(loaded, sample_gt)

        # Scoring & McNemar exact p-value
        preds = {"s1": True, "s2": False, "s3": True, "s4": True, "s5": False}
        m = score_mod.score_binary_predictions(preds, sample_gt)
        self.assertEqual(m["n_eval"], 4)
        self.assertEqual(m["n_unrecognizable"], 1)
        self.assertEqual(m["tp_defect"], 1)
        self.assertEqual(m["fn_missed_defect"], 1)
        self.assertEqual(m["fp_false_alarm"], 0)
        self.assertEqual(m["tn_valid"], 2)
        self.assertAlmostEqual(m["accuracy"], 0.75)

        self.assertAlmostEqual(score_mod.mcnemar_exact_p(0, 0), 1.0)
        self.assertAlmostEqual(score_mod.mcnemar_exact_p(0, 6), 2.0 * (0.5**6))

        # SAM 3 + Cascade scoring
        sam3_samples = {
            "s1": {"decision": "KEEP"},
            "s2": {"decision": "REPLACE"},  # SAM 3 missed drift -> auto-accepted bad without cascade!
            "s3": {"decision": "REVIEW"},
            "s4": {"decision": "FOUND"},    # false positive on empty? wait: missed_target means human_valid=False
        }
        sc = score_mod.score_sam3_and_cascade(sam3_samples, sample_gt, preds)
        self.assertEqual(sc["sam3_auto_bad_count"], 2)
        self.assertEqual(sc["cascade"]["auto_bad_count"], 1)  # VLM caught s2!


if __name__ == "__main__":
    unittest.main()
