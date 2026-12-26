"""
Regression & integration tests for RoomAlign AI bug fixes.
Covers: segmentation math import & edge cases, RGB/BGR color handling,
honest room/furniture detection labels, video frame extraction,
slider integration, 3 distinct optimizer profiles, What-If recalculation,
and 2D/3D visualization generation.
"""

import os
import tempfile
import unittest
import cv2
import numpy as np
from PIL import Image

from core.segmentation import FurnitureSegmenter
from core.room_analyzer import RoomAnalyzer
from core.furniture_detector import FurnitureDetector
from core.calibration import CardCalibrator
from core.optimizer import LayoutOptimizer, _placement_distance
from core.spatial_model import Room, Furniture, Door, Window
from utils.video_utils import extract_video_frames
from visualization.overlay import create_perspective_overlay
from visualization.floorplan import create_floorplan_figure
from visualization.visualization_3d import create_3d_room_figure


class TestBugFixes(unittest.TestCase):

    def setUp(self):
        self.room = Room(
            width=400.0,
            length=500.0,
            height=260.0,
            doors=[Door(wall="south", position_along_wall=40.0, width=90.0, source="manual")],
            windows=[Window(wall="north", position_along_wall=140.0, width=120.0, sill_height=80.0, source="manual")],
            dimension_source="manual",
        )
        self.furniture = [
            Furniture(id="furn_sofa", name="Sofa", width=180.0, depth=85.0, height=85.0, wall_preference=True, source="preset"),
            Furniture(id="furn_desk", name="Work Desk", width=130.0, depth=65.0, height=75.0, wall_preference=True, source="preset"),
            Furniture(id="furn_table", name="Coffee Table", width=100.0, depth=55.0, height=45.0, wall_preference=False, source="preset"),
            Furniture(id="furn_wardrobe", name="Wardrobe", width=120.0, depth=60.0, height=200.0, wall_preference=True, source="preset"),
        ]

    # 1. Segmentation tests
    def test_segmentation_actual_furniture_images(self):
        segmenter = FurnitureSegmenter()
        for fname in ["sofa_front_calibrated.png", "desk_front_calibrated.png", "wardrobe_front_calibrated.png", "table_front.png"]:
            path = os.path.join("data", "furniture", fname)
            self.assertTrue(os.path.exists(path), f"Missing sample file: {path}")
            rgb = np.array(Image.open(path).convert("RGB"))
            res = segmenter.segment(rgb, input_is_bgr=False)
            self.assertTrue(res.success, f"Segmentation failed on {fname}: {res.message}")
            self.assertIsNotNone(res.annotated_image)
            self.assertEqual(res.annotated_image.shape, rgb.shape)
            self.assertIsNone(res.confidence)  # no fabricated ML probability

    def test_segmentation_handles_blank_and_invalid_images(self):
        segmenter = FurnitureSegmenter()
        blank = np.ones((300, 300, 3), dtype=np.uint8) * 255
        self.assertFalse(segmenter.segment(blank).success)
        self.assertFalse(segmenter.segment(np.array([])).success)
        self.assertFalse(segmenter.segment(None).success)

    # 2. Room analyzer tests
    def test_room_analyzer_actual_rooms_and_honest_labels(self):
        analyzer = RoomAnalyzer()
        for fname in ["sample_living_room.png", "sample_bedroom.png"]:
            path = os.path.join("data", "rooms", fname)
            rgb = np.array(Image.open(path).convert("RGB"))
            res = analyzer.analyze(rgb, input_is_bgr=False)
            self.assertTrue(res.success)
            self.assertIsNotNone(res.annotated_frame)
            self.assertEqual(res.annotated_frame.shape, rgb.shape)
            # Annotated frame must actually differ from raw image
            self.assertFalse(np.array_equal(res.annotated_frame, rgb))
            # No fabricated confidence values
            self.assertIsNone(res.confidence_scores["floor"])
            self.assertIsNone(res.confidence_scores["door"])
            self.assertIsNone(res.confidence_scores["window"])
            self.assertIsNone(res.confidence_scores["scale"])
            # Default dimensions must be tagged 'default', not 'detected'
            self.assertEqual(res.value_sources["room_dimensions"], "default")
            self.assertGreater(len(res.warnings), 0)

    def test_room_analyzer_invalid_image_returns_failure(self):
        analyzer = RoomAnalyzer()
        res = analyzer.analyze(None)
        self.assertFalse(res.success)
        self.assertEqual(res.value_sources["floor_boundary"], "not_detected")
        self.assertGreater(len(res.warnings), 0)

    def test_room_analyzer_rgb_bgr_equivalence(self):
        path = os.path.join("data", "rooms", "sample_living_room.png")
        rgb = np.array(Image.open(path).convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        analyzer = RoomAnalyzer()
        r_rgb = analyzer.analyze(rgb, input_is_bgr=False)
        r_bgr = analyzer.analyze(bgr, input_is_bgr=True)
        self.assertEqual(r_rgb.door_candidate_found, r_bgr.door_candidate_found)
        self.assertEqual(r_rgb.window_candidate_found, r_bgr.window_candidate_found)
        self.assertEqual(r_rgb.value_sources, r_bgr.value_sources)
        # Converting BGR annotated output to RGB must match RGB annotated output
        self.assertTrue(np.array_equal(r_rgb.annotated_frame, cv2.cvtColor(r_bgr.annotated_frame, cv2.COLOR_BGR2RGB)))

    # 3. Furniture detector tests
    def test_furniture_detector_actual_images_and_provenance(self):
        detector = FurnitureDetector()
        path = os.path.join("data", "furniture", "table_front.png")
        rgb = np.array(Image.open(path).convert("RGB"))
        res = detector.detect_and_measure(rgb, input_is_bgr=False)
        self.assertTrue(res.success, res.message)
        self.assertIsNotNone(res.annotated_front)
        self.assertIsNone(res.confidence)  # uncalibrated photo must not fabricate confidence
        self.assertEqual(res.measurement_sources["width"], "estimated_heuristic")
        self.assertGreater(len(res.warnings), 0)

        blank = np.ones((200, 200, 3), dtype=np.uint8) * 255
        self.assertFalse(detector.detect_and_measure(blank, input_is_bgr=False).success)

    # 4. Calibration card RGB check
    def test_calibration_card_from_saved_png_rgb(self):
        path = os.path.join("data", "calibration", "roomalign_calibration_card.png")
        rgb = np.array(Image.open(path).convert("RGB"))
        cal = CardCalibrator()
        res = cal.calibrate(rgb, input_is_bgr=False)
        self.assertTrue(res.success, res.message)
        self.assertEqual(sorted(res.detected_marker_ids), [0, 1, 2, 3])
        self.assertIsNotNone(res.annotated_image)

    # 5. Video extraction tests
    def test_video_frame_extraction_sharp_and_blurry(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            vid_path = os.path.join(tmpdir, "test_room.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(vid_path, fourcc, 10.0, (320, 240))
            for i in range(30):
                frame = np.ones((240, 320, 3), dtype=np.uint8) * 200
                if i < 15:
                    # Sharp high-contrast checkerboard edges
                    for y in range(20, 220, 20):
                        cv2.line(frame, (20, y), (300, y), (20, 20, 20), 2)
                    for x in range(20, 300, 20):
                        cv2.line(frame, (x, 20), (x, 220), (20, 20, 20), 2)
                else:
                    # Blurry flat frame
                    frame = cv2.GaussianBlur(frame, (15, 15), 0)
                writer.write(frame)
            writer.release()

            frames, msg = extract_video_frames(vid_path, sample_rate=5, max_frames=10, blur_threshold=60.0)
            self.assertGreaterEqual(len(frames), 2, msg)
            self.assertTrue(all(not f.is_blurry for f in frames))
            self.assertEqual(frames[0].frame_rgb.shape, (240, 320, 3))

            bad_frames, bad_msg = extract_video_frames(os.path.join(tmpdir, "missing.mp4"))
            self.assertEqual(bad_frames, [])
            self.assertIn("Could not open", bad_msg)

    # 6. Slider wiring & 3 distinct optimizer profiles
    def test_optimizer_slider_overrides_take_effect(self):
        opt = LayoutOptimizer()
        top_70, _ = opt.optimize_layouts(
            self.room, self.furniture, mode="normal", seed=42,
            min_walkway_cm=70.0, min_door_clearance_cm=90.0, min_furniture_clearance_cm=12.0
        )
        top_105, _ = opt.optimize_layouts(
            self.room, self.furniture, mode="normal", seed=42,
            min_walkway_cm=105.0, min_door_clearance_cm=115.0, min_furniture_clearance_cm=22.0
        )
        self.assertGreaterEqual(len(top_70), 1)
        self.assertGreaterEqual(len(top_105), 1)
        self.assertEqual(top_70[0].metrics["target_corridor_cm"], 70.0)
        self.assertEqual(top_105[0].metrics["target_corridor_cm"], 105.0)
        self.assertEqual(top_105[0].metrics["target_door_clearance_cm"], 115.0)

    def test_optimizer_three_distinct_profiles(self):
        opt = LayoutOptimizer()
        top_3, _ = opt.optimize_layouts(self.room, self.furniture, mode="normal", seed=42)
        self.assertEqual(len(top_3), 3)
        self.assertEqual(top_3[0].mode, "balanced")
        self.assertEqual(top_3[1].mode, "open_floor")
        self.assertEqual(top_3[2].mode, "accessibility")
        # Layouts must be genuinely distinct in coordinates/rotation
        self.assertGreater(_placement_distance(top_3[0].placements, top_3[1].placements), 20.0)
        self.assertGreater(_placement_distance(top_3[0].placements, top_3[2].placements), 20.0)
        self.assertGreater(_placement_distance(top_3[1].placements, top_3[2].placements), 20.0)
        # Every selected layout carries real profile-derived XAI text
        for lay in top_3:
            self.assertGreater(len(lay.reasons_chosen), 0)

    def test_what_if_recalculation_with_added_item(self):
        opt = LayoutOptimizer(min_walkway_cm=85.0, min_door_clearance_cm=90.0, min_furniture_clearance_cm=12.0)
        extended = list(self.furniture) + [
            Furniture(id="wi_bookshelf", name="Bookshelf", width=90.0, depth=35.0, height=180.0, wall_preference=True)
        ]
        top_wi, _ = opt.optimize_layouts(self.room, extended, mode="normal", seed=99, min_walkway_cm=85.0)
        self.assertGreaterEqual(len(top_wi), 1)
        self.assertEqual(len(top_wi[0].placements), 5)
        self.assertEqual(top_wi[0].metrics["target_corridor_cm"], 85.0)

    # 7. Visualization & overlay tests
    def test_visualizations_2d_3d_and_overlay(self):
        opt = LayoutOptimizer()
        top_3, _ = opt.optimize_layouts(self.room, self.furniture, mode="normal", seed=42)
        lay = top_3[0]

        fig2d = create_floorplan_figure(self.room, lay, door_clearance_cm=110.0)
        self.assertGreater(len(fig2d.data), 0)

        fig3d = create_3d_room_figure(self.room, lay)
        self.assertGreater(len(fig3d.data), 0)

        path = os.path.join("data", "rooms", "sample_living_room.png")
        rgb = np.array(Image.open(path).convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ov_rgb = create_perspective_overlay(rgb, self.room, lay, input_is_bgr=False)
        ov_bgr = create_perspective_overlay(bgr, self.room, lay, input_is_bgr=True)
        self.assertEqual(ov_rgb.shape, rgb.shape)
        self.assertTrue(np.array_equal(ov_rgb, cv2.cvtColor(ov_bgr, cv2.COLOR_BGR2RGB)))

    def test_fixed_room_obstacles_respected_end_to_end(self):
        from core.collision import CollisionEngine
        from core.pathfinding import PathfindingEngine

        obs = Furniture(
            id="obs_1", name="Pillar", width=90.0, depth=90.0, height=200.0,
            x=200.0, y=250.0, is_fixed=True, source="detected_cv", color="#DC2626"
        )
        room_with_obs = Room(
            width=400.0, length=500.0, height=260.0,
            doors=[Door(wall="south", position_along_wall=40.0, width=90.0, source="manual")],
            windows=[Window(wall="north", position_along_wall=140.0, width=120.0, sill_height=80.0, source="manual")],
            obstacles=[obs],
        )
        # Collision engine flags direct overlap with fixed obstacle
        coll = CollisionEngine().check_layout(
            room_with_obs,
            [Furniture(id="t1", name="Table", width=80.0, depth=60.0, height=45.0, x=200.0, y=250.0)]
        )
        self.assertTrue(coll.has_collision)
        self.assertTrue(any("Obstacle: Pillar" in p[1] for p in coll.overlap_pairs))

        # Pathfinding honestly flags Room Center as unreachable when pillar sits right on (200, 250)
        pf_blocked = PathfindingEngine().evaluate_walkability(room_with_obs, [])
        self.assertFalse(pf_blocked.is_reachable)
        self.assertIn("Room Center", pf_blocked.unreachable_items)

        # Off-center obstacle: pathfinding routes around it cleanly
        obs_side = Furniture(
            id="obs_2", name="Pillar", width=70.0, depth=70.0, height=200.0,
            x=110.0, y=300.0, is_fixed=True, source="detected_cv", color="#DC2626"
        )
        room_side_obs = Room(
            width=400.0, length=500.0, height=260.0,
            doors=[Door(wall="south", position_along_wall=40.0, width=90.0, source="manual")],
            windows=[Window(wall="north", position_along_wall=140.0, width=120.0, sill_height=80.0, source="manual")],
            obstacles=[obs_side],
        )
        pf_clear = PathfindingEngine().evaluate_walkability(room_side_obs, [])
        self.assertTrue(pf_clear.is_reachable)

        # Optimizer places furniture without overlapping the fixed obstacle
        opt = LayoutOptimizer()
        top_3, _ = opt.optimize_layouts(room_side_obs, self.furniture, mode="normal", seed=42)
        self.assertGreaterEqual(len(top_3), 1)
        check = CollisionEngine().check_layout(room_side_obs, top_3[0].placements)
        self.assertFalse(check.has_collision, check.overlap_pairs)

        # 2D & 3D figures include the fixed obstacle trace
        fig2d = create_floorplan_figure(room_side_obs, top_3[0])
        fig3d = create_3d_room_figure(room_side_obs, top_3[0])
        self.assertTrue(any("Obstacle: Pillar" in (tr.name or "") for tr in fig2d.data))
        self.assertTrue(any("Obstacle: Pillar" in (tr.name or "") for tr in fig3d.data))


if __name__ == "__main__":
    unittest.main()
