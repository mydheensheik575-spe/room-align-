"""
Unit tests for RoomAlign AI - Calibration and Scale Estimation
"""

import unittest
import numpy as np
from core.calibration import CardCalibrator
from core.scale_estimator import ScaleEstimator
from utils.image_utils import generate_roomalign_calibration_card


class TestCalibration(unittest.TestCase):

    def setUp(self):
        self.calibrator = CardCalibrator()
        self.scale_estimator = ScaleEstimator()

    def test_aruco_card_detection_and_scale(self):
        """Tests that the generated RoomAlign card has 4 readable ArUco markers and produces valid scale."""
        card_img = generate_roomalign_calibration_card()
        self.assertIsNotNone(card_img)
        self.assertEqual(len(card_img.shape), 3)

        result = self.calibrator.calibrate(card_img)
        self.assertTrue(result.success, f"Calibration failed: {result.message}")
        self.assertIn(0, result.detected_marker_ids)
        self.assertIn(1, result.detected_marker_ids)
        self.assertIn(2, result.detected_marker_ids)
        self.assertIn(3, result.detected_marker_ids)
        self.assertGreater(result.scale_px_per_cm, 0.0)
        self.assertGreaterEqual(result.confidence, 0.70)
        self.assertIsNotNone(result.homography)

    def test_missing_marker_validation(self):
        """Verifies that an image with missing markers fails gracefully with diagnostic message."""
        blank_img = np.ones((500, 500, 3), dtype=np.uint8) * 255
        res = self.calibrator.calibrate(blank_img)
        self.assertFalse(res.success)
        self.assertIn("No ArUco markers detected", res.message)

    def test_known_reference_scale(self):
        """Tests Method B: deriving physical scale from a 90 cm door opening."""
        # 90 cm door spanning 270 pixels in image -> 3.0 px/cm (0.3333 cm/px)
        est = self.scale_estimator.estimate_from_known_reference(pixel_extent=270.0, known_dimension_cm=90.0)
        self.assertEqual(round(est.scale_px_per_cm, 1), 3.0)
        self.assertEqual(round(est.scale_cm_per_px, 3), 0.333)
        self.assertGreater(est.confidence, 0.8)


if __name__ == "__main__":
    unittest.main()
