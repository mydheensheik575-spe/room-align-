"""
RoomAlign AI - Scale Estimation Engine
Provides dual-mode physical scale calibration:
1. RoomAlign Calibration Card (ArUco DICT_4X4_50 marker homography)
2. Known Physical Reference Measurement (e.g. Standard Door width = 90 cm)
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any
import numpy as np
from core.calibration import CardCalibrator, CalibrationResult


@dataclass
class ScaleEstimate:
    """Estimated pixel-to-real-world scale with confidence metrics."""
    scale_px_per_cm: float
    scale_cm_per_px: float
    confidence: float  # 0.0 to 1.0
    method: str  # 'calibration_card', 'reference_dimension', 'manual'
    reference_name: str
    message: str


class ScaleEstimator:
    """Estimates real-world dimensions and pixels-per-centimeter ratio."""

    def __init__(self):
        self.card_calibrator = CardCalibrator()

    def estimate_from_card(self, image_np: np.ndarray) -> Tuple[Optional[ScaleEstimate], CalibrationResult]:
        """Method A: Uses RoomAlign Calibration Card ArUco detection."""
        res = self.card_calibrator.calibrate(image_np)
        if res.success:
            est = ScaleEstimate(
                scale_px_per_cm=res.scale_px_per_cm,
                scale_cm_per_px=res.scale_cm_per_px,
                confidence=res.confidence,
                method="calibration_card",
                reference_name="RoomAlign Calibration Card (ArUco 4x4)",
                message=f"Calibrated via ArUco card ({res.scale_px_per_cm:.2f} px/cm, {int(res.confidence*100)}% conf)"
            )
            return est, res
        return None, res

    def estimate_from_known_reference(self, pixel_extent: float,
                                      known_dimension_cm: float,
                                      reference_name: str = "Door Width (90cm)",
                                      base_confidence: float = 0.85) -> ScaleEstimate:
        """
        Method B: Derives scale from a detected or manually marked physical reference
        such as a standard 90 cm door opening.
        """
        if known_dimension_cm <= 0 or pixel_extent <= 0:
            return ScaleEstimate(
                scale_px_per_cm=1.0,
                scale_cm_per_px=1.0,
                confidence=0.1,
                method="fallback",
                reference_name=reference_name,
                message="Invalid reference measurements."
            )

        px_per_cm = pixel_extent / known_dimension_cm
        cm_per_px = 1.0 / px_per_cm

        # Reduce confidence if pixel extent is tiny (poor resolution)
        confidence = base_confidence
        if pixel_extent < 50:
            confidence *= 0.7
        elif pixel_extent > 400:
            confidence = min(0.92, confidence * 1.05)

        return ScaleEstimate(
            scale_px_per_cm=round(px_per_cm, 3),
            scale_cm_per_px=round(cm_per_px, 4),
            confidence=round(confidence, 2),
            method="reference_dimension",
            reference_name=reference_name,
            message=f"Estimated scale: {cm_per_px:.4f} cm/pixel ({px_per_cm:.2f} px/cm) from {reference_name}."
        )
