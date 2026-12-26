"""
RoomAlign AI - Furniture Detection & Dimension Estimation Engine
Detects furniture items from photos, estimates physical dimensions using
either the RoomAlign Calibration Card or room scale, classifies object category
by bounding-box aspect ratio, and reports honest measurement provenance.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, List
import numpy as np

from core.spatial_model import Furniture
from core.segmentation import FurnitureSegmenter
from core.calibration import CardCalibrator
from config import FURNITURE_PRESETS


@dataclass
class DetectionResult:
    """Diagnostic report for furniture detection and scale estimation."""
    success: bool
    furniture: Optional[Furniture] = None
    classified_category: str = "Unknown"
    # None when no calibrated probability exists (e.g. heuristic aspect-ratio estimate).
    confidence: Optional[float] = None
    estimated_width_cm: float = 0.0
    estimated_depth_cm: float = 0.0
    estimated_height_cm: float = 0.0
    is_depth_estimated: bool = True
    calibration_used: str = "None"
    measurement_sources: Dict[str, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    annotated_front: Optional[np.ndarray] = None
    annotated_side: Optional[np.ndarray] = None
    message: str = ""


class FurnitureDetector:
    """Performs Computer Vision segmentation and approximate dimensional estimation for furniture."""

    def __init__(self):
        self.segmenter = FurnitureSegmenter()
        self.card_calibrator = CardCalibrator()

    def _infer_category_from_aspect(self, aspect_ratio: float, height_ratio: float) -> str:
        """
        Roughly guesses furniture category from 2D aspect ratio (width / height).
        This is a heuristic, not a trained object detector.
        """
        if aspect_ratio >= 1.8:
            return "Sofa"
        elif aspect_ratio >= 1.4:
            return "Work Desk"
        elif aspect_ratio <= 0.65:
            return "Wardrobe" if height_ratio > 0.6 else "Bookshelf"
        elif 0.8 <= aspect_ratio <= 1.25:
            return "Armchair"
        elif 1.25 < aspect_ratio < 1.4:
            return "Coffee Table"
        return "Table"

    def detect_and_measure(self, front_image_np: Optional[np.ndarray],
                           side_image_np: Optional[np.ndarray] = None,
                           user_label: Optional[str] = None,
                           given_scale_px_per_cm: Optional[float] = None,
                           manual_dimensions: Optional[Tuple[float, float, float]] = None,
                           input_is_bgr: bool = False) -> DetectionResult:
        """
        Main pipeline:
        1. If manual_dimensions provided, stores verified user-entered values.
        2. Otherwise checks for RoomAlign Calibration Card in front image.
        3. Segments foreground contour (returns success=False if segmentation fails).
        4. Estimates physical (W, D, H) in cm and tags each source honestly.
        """
        if manual_dimensions:
            w_cm, d_cm, h_cm = manual_dimensions
            if w_cm <= 0 or d_cm <= 0 or h_cm <= 0:
                return DetectionResult(
                    success=False,
                    message="Manual dimensions must all be positive numbers (cm)."
                )
            cat = user_label or "Custom Furniture"
            preset = FURNITURE_PRESETS.get(cat, {})
            furn = Furniture(
                id=f"furn_{cat.lower().replace(' ', '_')}",
                name=cat,
                width=round(w_cm, 1),
                depth=round(d_cm, 1),
                height=round(h_cm, 1),
                category=preset.get("category", "general"),
                color=preset.get("color", "#3B82F6"),
                confidence=None,
                source="manual",
                clearance_front=preset.get("clearance_front", 40.0),
                wall_preference=preset.get("wall_preference", True)
            )
            return DetectionResult(
                success=True,
                furniture=furn,
                classified_category=cat,
                confidence=None,
                estimated_width_cm=w_cm,
                estimated_depth_cm=d_cm,
                estimated_height_cm=h_cm,
                is_depth_estimated=False,
                calibration_used="User Manual Dimensions",
                measurement_sources={"width": "manual", "depth": "manual", "height": "manual", "category": "manual"},
                message=f"Manual dimensions saved: {w_cm}x{d_cm}x{h_cm} cm."
            )

        # Validate front image
        if front_image_np is None or not isinstance(front_image_np, np.ndarray) or front_image_np.size == 0:
            return DetectionResult(
                success=False,
                message="No valid front image provided. Please upload a photo or enter dimensions manually."
            )

        warnings: List[str] = []

        # Step 1: Detect calibration card if present
        calib_res = self.card_calibrator.calibrate(front_image_np, input_is_bgr=input_is_bgr)
        active_scale: Optional[float] = None
        scale_conf: Optional[float] = None
        scale_source = "estimated_heuristic"
        calib_type = "Uncalibrated Image-Height Heuristic"

        if calib_res.success and calib_res.scale_px_per_cm > 0:
            active_scale = calib_res.scale_px_per_cm
            scale_conf = calib_res.confidence
            scale_source = "calibrated_card"
            calib_type = "RoomAlign Calibration Card (ArUco 4x4)"
        elif given_scale_px_per_cm and given_scale_px_per_cm > 0:
            active_scale = given_scale_px_per_cm
            scale_source = "room_scale"
            calib_type = "Room Scale Reference (Verify Distance)"
            warnings.append(
                "No calibration card detected inside this furniture photo; reusing the room scale. "
                "Distances may differ, so treat measurements as estimates."
            )
        else:
            h_img = front_image_np.shape[0]
            active_scale = max(2.0, h_img / 240.0)
            warnings.append(
                "No calibration card or room scale available. Using a rough image-height assumption "
                f"({active_scale:.2f} px/cm). Measurements are NOT reliable — verify or enter manually."
            )

        # Step 2: Segment front image
        seg_front = self.segmenter.segment(front_image_np, input_is_bgr=input_is_bgr)
        if not seg_front.success:
            return DetectionResult(
                success=False,
                annotated_front=seg_front.annotated_image,
                calibration_used=calib_type,
                warnings=warnings,
                message=seg_front.message or "Could not isolate furniture contour. Please enter dimensions manually."
            )

        bx, by, bw, bh = seg_front.bounding_box
        w_cm = round(max(30.0, min(300.0, bw / active_scale)), 1)
        h_cm = round(max(30.0, min(240.0, bh / active_scale)), 1)

        # Step 3: Depth estimation (side photo vs preset/heuristic)
        d_cm = 0.0
        is_depth_estimated = True
        depth_source = "estimated_heuristic"
        annotated_side = None

        if side_image_np is not None and isinstance(side_image_np, np.ndarray) and side_image_np.size > 0:
            seg_side = self.segmenter.segment(side_image_np, input_is_bgr=input_is_bgr)
            if seg_side.success:
                _, _, sbw, _ = seg_side.bounding_box
                d_cm = round(max(30.0, min(240.0, sbw / active_scale)), 1)
                is_depth_estimated = False
                depth_source = scale_source
                annotated_side = seg_side.annotated_image
            else:
                warnings.append("Side image contour failed; depth was estimated instead.")

        # Step 4: Category heuristic (unless user supplied a label)
        aspect_ratio = seg_front.aspect_ratio
        h_ratio = bh / max(1, front_image_np.shape[0])
        if user_label:
            inferred_cat = user_label
            cat_source = "manual"
        else:
            inferred_cat = self._infer_category_from_aspect(aspect_ratio, h_ratio)
            cat_source = "estimated_heuristic"
            warnings.append(
                f"Category '{inferred_cat}' was guessed from 2D aspect ratio ({aspect_ratio}) — "
                "not a trained object detector. Please confirm or edit manually."
            )

        preset = FURNITURE_PRESETS.get(inferred_cat, {})
        if is_depth_estimated:
            if "depth" in preset:
                d_cm = float(preset["depth"])
                depth_source = "preset_default"
                warnings.append(f"Depth ({d_cm:.0f} cm) uses the '{inferred_cat}' preset default (no side view provided).")
            else:
                d_cm = round(w_cm * 0.55, 1)
                depth_source = "estimated_heuristic"
                warnings.append(f"Depth ({d_cm:.0f} cm) is estimated as 55% of width (no side view provided).")

        color = preset.get("color", "#3B82F6")
        wall_pref = preset.get("wall_preference", True)

        # Only report a numeric confidence if it came directly from ArUco calibration geometry.
        conf = round(scale_conf, 2) if scale_conf is not None else None

        furn = Furniture(
            id=f"furn_{inferred_cat.lower().replace(' ', '_')}_{int(w_cm)}",
            name=inferred_cat,
            width=w_cm,
            depth=d_cm,
            height=h_cm,
            category=preset.get("category", "general"),
            color=color,
            confidence=conf,
            source=scale_source,
            clearance_front=preset.get("clearance_front", 40.0),
            wall_preference=wall_pref
        )

        conf_text = f" | Scale conf: {int(conf * 100)}%" if conf is not None else " | Scale conf: N/A (uncalibrated)"
        msg = (
            f"Estimated {inferred_cat} ({cat_source}): ~{w_cm} cm (W) x {d_cm} cm (D) x {h_cm} cm (H) "
            f"[{calib_type}{conf_text}]. Please verify dimensions."
        )

        return DetectionResult(
            success=True,
            furniture=furn,
            classified_category=inferred_cat,
            confidence=conf,
            estimated_width_cm=w_cm,
            estimated_depth_cm=d_cm,
            estimated_height_cm=h_cm,
            is_depth_estimated=is_depth_estimated,
            calibration_used=calib_type,
            measurement_sources={
                "width": scale_source,
                "height": scale_source,
                "depth": depth_source,
                "category": cat_source
            },
            warnings=warnings,
            annotated_front=seg_front.annotated_image,
            annotated_side=annotated_side,
            message=msg
        )
