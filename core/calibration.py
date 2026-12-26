"""
RoomAlign AI - ArUco Calibration and Homography Engine
Detects the RoomAlign Calibration Card (OpenCV ArUco DICT_4X4_50, IDs 0, 1, 2, 3),
computes perspective homography, rectifies images, and derives physical scale (px/cm).
"""

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any, List
import numpy as np

# We import cv2 dynamically or use fallback if cv2 is loading
try:
    import cv2
    from cv2 import aruco
except ImportError:
    cv2 = None
    aruco = None

from config import CalibrationConfig, DEFAULT_CALIBRATION


@dataclass
class CalibrationResult:
    """Detailed output of calibration card analysis."""
    success: bool
    scale_px_per_cm: float = 0.0
    scale_cm_per_px: float = 0.0
    confidence: float = 0.0  # 0.0 to 1.0
    detected_marker_ids: List[int] = field(default_factory=list)
    missing_marker_ids: List[int] = field(default_factory=list)
    homography: Optional[np.ndarray] = None
    rectified_image: Optional[np.ndarray] = None
    annotated_image: Optional[np.ndarray] = None
    perspective_skew_deg: float = 0.0
    message: str = ""


class CardCalibrator:
    """Detects RoomAlign Calibration Card and calculates physical scale."""

    def __init__(self, config: CalibrationConfig = DEFAULT_CALIBRATION):
        self.config = config
        self.expected_ids = set(config.marker_ids)
        self.dist_x_cm = config.card_marker_dist_x_cm
        self.dist_y_cm = config.card_marker_dist_y_cm

    def _get_aruco_detector(self):
        """Initializes OpenCV ArUco detector supporting modern and legacy OpenCV versions."""
        if cv2 is None or aruco is None:
            return None, None
        
        # OpenCV DICT_4X4_50
        dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
        
        # Handle OpenCV 4.7+ vs older versions
        if hasattr(aruco, 'ArucoDetector'):
            params = aruco.DetectorParameters()
            # Refine corner detection for sub-pixel accuracy
            params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
            detector = aruco.ArucoDetector(dictionary, params)
            return detector, dictionary
        else:
            params = aruco.DetectorParameters_create()
            params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
            return (dictionary, params), dictionary

    def calibrate(self, image_np: np.ndarray, input_is_bgr: bool = False) -> CalibrationResult:
        """
        Runs ArUco detection on image_np (RGB by default, or BGR when input_is_bgr=True),
        extracts markers 0, 1, 2, 3, computes planar homography, and returns physical scale.
        Annotated and rectified images are returned in the same channel order as input.
        """
        if cv2 is None:
            return CalibrationResult(
                success=False,
                message="OpenCV is currently not loaded. Please wait for dependencies."
            )

        if image_np is None or not isinstance(image_np, np.ndarray) or image_np.size == 0:
            return CalibrationResult(success=False, message="Empty image provided.")

        if image_np.ndim == 2:
            gray = image_np
            img_bgr = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
        elif image_np.ndim == 3 and image_np.shape[2] == 4:
            code = cv2.COLOR_BGRA2BGR if input_is_bgr else cv2.COLOR_RGBA2BGR
            img_bgr = cv2.cvtColor(image_np, code)
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        elif image_np.ndim == 3 and image_np.shape[2] == 3:
            img_bgr = image_np.copy() if input_is_bgr else cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        else:
            return CalibrationResult(success=False, message="Unsupported image format.")

        annotated = img_bgr.copy()

        detector_obj, dictionary = self._get_aruco_detector()
        if detector_obj is None:
            return CalibrationResult(success=False, message="Failed to initialize ArUco detector.")

        # Detect markers
        if hasattr(aruco, 'ArucoDetector'):
            corners, ids, rejected = detector_obj.detectMarkers(gray)
        else:
            dict_ref, params_ref = detector_obj
            corners, ids, rejected = aruco.detectMarkers(gray, dict_ref, parameters=params_ref)

        if ids is None or len(ids) == 0:
            annotated_out = annotated if input_is_bgr else cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            return CalibrationResult(
                success=False,
                message="No ArUco markers detected. Ensure the RoomAlign Calibration Card is clearly visible and well-lit.",
                annotated_image=annotated_out
            )

        detected_ids = [int(i) for i in ids.flatten()]
        # Draw detected markers on annotated image
        try:
            aruco.drawDetectedMarkers(annotated, corners, ids)
        except Exception:
            pass

        # Map marker ID to center point
        marker_centers: Dict[int, Tuple[float, float]] = {}
        for idx, m_id in enumerate(detected_ids):
            c = corners[idx][0]  # 4 corners of marker
            cx = float(np.mean(c[:, 0]))
            cy = float(np.mean(c[:, 1]))
            marker_centers[m_id] = (cx, cy)

        missing = [mid for mid in self.expected_ids if mid not in marker_centers]
        if missing:
            annotated_out = annotated if input_is_bgr else cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            return CalibrationResult(
                success=False,
                detected_marker_ids=detected_ids,
                missing_marker_ids=missing,
                annotated_image=annotated_out,
                message=f"Missing markers: {missing}. All 4 markers (IDs 0, 1, 2, 3) are required for full perspective calibration."
            )

        # We have all 4 markers:
        # ID 0: Top-Left
        # ID 1: Top-Right
        # ID 2: Bottom-Left
        # ID 3: Bottom-Right
        p0 = marker_centers[0]
        p1 = marker_centers[1]
        p2 = marker_centers[2]
        p3 = marker_centers[3]

        # Connect markers with reference lines
        cv2.line(annotated, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (0, 255, 0), 2)
        cv2.line(annotated, (int(p1[0]), int(p1[1])), (int(p3[0]), int(p3[1])), (0, 255, 0), 2)
        cv2.line(annotated, (int(p3[0]), int(p3[1])), (int(p2[0]), int(p2[1])), (0, 255, 0), 2)
        cv2.line(annotated, (int(p2[0]), int(p2[1])), (int(p0[0]), int(p0[1])), (0, 255, 0), 2)

        # Source coordinates in image
        src_pts = np.array([p0, p1, p3, p2], dtype=np.float32)

        # Destination coordinates in physical metric space (scaled for rectification)
        # Using 50 px/cm target for rectified view
        target_res = 50.0  # px/cm
        dst_w = self.dist_x_cm * target_res
        dst_h = self.dist_y_cm * target_res
        dst_pts = np.array([
            [0.0, 0.0],
            [dst_w, 0.0],
            [dst_w, dst_h],
            [0.0, dst_h]
        ], dtype=np.float32)

        # Perspective Homography Matrix
        H = cv2.getPerspectiveTransform(src_pts, dst_pts)
        rectified_bgr = cv2.warpPerspective(img_bgr, H, (int(dst_w), int(dst_h)))
        rectified_out = rectified_bgr if input_is_bgr else cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2RGB)
        annotated_out = annotated if input_is_bgr else cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        # Calculate pixel distances in image plane
        dx_top = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        dx_bottom = math.hypot(p3[0] - p2[0], p3[1] - p2[1])
        dy_left = math.hypot(p2[0] - p0[0], p2[1] - p0[1])
        dy_right = math.hypot(p3[0] - p1[0], p3[1] - p1[1])

        avg_dx = (dx_top + dx_bottom) / 2.0
        avg_dy = (dy_left + dy_right) / 2.0

        scale_x = avg_dx / self.dist_x_cm
        scale_y = avg_dy / self.dist_y_cm
        scale_px_per_cm = (scale_x + scale_y) / 2.0
        scale_cm_per_px = 1.0 / max(1e-5, scale_px_per_cm)

        # Perspective skew evaluation
        # Compare top vs bottom width ratio
        skew_ratio = abs(dx_top - dx_bottom) / max(1.0, avg_dx)
        skew_deg = math.degrees(math.atan(skew_ratio))

        # Confidence calculation
        # Higher if top and bottom are parallel, left and right are parallel
        parallel_x_score = max(0.0, 1.0 - skew_ratio)
        skew_y_ratio = abs(dy_left - dy_right) / max(1.0, avg_dy)
        parallel_y_score = max(0.0, 1.0 - skew_y_ratio)
        confidence = round(float(0.5 * parallel_x_score + 0.5 * parallel_y_score), 2)

        msg = f"Calibration successful! Scale: {round(scale_px_per_cm, 2)} px/cm ({round(scale_cm_per_px, 4)} cm/px). Confidence: {int(confidence*100)}%."

        return CalibrationResult(
            success=True,
            scale_px_per_cm=round(scale_px_per_cm, 3),
            scale_cm_per_px=round(scale_cm_per_px, 4),
            confidence=confidence,
            detected_marker_ids=detected_ids,
            homography=H,
            rectified_image=rectified_out,
            annotated_image=annotated_out,
            perspective_skew_deg=round(skew_deg, 1),
            message=msg
        )
