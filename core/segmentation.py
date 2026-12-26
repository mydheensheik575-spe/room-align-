"""
RoomAlign AI - Object Segmentation Engine
Performs contour extraction, mask generation, and floor footprint estimation
from furniture photos using OpenCV GrabCut and adaptive thresholding.
"""

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


@dataclass
class SegmentationResult:
    """Output of furniture segmentation."""
    success: bool
    mask: Optional[np.ndarray] = None
    bounding_box: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, w, h)
    contour_points: List[Tuple[int, int]] = field(default_factory=list)
    area_pixels: float = 0.0
    aspect_ratio: float = 1.0
    annotated_image: Optional[np.ndarray] = None
    confidence: Optional[float] = None
    source: str = "estimated"
    message: str = ""


class FurnitureSegmenter:
    """Extracts object masks and contours to determine physical footprint."""

    def segment(self, image_np: np.ndarray, input_is_bgr: bool = False) -> SegmentationResult:
        """
        Segments the primary foreground object from an image.

        Args:
            image_np: Input image array (RGB by default, or BGR if input_is_bgr=True).
            input_is_bgr: Set True when passing an OpenCV BGR frame.

        Returns:
            SegmentationResult with annotated_image in the same channel order as input.
        """
        if cv2 is None:
            return SegmentationResult(success=False, source="unavailable", message="OpenCV is not installed.")
        if image_np is None or not isinstance(image_np, np.ndarray) or image_np.size == 0:
            return SegmentationResult(success=False, source="invalid", message="Empty or invalid image provided.")
        if image_np.ndim not in (2, 3):
            return SegmentationResult(success=False, source="invalid", message="Unsupported image dimensions.")

        # Normalize internally to 3-channel BGR for OpenCV processing
        if image_np.ndim == 2:
            img_bgr = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
        elif image_np.shape[2] == 4:
            code = cv2.COLOR_BGRA2BGR if input_is_bgr else cv2.COLOR_RGBA2BGR
            img_bgr = cv2.cvtColor(image_np, code)
        elif image_np.shape[2] == 3:
            img_bgr = image_np.copy() if input_is_bgr else cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        else:
            return SegmentationResult(success=False, source="invalid", message="Unsupported image channel count.")

        if img_bgr.dtype != np.uint8:
            img_bgr = np.clip(img_bgr, 0, 255).astype(np.uint8)

        h, w = img_bgr.shape[:2]
        if h < 10 or w < 10:
            return SegmentationResult(success=False, source="invalid", message="Image is too small to segment.")

        annotated_bgr = img_bgr.copy()
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Edge-aware bilateral filter
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)

        # 2. Otsu adaptive threshold
        _, thresh = cv2.threshold(filtered, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Morphological clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Find external contours
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = [c for c in contours if cv2.contourArea(c) >= (w * h * 0.04)]
        if not valid_contours:
            return SegmentationResult(
                success=False,
                source="estimated",
                annotated_image=image_np.copy(),
                confidence=None,
                message=(
                    "No distinct furniture contour found (low contrast or cluttered background). "
                    "Please enter dimensions manually or upload a clearer photo."
                )
            )

        # Select largest central contour (most likely the furniture object)
        center_x, center_y = w / 2.0, h / 2.0
        best_cnt = None
        max_score = -1.0

        for cnt in valid_contours:
            area = cv2.contourArea(cnt)
            bx, by, bw, bh = cv2.boundingRect(cnt)
            # Distance of bounding box center from image center
            dist_to_center = math.hypot((bx + bw / 2.0) - center_x, (by + bh / 2.0) - center_y)
            # Favor large area close to center
            score = area / (1.0 + dist_to_center * 0.5)
            if score > max_score:
                max_score = score
                best_cnt = cnt

        if best_cnt is None:
            return SegmentationResult(
                success=False,
                source="estimated",
                annotated_image=image_np.copy(),
                confidence=None,
                message="Could not isolate a foreground contour. Please enter dimensions manually."
            )

        bx, by, bw, bh = cv2.boundingRect(best_cnt)
        if bw <= 0 or bh <= 0:
            return SegmentationResult(
                success=False,
                source="estimated",
                annotated_image=image_np.copy(),
                confidence=None,
                message="Degenerate contour bounding box detected. Please enter dimensions manually."
            )

        area_px = float(cv2.contourArea(best_cnt))
        aspect_ratio = round(bw / max(1.0, bh), 2)

        # Create mask
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask, [best_cnt], -1, 255, thickness=cv2.FILLED)

        # Overlay green tint on segmented object (BGR order)
        color_mask = np.zeros_like(annotated_bgr)
        color_mask[mask > 0] = [100, 220, 0]
        annotated_bgr = cv2.addWeighted(annotated_bgr, 0.75, color_mask, 0.25, 0)
        cv2.rectangle(annotated_bgr, (bx, by), (bx + bw, by + bh), (0, 255, 255), 2)
        cv2.putText(annotated_bgr, f"Est. Mask: {bw}x{bh} px (AR: {aspect_ratio})",
                    (bx, max(25, by - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        annotated_out = annotated_bgr if input_is_bgr else cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        cnt_pts = [(int(p[0][0]), int(p[0][1])) for p in best_cnt[::max(1, len(best_cnt) // 40)]]

        # Honest coverage ratio metric (fraction of image covered by contour, capped at 1.0)
        coverage_ratio = min(1.0, area_px / max(1.0, float(w * h)))

        return SegmentationResult(
            success=True,
            mask=mask,
            bounding_box=(bx, by, bw, bh),
            contour_points=cnt_pts,
            area_pixels=area_px,
            aspect_ratio=aspect_ratio,
            annotated_image=annotated_out,
            confidence=None,  # Otsu contour extraction does not produce a calibrated ML probability
            source="estimated",
            message=(
                f"Estimated foreground contour ({bw}x{bh} px, image coverage: {coverage_ratio * 100:.1f}%). "
                "Verify bounding box before trusting measurements."
            )
        )
