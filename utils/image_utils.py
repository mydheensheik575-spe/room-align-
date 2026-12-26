"""
RoomAlign AI - Image and Calibration Card Utilities
Generates the printable RoomAlign Calibration Card with real OpenCV ArUco markers (DICT_4X4_50, IDs 0, 1, 2, 3),
reference ruler markings, and orientation guides.
"""

import os
import math
from typing import Optional, Tuple
import numpy as np

try:
    import cv2
    from cv2 import aruco
except ImportError:
    cv2 = None
    aruco = None

from PIL import Image, ImageDraw, ImageFont


def generate_aruco_marker(marker_id: int, size_px: int = 160) -> np.ndarray:
    """Generates an authentic OpenCV ArUco marker image from DICT_4X4_50."""
    if cv2 is None or aruco is None:
        # Fallback dummy pattern
        img = np.ones((size_px, size_px), dtype=np.uint8) * 255
        cv2_dummy = np.zeros((size_px - 20, size_px - 20), dtype=np.uint8)
        img[10:-10, 10:-10] = cv2_dummy
        return img

    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    if hasattr(aruco, 'generateImageMarker'):
        marker_img = aruco.generateImageMarker(dictionary, marker_id, size_px)
    else:
        marker_img = aruco.drawMarker(dictionary, marker_id, size_px)
    return marker_img


def generate_roomalign_calibration_card(width_px: int = 1240, height_px: int = 1754) -> np.ndarray:
    """
    Synthesizes the authentic printable A4 RoomAlign Calibration Card (matching standard A4 ratio 1:1.414).
    Contains:
    - 4 real ArUco markers (DICT_4X4_50, IDs 0, 1, 2, 3)
    - 15 cm reference scale ruler
    - Calibration instructions and alignment marks
    """
    # Create white canvas
    canvas = np.ones((height_px, width_px, 3), dtype=np.uint8) * 255
    margin = 80
    marker_size = 180

    # 1. Generate 4 ArUco markers
    m0 = generate_aruco_marker(0, marker_size)  # Top-Left
    m1 = generate_aruco_marker(1, marker_size)  # Top-Right
    m2 = generate_aruco_marker(2, marker_size)  # Bottom-Left
    m3 = generate_aruco_marker(3, marker_size)  # Bottom-Right

    # Convert 1-channel to 3-channel
    def to_bgr(m):
        return cv2.cvtColor(m, cv2.COLOR_GRAY2BGR) if cv2 else np.stack([m]*3, axis=-1)

    m0_bgr = to_bgr(m0)
    m1_bgr = to_bgr(m1)
    m2_bgr = to_bgr(m2)
    m3_bgr = to_bgr(m3)

    # Place markers at corners
    # Top-Left (ID 0)
    canvas[margin + 120 : margin + 120 + marker_size, margin : margin + marker_size] = m0_bgr
    # Top-Right (ID 1)
    canvas[margin + 120 : margin + 120 + marker_size, width_px - margin - marker_size : width_px - margin] = m1_bgr
    # Bottom-Left (ID 2)
    canvas[height_px - margin - marker_size - 100 : height_px - margin - 100, margin : margin + marker_size] = m2_bgr
    # Bottom-Right (ID 3)
    canvas[height_px - margin - marker_size - 100 : height_px - margin - 100, width_px - margin - marker_size : width_px - margin] = m3_bgr

    # Draw outer bounding box border
    if cv2 is not None:
        cv2.rectangle(canvas, (margin - 20, margin + 80), (width_px - margin + 20, height_px - margin - 60), (0, 0, 0), 2)

        # 2. Header text
        cv2.putText(canvas, "ROOMALIGN CALIBRATION CARD", (width_px // 2 - 380, margin + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, "Computer Vision Reference * Print at 100% scale * Do not resize",
                    (width_px // 2 - 300, margin + 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 2, cv2.LINE_AA)

        # 3. Center instructions
        cv2.putText(canvas, "PLACE THIS CARD BESIDE THE OBJECT",
                    (width_px // 2 - 330, height_px // 2 - 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.05, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, "Keep the card flat and visible in the same plane as the furniture.",
                    (width_px // 2 - 310, height_px // 2 - 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (70, 70, 70), 2, cv2.LINE_AA)
        cv2.putText(canvas, "The four ArUco markers help estimate scale and perspective.",
                    (width_px // 2 - 270, height_px // 2 - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (70, 70, 70), 2, cv2.LINE_AA)

        # 4. 15 cm reference scale ruler
        ruler_w = 750
        ruler_x = (width_px - ruler_w) // 2
        ruler_y = height_px // 2 + 10
        ruler_h = 50

        cv2.putText(canvas, "15 cm REFERENCE SCALE", (width_px // 2 - 140, ruler_y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)

        # Ruler box
        cv2.rectangle(canvas, (ruler_x, ruler_y), (ruler_x + ruler_w, ruler_y + ruler_h), (0, 0, 0), 2)

        # 15 tick marks
        tick_step = ruler_w / 15.0
        for tick in range(16):
            tx = int(ruler_x + tick * tick_step)
            th = ruler_h if (tick % 5 == 0) else (ruler_h // 2)
            cv2.line(canvas, (tx, ruler_y), (tx, ruler_y + th), (0, 0, 0), 2)
            cv2.putText(canvas, str(tick), (tx - 5, ruler_y + ruler_h + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        # 5. Orientation indicators
        cv2.putText(canvas, "^ TOP", (width_px // 2 - 180, height_px // 2 + 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, "BOTTOM v", (width_px // 2 + 60, height_px // 2 + 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)

        # 6. Footer metadata
        cv2.putText(canvas, "Known physical size * Perspective reference * Object dimension estimation",
                    (width_px // 2 - 340, height_px - margin - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 2, cv2.LINE_AA)

    return canvas
