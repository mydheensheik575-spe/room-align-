"""
RoomAlign AI - Perspective Layout Overlay Engine
Projects optimized furniture placements and door/window zones directly onto
the user's captured room photograph using camera perspective homography.
"""

from typing import Optional, List, Tuple
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from core.spatial_model import Room, Furniture, LayoutEvaluation


def create_perspective_overlay(room_image_np: np.ndarray,
                               room: Room,
                               layout: LayoutEvaluation,
                               input_is_bgr: bool = False,
                               floor_polygon_px: Optional[List[List[int]]] = None) -> np.ndarray:
    """
    Warps the 2D layout arrangement into the camera perspective view of the room photo.
    Uses the analyzed `floor_polygon_px` ([NW, NE, SE, SW]) when available instead of a fixed trapezoid.

    Args:
        room_image_np: Room image array (RGB by default, or BGR if input_is_bgr=True).
        room: Room model in centimeters.
        layout: Evaluated furniture layout to project.
        input_is_bgr: Set True if passing an OpenCV BGR frame.
        floor_polygon_px: Optional [NW, NE, SE, SW] image-space floor quad from RoomAnalyzer.

    Returns:
        Overlay image in the same channel order as input.
    """
    if cv2 is None or room_image_np is None or not isinstance(room_image_np, np.ndarray) or room_image_np.size == 0:
        return room_image_np

    if room_image_np.ndim == 2:
        overlay_img = cv2.cvtColor(room_image_np, cv2.COLOR_GRAY2BGR)
    elif room_image_np.ndim == 3 and room_image_np.shape[2] == 4:
        code = cv2.COLOR_BGRA2BGR if input_is_bgr else cv2.COLOR_RGBA2BGR
        overlay_img = cv2.cvtColor(room_image_np, code)
    elif room_image_np.ndim == 3 and room_image_np.shape[2] == 3:
        overlay_img = room_image_np.copy() if input_is_bgr else cv2.cvtColor(room_image_np, cv2.COLOR_RGB2BGR)
    else:
        return room_image_np

    h, w = overlay_img.shape[:2]

    # Use actual detected floor polygon when provided; otherwise fallback trapezoid
    if floor_polygon_px and len(floor_polygon_px) == 4:
        img_floor_pts = np.array(floor_polygon_px, dtype=np.float32)
        overlay_tag = "Analyzed Floor"
    else:
        floor_top_y = int(h * 0.58)
        floor_bottom_y = int(h * 0.96)
        img_floor_pts = np.array([
            [int(w * 0.22), floor_top_y],       # Top-Left (North-West)
            [int(w * 0.78), floor_top_y],       # Top-Right (North-East)
            [int(w * 0.94), floor_bottom_y],    # Bottom-Right (South-East)
            [int(w * 0.06), floor_bottom_y]     # Bottom-Left (South-West)
        ], dtype=np.float32)
        overlay_tag = "Approx. Trapezoid"

    # 4 metric corners in Room coordinates [x, y]
    # Note: South is y=0, North is y=room.length
    metric_corners = np.array([
        [0.0, room.length],         # North-West
        [room.width, room.length],  # North-East
        [room.width, 0.0],          # South-East
        [0.0, 0.0]                  # South-West
    ], dtype=np.float32)

    # Compute metric-to-camera-perspective Homography
    H, _ = cv2.findHomography(metric_corners, img_floor_pts)
    if H is None:
        return overlay_img if input_is_bgr else cv2.cvtColor(overlay_img, cv2.COLOR_BGR2RGB)

    # Draw semi-transparent floor boundary in perspective (BGR: slate #1E293B -> (59, 41, 30), cyan -> (255, 255, 0))
    floor_poly_int = img_floor_pts.astype(np.int32).reshape((-1, 1, 2))
    tint = overlay_img.copy()
    cv2.fillPoly(tint, [floor_poly_int], (60, 45, 30))
    overlay_img = cv2.addWeighted(overlay_img, 0.7, tint, 0.3, 0)
    cv2.polylines(overlay_img, [floor_poly_int], isClosed=True, color=(255, 255, 0), thickness=2)

    # Project each furniture footprint
    for f in layout.placements:
        # Footprint 4 corners in metric coordinates
        poly_metric = np.array(f.footprint(), dtype=np.float32).reshape(-1, 1, 2)
        # Perspective transform into camera pixels
        poly_cam = cv2.perspectiveTransform(poly_metric, H)
        cam_pts = poly_cam.reshape(-1, 2).astype(np.int32)

        # Parse hex color to BGR
        hex_c = f.color.lstrip('#')
        rgb = tuple(int(hex_c[i:i+2], 16) for i in (0, 2, 4))
        bgr = (rgb[2], rgb[1], rgb[0])

        # Fill semi-transparent polygon
        f_tint = overlay_img.copy()
        cv2.fillPoly(f_tint, [cam_pts], bgr)
        overlay_img = cv2.addWeighted(overlay_img, 0.65, f_tint, 0.35, 0)
        cv2.polylines(overlay_img, [cam_pts], isClosed=True, color=(255, 255, 255), thickness=2)

        # Label in center
        center_metric = np.array([[[f.x, f.y]]], dtype=np.float32)
        center_cam = cv2.perspectiveTransform(center_metric, H).reshape(-1)
        cx, cy = int(center_cam[0]), int(center_cam[1])

        if 0 <= cx < w and 0 <= cy < h:
            cv2.circle(overlay_img, (cx, cy), 4, (255, 255, 255), -1)
            cv2.putText(overlay_img, f.name, (cx - 30, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

    # Title badge (BGR order: #0F172A -> (42, 23, 15), cyan #06B6D4 -> (212, 182, 6))
    cv2.rectangle(overlay_img, (20, 20), (min(w - 20, 560), 75), (42, 23, 15), -1)
    cv2.putText(overlay_img, f"RoomAlign AI ({overlay_tag}): {layout.name}", (30, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (212, 182, 6), 2, cv2.LINE_AA)

    return overlay_img if input_is_bgr else cv2.cvtColor(overlay_img, cv2.COLOR_BGR2RGB)
