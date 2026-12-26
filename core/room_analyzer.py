"""
RoomAlign AI - Deep Room Understanding & Spatial Geometry Engine
Uses lightweight, CPU-friendly OpenCV + NumPy + Shapely computer vision to analyze
actual room images WITHOUT fabricated AI detections or fake confidence numbers.

Extracts:
- Floor-wall boundary (horizontal Hough edges) & ceiling-wall boundary (if visible)
- Perspective / diagonal lines & robust vanishing-point estimate
- Floor region polygon & empty vs occupied floor mask (Lab color + edge deviation)
- Framed door & window candidates (rejecting full-wall bright false positives)
- Existing floor obstacles mapped into top-down room coordinates (cm)
- Available rectangular placement zones (Shapely geometric difference)
- Honest Analysis Report listing detected, estimated, default, and uncertain values

Color convention: RGB by default (input_is_bgr=False). Annotated output matches input.
"""

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from shapely.geometry import Polygon as ShapelyPolygon, box as shapely_box
    from shapely.ops import unary_union
except ImportError:
    ShapelyPolygon = None
    shapely_box = None
    unary_union = None

from core.spatial_model import Door, Furniture, Room, Window


@dataclass
class DetectedObject:
    """Honest representation of a visually segmented obstacle/object in a room image."""
    id: str
    category: str                  # e.g. 'tall_object_candidate', 'floor_obstacle'
    mobility: str                  # 'unknown' | 'likely_fixed' | 'likely_movable'
    bbox_px: List[int]             # [x, y, w, h]
    center_norm: List[float]       # [cx/w, cy/h]
    area_ratio_floor: float        # fraction of floor mask covered
    edge_density: float            # real measured Canny edge density in bbox
    width_cm: Optional[float] = None
    height_cm: Optional[float] = None
    depth_cm: Optional[float] = None
    room_xy_cm: Optional[List[float]] = None     # [center_x, center_y]
    room_footprint_cm: Optional[List[float]] = None  # [w_cm, d_cm]
    confidence: Optional[float] = None           # None (classical CV, not ML probability)
    source: str = "detected_cv"
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "mobility": self.mobility,
            "bbox_px": self.bbox_px,
            "center_norm": self.center_norm,
            "area_ratio_floor": round(self.area_ratio_floor, 3),
            "edge_density": round(self.edge_density, 3),
            "width_cm": self.width_cm,
            "height_cm": self.height_cm,
            "depth_cm": self.depth_cm,
            "room_xy_cm": self.room_xy_cm,
            "room_footprint_cm": self.room_footprint_cm,
            "confidence": self.confidence,
            "source": self.source,
            "note": self.note,
        }


@dataclass
class RoomDetectionResult:
    """Full diagnostic outputs from deep OpenCV room analysis."""
    success: bool
    room: Room
    # None means "not measured / unavailable" rather than a fabricated percentage.
    confidence_scores: Dict[str, Optional[float]] = field(default_factory=dict)
    value_sources: Dict[str, str] = field(default_factory=dict)
    annotated_frame: Optional[np.ndarray] = None
    detected_features: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    door_candidate_found: bool = False
    window_candidate_found: bool = False
    message: str = ""
    # Deep spatial understanding outputs
    floor_polygon_px: Optional[List[List[int]]] = None   # [NW, NE, SE, SW] in image px
    ceiling_y_px: Optional[int] = None
    floor_y_px: Optional[int] = None
    vanishing_point_px: Optional[List[int]] = None
    perspective_level: str = "unknown"
    detected_objects: List[DetectedObject] = field(default_factory=list)
    empty_floor_pct: Optional[float] = None
    occupied_floor_pct: Optional[float] = None
    placement_regions_cm: List[Dict[str, Any]] = field(default_factory=list)
    analysis_report: Dict[str, Any] = field(default_factory=dict)


def _line_intersection(l1: Tuple[float, float, float, float],
                       l2: Tuple[float, float, float, float]) -> Optional[Tuple[float, float]]:
    """Computes intersection point of two infinite 2D lines defined by segments."""
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return (px, py)


def _infer_wall_from_x(cx_norm: float, prefer_back: bool = True) -> str:
    """Maps normalized horizontal center in photo to approximate wall label."""
    if cx_norm < 0.28:
        return "west"
    if cx_norm > 0.72:
        return "east"
    return "north" if prefer_back else "south"


class RoomAnalyzer:
    """Performs lightweight, honest OpenCV geometric & spatial understanding on room images."""

    def __init__(self):
        pass

    def _compute_auto_canny(self, gray: np.ndarray) -> np.ndarray:
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        med = float(np.median(blur))
        lower = int(max(20, 0.66 * med))
        upper = int(min(240, max(60, 1.33 * med)))
        return cv2.Canny(blur, lower, upper)

    def _classify_lines(self, edges: np.ndarray, w: int, h: int):
        """Extracts and classifies Hough line segments into horizontal, vertical, diagonal."""
        raw = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=max(40, int(min(w, h) * 0.08)),
            minLineLength=max(40, int(min(w, h) * 0.14)),
            maxLineGap=25,
        )
        horiz, vert, diag_left, diag_right = [], [], [], []
        if raw is None:
            return horiz, vert, diag_left, diag_right

        for row in np.asarray(raw).reshape(-1, 4):
            x1, y1, x2, y2 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            dx, dy = x2 - x1, y2 - y1
            length = math.hypot(dx, dy)
            if length < 30:
                continue
            angle = math.degrees(math.atan2(dy, dx))
            # Normalize to [-90, 90]
            if angle > 90:
                angle -= 180
            elif angle < -90:
                angle += 180

            # Allow wider horizontal edge tolerance (floor-wall horizon spans >=55% of width)
            if (x_max_span := abs(x2 - x1)) and abs(angle) <= 10.0:
                horiz.append((x1, y1, x2, y2, length, (y1 + y2) / 2.0))
            elif abs(angle) >= 78.0:
                vert.append((x1, y1, x2, y2, length, (x1 + x2) / 2.0))
            elif 12.0 <= angle <= 75.0:
                diag_right.append((x1, y1, x2, y2))
            elif -75.0 <= angle <= -12.0:
                diag_left.append((x1, y1, x2, y2))

        return horiz, vert, diag_left, diag_right

    def _estimate_vanishing_point(self, diag_left, diag_right, w: int, h: int) -> Tuple[Optional[List[int]], str]:
        """Estimates perspective vanishing point via median pairwise intersection."""
        pts = []
        for l1 in diag_left[:18]:
            for l2 in diag_right[:18]:
                p = _line_intersection(l1, l2)
                if p is None:
                    continue
                px, py = p
                if -0.5 * w <= px <= 1.5 * w and -0.4 * h <= py <= 0.9 * h:
                    pts.append((px, py))

        if len(pts) >= 4:
            xs = np.array([p[0] for p in pts])
            ys = np.array([p[1] for p in pts])
            vp = [int(np.median(xs)), int(np.median(ys))]
            spread = float(np.std(xs) + np.std(ys))
            if spread < w * 0.35:
                return vp, "strong_perspective"
            return vp, "moderate_perspective"
        if len(diag_left) + len(diag_right) >= 3:
            return None, "moderate_perspective"
        return None, "near_frontal"

    def _build_floor_polygon(self, floor_y: int, w: int, h: int,
                             vp: Optional[List[int]]) -> List[List[int]]:
        """
        Builds a 4-point [NW, NE, SE, SW] floor trapezoid polygon in image pixels
        grounded on the detected floor-wall line and estimated vanishing point.
        """
        if vp is not None:
            vx, vy = vp
            # Use mild perspective convergence anchored near image corners at bottom
            sw_x, sw_y = int(w * 0.02), h - 2
            se_x, se_y = int(w * 0.98), h - 2
            if vy < floor_y - 20:
                t_left = (floor_y - sw_y) / max(-1.0, (vy - sw_y)) if (vy - sw_y) != 0 else 0.0
                t_left = max(0.0, min(0.85, (sw_y - floor_y) / max(1.0, (sw_y - vy))))
                nw_x = int(sw_x + (vx - sw_x) * t_left)
                ne_x = int(se_x + (vx - se_x) * t_left)
                nw_x = max(0, min(int(w * 0.42), nw_x))
                ne_x = min(w - 1, max(int(w * 0.58), ne_x))
                if (ne_x - nw_x) >= int(w * 0.25):
                    return [[nw_x, floor_y], [ne_x, floor_y], [se_x, se_y], [sw_x, sw_y]]

        # Clean full-width floor quad anchored directly to the detected floor-wall line
        return [[int(w * 0.04), floor_y], [int(w * 0.96), floor_y], [w - 2, h - 2], [2, h - 2]]

    def _detect_windows(self, gray: np.ndarray, edges: np.ndarray, floor_y: int,
                        w: int, h: int) -> List[Dict[str, Any]]:
        """
        Detects bright, framed rectangular window candidates.
        Explicitly rejects full-wall bright regions so light-colored walls are NOT mislabeled.
        """
        # High brightness relative to the room's own upper-wall median (handles dim/bright rooms)
        wall_band = gray[: max(10, floor_y), :]
        wall_med = float(np.median(wall_band))
        bright_thresh = min(248, max(195, int(wall_med + 22)))
        _, bright = cv2.threshold(gray, bright_thresh, 255, cv2.THRESH_BINARY)
        # Also include high-contrast inner edge frames
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        bright_clean = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)

        candidates = []
        contours, _ = cv2.findContours(bright_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        img_area = float(w * h)

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            # Reject tiny glare spots AND giant full-wall regions (>42% of image)
            if not (0.015 * img_area <= area <= 0.42 * img_area):
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw >= w * 0.88 or bh >= h * 0.80:
                continue  # spans virtually the entire image -> wall, not window
            if by > int(floor_y * 0.85):
                continue
            rect_ratio = area / max(1.0, float(bw * bh))
            aspect = bw / max(1.0, float(bh))
            if rect_ratio < 0.65 or not (0.45 <= aspect <= 3.5):
                continue

            # Require real boundary edges around the rectangle (eliminates soft light glare)
            pad = 4
            roi = edges[max(0, by - pad):min(h, by + bh + pad), max(0, bx - pad):min(w, bx + bw + pad)]
            border_edges = float(np.mean(roi > 0)) if roi.size else 0.0
            if border_edges < 0.015:
                continue

            cx_norm = (bx + bw / 2.0) / max(1.0, float(w))
            wall_guess = _infer_wall_from_x(cx_norm, prefer_back=True)
            candidates.append({
                "bbox_px": [int(bx), int(by), int(bw), int(bh)],
                "wall_guess": wall_guess,
                "cx_norm": round(cx_norm, 3),
                "rect_ratio": round(rect_ratio, 2),
                "area_ratio": round(area / img_area, 3),
            })

        # Fallback: check closed 4-corner edge rectangles (works for dark/curtained windows too)
        if not candidates:
            dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
            ecnt, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in ecnt:
                area = float(cv2.contourArea(cnt))
                if not (0.02 * img_area <= area <= 0.30 * img_area):
                    continue
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
                if len(approx) != 4:
                    continue
                bx, by, bw, bh = cv2.boundingRect(approx)
                if bw >= w * 0.78 or by + bh > floor_y + 10 or by < 10:
                    continue
                aspect = bw / max(1.0, float(bh))
                if not (0.55 <= aspect <= 2.8):
                    continue
                mean_lum = float(np.mean(gray[by:by + bh, bx:bx + bw]))
                # Allow framed high-contrast rectangles (including light-colored walls / mullioned windows)
                roi_e = edges[by:by + bh, bx:bx + bw]
                inner_edge = float(np.mean(roi_e > 0)) if roi_e.size else 0.0
                if mean_lum >= wall_med - 15 or inner_edge >= 0.025:
                    cx_norm = (bx + bw / 2.0) / max(1.0, float(w))
                    candidates.append({
                        "bbox_px": [int(bx), int(by), int(bw), int(bh)],
                        "wall_guess": _infer_wall_from_x(cx_norm, prefer_back=True),
                        "cx_norm": round(cx_norm, 3),
                        "rect_ratio": round(area / max(1.0, float(bw * bh)), 2),
                        "area_ratio": round(area / img_area, 3),
                    })
                    if len(candidates) >= 2:
                        break

        candidates.sort(key=lambda c: c["area_ratio"], reverse=True)
        # Non-maximum suppression: remove inner-border duplicate window boxes
        deduped = []
        for cand in candidates:
            x1, y1, bw1, bh1 = cand["bbox_px"]
            is_dup = False
            for kept in deduped:
                x2, y2, bw2, bh2 = kept["bbox_px"]
                ix = max(0, min(x1 + bw1, x2 + bw2) - max(x1, x2))
                iy = max(0, min(y1 + bh1, y2 + bh2) - max(y1, y2))
                inter = ix * iy
                if inter > 0.5 * min(bw1 * bh1, bw2 * bh2):
                    is_dup = True
                    break
            if not is_dup:
                deduped.append(cand)
        return deduped[:2]

    def _detect_doors(self, vert_lines, floor_y: int, w: int, h: int,
                      window_boxes: List[List[int]]) -> List[Dict[str, Any]]:
        """Detects tall vertical edge pairs grounded near the floor line (avoiding windows)."""
        vert_sorted = sorted(vert_lines, key=lambda l: l[5])
        doors = []
        used_x = []

        for i in range(len(vert_sorted) - 1):
            l1 = vert_sorted[i]
            l2 = vert_sorted[i + 1]
            sep = l2[5] - l1[5]
            if not (int(w * 0.06) <= sep <= int(w * 0.35)):
                continue
            bx1 = int(min(l1[0], l1[2], l2[0], l2[2]))
            bx2 = int(max(l1[0], l1[2], l2[0], l2[2]))
            by1 = int(min(l1[1], l1[3], l2[1], l2[3]))
            by2 = int(max(l1[1], l1[3], l2[1], l2[3]))
            bw = bx2 - bx1
            bh = by2 - by1
            if bw <= 0 or bh <= 0 or (bh / float(bw)) < 1.25:
                continue
            # Door frames should reach reasonably close to the floor line
            if by2 < int(floor_y - 0.14 * h):
                continue
            # Avoid duplicating a detected window
            overlaps_win = False
            for wx, wy, ww, wh in window_boxes:
                ix = max(0, min(bx2, wx + ww) - max(bx1, wx))
                iy = max(0, min(by2, wy + wh) - max(by1, wy))
                if ix * iy > 0.35 * (bw * bh):
                    overlaps_win = True
                    break
            if overlaps_win:
                continue
            cx = (bx1 + bx2) / 2.0
            if any(abs(cx - ux) < w * 0.08 for ux in used_x):
                continue
            used_x.append(cx)
            cx_norm = cx / max(1.0, float(w))
            doors.append({
                "bbox_px": [bx1, by1, bw, bh],
                "wall_guess": _infer_wall_from_x(cx_norm, prefer_back=False),
                "cx_norm": round(cx_norm, 3),
            })
            if len(doors) >= 2:
                break

        return doors

    def _segment_floor_and_obstacles(self, img_bgr: np.ndarray, edges: np.ndarray,
                                     floor_poly_px: List[List[int]],
                                     floor_y: int,
                                     door_boxes: List[List[int]],
                                     room_w_cm: float, room_l_cm: float,
                                     scale_px_per_cm: Optional[float]):
        """
        Segments clear floor space vs foreground objects/obstacles resting on the floor
        using Lab color deviation from the median visible floor surface + edge density.
        Maps each obstacle into top-down room coordinates via the floor homography.
        """
        h, w = img_bgr.shape[:2]
        floor_mask = np.zeros((h, w), dtype=np.uint8)
        poly_np = np.array(floor_poly_px, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(floor_mask, [poly_np], 255)
        floor_area = float(np.sum(floor_mask > 0))
        if floor_area < 100.0:
            return floor_mask, np.zeros((h, w), dtype=np.uint8), [], None, None

        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Sample dominant floor color from the central-lower walkable strip (avoiding walls/edges)
        sy1, sy2 = int(floor_y + (h - floor_y) * 0.35), int(h * 0.94)
        sx1, sx2 = int(w * 0.25), int(w * 0.75)
        sample_patch = lab[max(0, sy1):max(1, sy2), max(0, sx1):max(1, sx2), :]
        if sample_patch.size == 0:
            sample_patch = lab[floor_y:h, :, :]
        floor_med = np.median(sample_patch.reshape(-1, 3), axis=0)

        # Per-pixel Delta-E distance from median floor color
        diff = np.linalg.norm(lab - floor_med.reshape(1, 1, 3), axis=2)
        # Robust spread estimate so uniform synthetic floors & textured wood both work
        mad = float(np.median(np.abs(diff[floor_mask > 0] - np.median(diff[floor_mask > 0]))))
        color_thresh = max(24.0, min(55.0, 3.2 * (mad * 1.4826 + 6.0)))

        cand_mask = ((diff > color_thresh) & (floor_mask > 0)).astype(np.uint8) * 255
        # Clean small floor planks / perspective grid lines (thin lines vanish on opening)
        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_OPEN, k_open)
        cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_CLOSE, k_close)

        # Floor homography (image px -> room cm)
        src_pts = np.array(floor_poly_px, dtype=np.float32)
        dst_pts = np.array([
            [0.0, room_l_cm],          # NW
            [room_w_cm, room_l_cm],    # NE
            [room_w_cm, 0.0],          # SE
            [0.0, 0.0],                # SW
        ], dtype=np.float32)
        H_img_to_room, _ = cv2.findHomography(src_pts, dst_pts)

        contours, _ = cv2.findContours(cand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        obstacle_mask = np.zeros((h, w), dtype=np.uint8)
        detected_objects: List[DetectedObject] = []

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            area_ratio = area / floor_area
            if area_ratio < 0.018 or area_ratio > 0.72:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)

            # Skip regions that belong mostly to a detected wall door rectangle
            skip_door = False
            for dx, dy, dw, dh in door_boxes:
                ix = max(0, min(bx + bw, dx + dw) - max(bx, dx))
                iy = max(0, min(by + bh, dy + dh) - max(by, dy))
                if (ix * iy) > 0.45 * (bw * bh):
                    skip_door = True
                    break
            if skip_door:
                continue

            roi_edges = edges[by:by + bh, bx:bx + bw]
            edge_density = float(np.mean(roi_edges > 0)) if roi_edges.size else 0.0
            # Filter pure soft floor shadows (strong color shift but almost zero texture/edges)
            if edge_density < 0.008:
                continue

            cv2.drawContours(obstacle_mask, [cnt], -1, 255, thickness=cv2.FILLED)

            # Honest geometric category (never pretends to be a trained YOLO label)
            if by <= floor_y + 10 and bh > (h - floor_y) * 0.45:
                cat = "large_object_candidate"
                mobility = "unknown"
            elif (bw / max(1.0, float(bh))) >= 1.5:
                cat = "low_wide_object_candidate"
                mobility = "likely_movable"
            else:
                cat = "floor_obstacle_candidate"
                mobility = "unknown"

            # Estimate top-down room position from bottom-center ground contact point
            room_xy = None
            room_fp = None
            if H_img_to_room is not None:
                foot_pts = np.array([
                    [[bx, by + bh]],
                    [[bx + bw, by + bh]],
                    [[bx + bw / 2.0, min(h - 2, by + bh)]],
                ], dtype=np.float32)
                mapped = cv2.perspectiveTransform(foot_pts, H_img_to_room).reshape(-1, 2)
                rx = float(np.clip(mapped[2, 0], 10.0, room_w_cm - 10.0))
                ry = float(np.clip(mapped[2, 1], 10.0, room_l_cm - 10.0))
                est_rw = float(np.clip(abs(mapped[1, 0] - mapped[0, 0]), 25.0, room_w_cm * 0.65))
                est_rd = float(np.clip(est_rw * 0.6, 25.0, room_l_cm * 0.5))
                room_xy = [round(rx, 1), round(ry, 1)]
                room_fp = [round(est_rw, 1), round(est_rd, 1)]

            w_cm = round(bw / scale_px_per_cm, 1) if (scale_px_per_cm and scale_px_per_cm > 0) else None
            h_cm = round(bh / scale_px_per_cm, 1) if (scale_px_per_cm and scale_px_per_cm > 0) else None

            detected_objects.append(DetectedObject(
                id=f"obs_{len(detected_objects) + 1}",
                category=cat,
                mobility=mobility,
                bbox_px=[int(bx), int(by), int(bw), int(bh)],
                center_norm=[round((bx + bw / 2.0) / w, 3), round((by + bh / 2.0) / h, 3)],
                area_ratio_floor=area_ratio,
                edge_density=edge_density,
                width_cm=w_cm,
                height_cm=h_cm,
                room_xy_cm=room_xy,
                room_footprint_cm=room_fp,
                confidence=None,
                source="detected_cv",
                note="Classical CV color/edge obstacle region — confirm identity & exact size manually.",
            ))

        occupied_px = float(np.sum((obstacle_mask > 0) & (floor_mask > 0)))
        occupied_pct = round((occupied_px / floor_area) * 100.0, 1)
        empty_pct = round(max(0.0, 100.0 - occupied_pct), 1)
        return floor_mask, obstacle_mask, detected_objects, empty_pct, occupied_pct

    def _compute_placement_regions(self, room: Room,
                                   detected_objects: List[DetectedObject]) -> List[Dict[str, Any]]:
        """Computes clear top-down floor placement zones (cm) excluding door & obstacle zones."""
        if ShapelyPolygon is None or shapely_box is None:
            return []

        free_geom = shapely_box(12.0, 12.0, max(20.0, room.width - 12.0), max(20.0, room.length - 12.0))
        blocked = []
        for d in room.doors:
            pts = d.get_clearance_zone(room.width, room.length, depth=90.0)
            blocked.append(ShapelyPolygon(pts))
        for obj in detected_objects:
            if obj.room_xy_cm and obj.room_footprint_cm:
                cx, cy = obj.room_xy_cm
                fw, fd = obj.room_footprint_cm
                blocked.append(shapely_box(cx - fw / 2.0, cy - fd / 2.0, cx + fw / 2.0, cy + fd / 2.0))

        if blocked:
            free_geom = free_geom.difference(unary_union(blocked))

        regions: List[Dict[str, Any]] = []
        geoms = list(free_geom.geoms) if hasattr(free_geom, "geoms") else [free_geom]
        for idx, g in enumerate(geoms):
            if g.is_empty or g.area < 4000.0:  # ignore tiny <0.4 m² slivers
                continue
            minx, miny, maxx, maxy = g.bounds
            regions.append({
                "id": f"zone_{idx + 1}",
                "area_m2": round(float(g.area) / 10000.0, 2),
                "bounds_cm": [round(minx, 1), round(miny, 1), round(maxx, 1), round(maxy, 1)],
                "polygon_cm": [[round(float(x), 1), round(float(y), 1)] for x, y in list(g.exterior.coords)[:-1]],
            })
        regions.sort(key=lambda r: r["area_m2"], reverse=True)
        return regions[:6]

    def analyze(self, image_np: Optional[np.ndarray],
                scale_px_per_cm: Optional[float] = None,
                scale_confidence: Optional[float] = None,
                scale_source: str = "none",
                known_door_width_cm: float = 90.0,
                input_is_bgr: bool = False,
                fallback_room: Optional[Room] = None) -> RoomDetectionResult:
        """
        Runs deep OpenCV room structure, perspective, obstacle, and empty-floor analysis.
        Never fabricates ML detections or confidence percentages.
        """
        base_w = fallback_room.width if fallback_room else 400.0
        base_l = fallback_room.length if fallback_room else 500.0
        base_h = fallback_room.height if fallback_room else 260.0
        base_dim_source = fallback_room.dimension_source if fallback_room else "default"

        if cv2 is None or image_np is None or not isinstance(image_np, np.ndarray) or image_np.size == 0:
            room = Room(
                width=base_w, length=base_l, height=base_h,
                doors=list(fallback_room.doors) if (fallback_room and fallback_room.doors) else [
                    Door(wall="south", position_along_wall=40.0, width=known_door_width_cm, confidence=None, source="default")
                ],
                windows=list(fallback_room.windows) if (fallback_room and fallback_room.windows) else [
                    Window(wall="north", position_along_wall=140.0, width=120.0, sill_height=80.0, confidence=None, source="default")
                ],
                scale_px_per_cm=scale_px_per_cm,
                scale_confidence=scale_confidence,
                scale_source=scale_source if scale_px_per_cm else "none",
                dimension_source=base_dim_source,
            )
            return RoomDetectionResult(
                success=False,
                room=room,
                confidence_scores={"floor": None, "door": None, "window": None, "scale": scale_confidence if scale_px_per_cm else None},
                value_sources={
                    "room_dimensions": base_dim_source,
                    "floor_boundary": "not_detected",
                    "ceiling": "not_detected",
                    "door": room.doors[0].source if room.doors else "not_detected",
                    "window": room.windows[0].source if room.windows else "not_detected",
                    "scale": scale_source if scale_px_per_cm else "none",
                },
                warnings=["No valid image available for analysis. Upload a room photo/frame or enter dimensions manually."],
                message="Room analysis unavailable without a valid image.",
            )

        # Normalize internally to 3-channel BGR
        if image_np.ndim == 2:
            img_bgr = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
        elif image_np.ndim == 3 and image_np.shape[2] == 4:
            img_bgr = cv2.cvtColor(image_np, cv2.COLOR_BGRA2BGR if input_is_bgr else cv2.COLOR_RGBA2BGR)
        elif image_np.ndim == 3 and image_np.shape[2] == 3:
            img_bgr = image_np.copy() if input_is_bgr else cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        else:
            return self.analyze(None, scale_px_per_cm=scale_px_per_cm, scale_confidence=scale_confidence,
                                scale_source=scale_source, fallback_room=fallback_room)

        if img_bgr.dtype != np.uint8:
            img_bgr = np.clip(img_bgr, 0, 255).astype(np.uint8)

        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        edges = self._compute_auto_canny(gray)
        horiz, vert, diag_left, diag_right = self._classify_lines(edges, w, h)

        features: List[str] = []
        warnings: List[str] = []
        manual_needed: List[str] = []
        uncertain: List[str] = []

        # 1. Floor-wall boundary (prefer long full-width lines in the lower-middle band over short window sills)
        floor_cands = [ln for ln in horiz if 0.42 * h <= ln[5] <= 0.85 * h and ln[4] >= 0.35 * w]
        if floor_cands:
            best_floor = max(floor_cands, key=lambda ln: ln[4] * (0.7 + 0.6 * (ln[5] / float(h))))
            floor_y = int(best_floor[5])
            floor_source = "detected"
            features.append(f"Floor-wall boundary edge detected at y={floor_y}px (span {int(best_floor[4])}px / {int(best_floor[4]/w*100)}% width).")
        else:
            floor_y = int(h * 0.56)
            floor_source = "estimated"
            warnings.append("No strong horizontal floor-wall junction detected; using an estimated 56% height horizon.")
            manual_needed.append("Confirm actual floor-wall boundary and room depth.")

        # 2. Ceiling-wall boundary (only drawn if truly detected!)
        ceil_cands = [ln for ln in horiz if 0.04 * h <= ln[5] <= 0.32 * h and ln[4] >= 0.28 * w]
        ceiling_y: Optional[int] = None
        if ceil_cands:
            best_ceil = max(ceil_cands, key=lambda ln: ln[4])
            ceiling_y = int(best_ceil[5])
            ceiling_source = "detected"
            features.append(f"Ceiling-wall edge detected at y={ceiling_y}px.")
        else:
            ceiling_source = "not_detected"

        # 3. Vanishing point & floor polygon
        vp, perspective_level = self._estimate_vanishing_point(diag_left, diag_right, w, h)
        floor_poly_px = self._build_floor_polygon(floor_y, w, h, vp)
        features.append(f"Camera perspective assessed as '{perspective_level.replace('_', ' ')}' ({len(diag_left)+len(diag_right)} diagonal line(s)).")

        # 4. Framed windows (strictly rejects bright full-wall false positives)
        window_cands = self._detect_windows(gray, edges, floor_y, w, h)
        window_boxes = [wc["bbox_px"] for wc in window_cands]
        window_found = len(window_cands) > 0
        if window_found:
            for wc in window_cands:
                bx, by, bw, bh = wc["bbox_px"]
                features.append(
                    f"Window candidate detected ({bw}×{bh}px, approx. {wc['wall_guess']} wall, rectangularity {wc['rect_ratio']})."
                )
        else:
            warnings.append("No framed window candidate confidently detected. Add/verify window wall and size manually.")
            manual_needed.append("Window wall, offset, and width.")

        # 5. Door frame candidates (grounded near floor, excluding windows)
        door_cands = self._detect_doors(vert, floor_y, w, h, window_boxes)
        door_boxes = [dc["bbox_px"] for dc in door_cands]
        door_found = len(door_cands) > 0
        if door_found:
            for dc in door_cands:
                bx, by, bw, bh = dc["bbox_px"]
                features.append(
                    f"Door frame candidate detected ({bw}×{bh}px, approx. {dc['wall_guess']} wall, reaches near floor)."
                )
        else:
            warnings.append("No floor-grounded door frame detected automatically. Enter door wall and position manually.")
            manual_needed.append("Door wall, offset, and swing width.")

        # 6. Physical room dimensions (never fabricate!)
        room_w, room_l, dim_source = base_w, base_l, base_dim_source
        if scale_px_per_cm and scale_px_per_cm > 0 and base_dim_source != "manual":
            est_w = w / scale_px_per_cm
            if 200.0 <= est_w <= 800.0:
                room_w = round(est_w, 1)
                room_l = round(est_w * 1.25, 1)
                dim_source = "estimated"
                uncertain.append("Room length assumes a 1:1.25 aspect ratio from a single 2D photo.")
            else:
                uncertain.append("Scale-derived room width fell outside 2m–8m; keeping previous/default dimensions.")
        elif dim_source == "default":
            warnings.append(
                f"Room dimensions ({room_w:.0f} × {room_l:.0f} cm) are DEFAULT placeholders, not measured from the photo."
            )
            manual_needed.append("Exact room width, length, and ceiling height (tape measure or calibration card).")
        if not scale_px_per_cm:
            uncertain.append("No pixel-to-centimeter scale calibration applied; object sizes in cm are unavailable.")

        # Preserve manual openings if user saved them
        if fallback_room and fallback_room.doors and fallback_room.doors[0].source == "manual":
            doors = list(fallback_room.doors)
            door_source = "manual"
        elif door_found:
            door_source = "estimated"
            dc0 = door_cands[0]
            wall_len = room_l if dc0["wall_guess"] in ("west", "east") else room_w
            pos = round(max(10.0, min(wall_len - known_door_width_cm - 10.0, dc0["cx_norm"] * wall_len - known_door_width_cm / 2.0)), 1)
            doors = [Door(wall=dc0["wall_guess"], position_along_wall=pos, width=known_door_width_cm, confidence=None, source=door_source)]
            uncertain.append(f"Door wall ('{dc0['wall_guess']}') and offset ({pos} cm) are estimated from image position.")
        else:
            door_source = "default"
            doors = [Door(wall="south", position_along_wall=round(room_w * 0.1, 1), width=known_door_width_cm, confidence=None, source="default")]

        if fallback_room and fallback_room.windows and fallback_room.windows[0].source == "manual":
            windows = list(fallback_room.windows)
            window_source = "manual"
        elif window_found:
            window_source = "estimated"
            wc0 = window_cands[0]
            wall_len = room_l if wc0["wall_guess"] in ("west", "east") else room_w
            est_ww = 120.0
            pos = round(max(10.0, min(wall_len - est_ww - 10.0, wc0["cx_norm"] * wall_len - est_ww / 2.0)), 1)
            windows = [Window(wall=wc0["wall_guess"], position_along_wall=pos, width=est_ww, sill_height=80.0, confidence=None, source=window_source)]
            uncertain.append(f"Window wall ('{wc0['wall_guess']}') and width ({est_ww:.0f} cm) are estimated.")
        else:
            window_source = "default"
            windows = [Window(wall="north", position_along_wall=round(room_w * 0.35, 1), width=120.0, sill_height=80.0, confidence=None, source="default")]

        # 7. Floor & obstacle segmentation
        floor_mask, obstacle_mask, detected_objects, empty_pct, occ_pct = self._segment_floor_and_obstacles(
            img_bgr, edges, floor_poly_px, floor_y, door_boxes, room_w, room_l, scale_px_per_cm
        )
        if detected_objects:
            features.append(
                f"Detected {len(detected_objects)} floor obstacle region(s) (empty visible floor: {empty_pct:.1f}%)."
            )
            manual_needed.append("Verify detected floor obstacles (confirm which are real fixed/movable items vs lighting/rugs).")
        elif empty_pct is not None:
            features.append(f"Visible floor region appears largely clear ({empty_pct:.1f}% unobstructed).")

        room = Room(
            width=room_w, length=room_l, height=base_h,
            doors=doors, windows=windows,
            scale_px_per_cm=scale_px_per_cm,
            scale_confidence=scale_confidence if scale_px_per_cm else None,
            scale_source=scale_source if scale_px_per_cm else "none",
            dimension_source=dim_source,
        )

        # 8. Clear placement regions in top-down room coords
        placement_regions = self._compute_placement_regions(room, detected_objects)

        # 9. Render richly labeled annotated frame
        annotated = img_bgr.copy()
        # Translucent green tint for clear floor, red-orange tint for obstacles
        clear_tint = annotated.copy()
        clear_mask = (floor_mask > 0) & (obstacle_mask == 0)
        clear_tint[clear_mask] = (60, 170, 80)
        annotated = cv2.addWeighted(annotated, 0.80, clear_tint, 0.20, 0)

        if np.any(obstacle_mask > 0):
            obs_tint = annotated.copy()
            obs_tint[obstacle_mask > 0] = (40, 80, 230)
            annotated = cv2.addWeighted(annotated, 0.65, obs_tint, 0.35, 0)

        # Draw floor polygon & boundary
        poly_int = np.array(floor_poly_px, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(annotated, [poly_int], True, (255, 220, 40), 2)
        floor_color = (255, 220, 40) if floor_source == "detected" else (0, 165, 255)
        cv2.line(annotated, (0, floor_y), (w, floor_y), floor_color, 2)
        cv2.putText(
            annotated,
            "Floor-Wall Line (Detected)" if floor_source == "detected" else "Floor-Wall Line (Est. Heuristic)",
            (14, max(24, floor_y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.56, floor_color, 2, cv2.LINE_AA
        )

        # Draw ceiling line ONLY if actually detected
        if ceiling_y is not None:
            cv2.line(annotated, (0, ceiling_y), (w, ceiling_y), (0, 235, 255), 2)
            cv2.putText(annotated, "Ceiling Edge (Detected)", (14, max(20, ceiling_y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 235, 255), 2, cv2.LINE_AA)

        # Draw vanishing point indicator if inside image
        if vp is not None and 0 <= vp[0] < w and 0 <= vp[1] < h:
            cv2.drawMarker(annotated, (vp[0], vp[1]), (255, 255, 0), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(annotated, "VP", (vp[0] + 10, max(20, vp[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 0), 1, cv2.LINE_AA)

        # Draw window candidates (blue)
        for idx, wc in enumerate(window_cands):
            bx, by, bw, bh = wc["bbox_px"]
            cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (255, 160, 40), 3)
            cv2.putText(annotated, f"Window? ({wc['wall_guess']})", (bx + 4, max(24, by - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 160, 40), 2, cv2.LINE_AA)

        # Draw door candidates (green)
        for idx, dc in enumerate(door_cands):
            bx, by, bw, bh = dc["bbox_px"]
            cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (60, 210, 80), 3)
            cv2.putText(annotated, f"Door? ({dc['wall_guess']})", (bx + 4, max(24, by - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (60, 210, 80), 2, cv2.LINE_AA)

        # Draw detected floor obstacles (orange-red)
        for obj in detected_objects:
            bx, by, bw, bh = obj.bbox_px
            cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (40, 90, 255), 2)
            lbl = obj.category.replace("_candidate", "").replace("_", " ")
            cv2.putText(annotated, f"Obj: {lbl}", (bx + 4, max(22, by + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)

        # Legend footer bar
        cv2.rectangle(annotated, (6, h - 32), (w - 6, h - 4), (16, 20, 30), -1)
        cv2.putText(
            annotated,
            f"Green=Empty floor ({empty_pct if empty_pct is not None else 'N/A'}%) | Red=Obstacle ({len(detected_objects)}) | "
            f"Floor={floor_source} | Door={door_source} | Win={window_source} | Size={dim_source}",
            (14, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 235, 235), 1, cv2.LINE_AA
        )

        annotated_out = annotated if input_is_bgr else cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        # Explicit geometric wall/ceiling/floor regions in image pixels
        nw_x, nw_y = floor_poly_px[0]
        ne_x, ne_y = floor_poly_px[1]
        wall_regions = {
            "ceiling": [0, 0, w, ceiling_y] if ceiling_y is not None else None,
            "back_wall": [nw_x, ceiling_y if ceiling_y is not None else 0, max(1, ne_x - nw_x), max(1, floor_y - (ceiling_y if ceiling_y is not None else 0))],
            "left_wall": [0, ceiling_y if ceiling_y is not None else 0, max(1, nw_x), max(1, h - (ceiling_y if ceiling_y is not None else 0))] if nw_x > 25 else None,
            "right_wall": [ne_x, ceiling_y if ceiling_y is not None else 0, max(1, w - ne_x), max(1, h - (ceiling_y if ceiling_y is not None else 0))] if (w - ne_x) > 25 else None,
            "floor_polygon_px": floor_poly_px,
        }

        # Structured Analysis Report
        room_area_m2 = round((room.width * room.length) / 10000.0, 2)
        est_avail_m2 = round(room_area_m2 * (empty_pct / 100.0), 2) if empty_pct is not None else None
        report: Dict[str, Any] = {
            "room_geometry": {
                "shape": "rectangular (2D monocular approximation)",
                "width_cm": room.width,
                "length_cm": room.length,
                "height_cm": room.height,
                "dimension_source": dim_source,
                "floor_boundary_source": floor_source,
                "ceiling_source": ceiling_source,
                "perspective_level": perspective_level,
                "vanishing_point_px": vp,
                "floor_polygon_px": floor_poly_px,
                "coordinate_system": "Origin (0,0) = South-West floor corner; X = West->East (cm); Y = South->North (cm)",
            },
            "detected_elements": {
                "floor_line_y_px": floor_y,
                "ceiling_line_y_px": ceiling_y,
                "wall_regions": wall_regions,
                "doors": door_cands,
                "windows": window_cands,
            },
            "detected_objects": [o.to_dict() for o in detected_objects],
            "spatial_metrics": {
                "total_room_area_m2": room_area_m2,
                "visible_empty_floor_pct": empty_pct,
                "visible_occupied_floor_pct": occ_pct,
                "estimated_available_area_m2": est_avail_m2,
                "obstacle_count": len(detected_objects),
            },
            "placement_regions_cm": placement_regions,
            "uncertain_measurements": uncertain,
            "manual_correction_needed": manual_needed,
            "limitations": [
                "A single 2D photograph cannot recover exact metric 3D depth without a calibration card or depth sensor.",
                "Classical OpenCV contour segmentation cannot reliably name object classes (e.g. Sofa vs Bed); obstacles are labeled generically until confirmed.",
                "Shadows, patterned rugs, or strong glare may appear as floor obstacles.",
            ],
        }

        confidence_scores: Dict[str, Optional[float]] = {
            "floor": None,
            "door": None,
            "window": None,
            "scale": scale_confidence if scale_px_per_cm else None,
        }
        value_sources = {
            "room_dimensions": dim_source,
            "floor_boundary": floor_source,
            "ceiling": ceiling_source,
            "door": door_source,
            "window": window_source,
            "scale": scale_source if scale_px_per_cm else "none",
        }
        summary = (
            f"Analyzed room structure (floor: {floor_source}, ceiling: {ceiling_source}, "
            f"doors: {len(door_cands)}, windows: {len(window_cands)}, "
            f"obstacles: {len(detected_objects)}, empty floor: {empty_pct}%). "
            "Review uncertain items below."
        )

        return RoomDetectionResult(
            success=True,
            room=room,
            confidence_scores=confidence_scores,
            value_sources=value_sources,
            annotated_frame=annotated_out,
            detected_features=features,
            warnings=warnings,
            door_candidate_found=door_found,
            window_candidate_found=window_found,
            message=summary,
            floor_polygon_px=floor_poly_px,
            ceiling_y_px=ceiling_y,
            floor_y_px=floor_y,
            vanishing_point_px=vp,
            perspective_level=perspective_level,
            detected_objects=detected_objects,
            empty_floor_pct=empty_pct,
            occupied_floor_pct=occ_pct,
            placement_regions_cm=placement_regions,
            analysis_report=report,
        )
