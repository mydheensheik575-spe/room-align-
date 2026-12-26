"""
RoomAlign AI - Geometry Utilities
High-performance 2D geometry functions for spatial alignment:
- SAT (Separating Axis Theorem) collision detection
- Polygon vertex generation with arbitrary rotation
- Sutherland-Hodgman polygon clipping for intersection area
- Clearance and margin expansions
"""

import math
from typing import List, Tuple, Optional


Point = Tuple[float, float]
Polygon = List[Point]


def rotated_rectangle_vertices(cx: float, cy: float, width: float, depth: float, angle_deg: float) -> Polygon:
    """
    Computes the 4 corners of a rotated rectangle centered at (cx, cy).
    angle_deg: rotation in degrees counter-clockwise.
    """
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    
    hw = width / 2.0
    hd = depth / 2.0
    
    # 4 local offsets relative to center
    local_corners = [
        (-hw, -hd),
        (hw, -hd),
        (hw, hd),
        (-hw, hd)
    ]
    
    world_corners = []
    for lx, ly in local_corners:
        rx = lx * cos_a - ly * sin_a + cx
        ry = lx * sin_a + ly * cos_a + cy
        world_corners.append((round(rx, 2), round(ry, 2)))
        
    return world_corners


def axis_aligned_bounds(polygon: Polygon) -> Tuple[float, float, float, float]:
    """Returns (min_x, min_y, max_x, max_y) of a polygon."""
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def polygon_area(polygon: Polygon) -> float:
    """Shoelace formula for polygon area."""
    n = len(polygon)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += polygon[i][0] * polygon[j][1]
        area -= polygon[j][0] * polygon[i][1]
    return abs(area) / 2.0


def _project_polygon(axis: Tuple[float, float], polygon: Polygon) -> Tuple[float, float]:
    """Project polygon vertices onto an axis and return (min_proj, max_proj)."""
    dots = [p[0] * axis[0] + p[1] * axis[1] for p in polygon]
    return min(dots), max(dots)


def _get_axes(polygon: Polygon) -> List[Tuple[float, float]]:
    """Return normal vectors (axes) for each edge of a convex polygon."""
    axes = []
    n = len(polygon)
    for i in range(n):
        p1 = polygon[i]
        p2 = polygon[(i + 1) % n]
        edge = (p2[0] - p1[0], p2[1] - p1[1])
        # Perpendicular normal: (-dy, dx)
        normal = (-edge[1], edge[0])
        length = math.hypot(normal[0], normal[1])
        if length > 1e-7:
            axes.append((normal[0] / length, normal[1] / length))
    return axes


def polygons_intersect(poly1: Polygon, poly2: Polygon, margin: float = 0.0) -> bool:
    """
    Separating Axis Theorem (SAT) collision detection for 2D convex polygons.
    margin: extra clearance spacing to require between polygons.
    """
    # Quick AABB check first
    b1 = axis_aligned_bounds(poly1)
    b2 = axis_aligned_bounds(poly2)
    if (b1[2] + margin < b2[0] or b2[2] + margin < b1[0] or
        b1[3] + margin < b2[1] or b2[3] + margin < b1[1]):
        return False

    axes = _get_axes(poly1) + _get_axes(poly2)
    for axis in axes:
        min1, max1 = _project_polygon(axis, poly1)
        min2, max2 = _project_polygon(axis, poly2)
        # Check separation along axis with margin
        if max1 + margin < min2 or max2 + margin < min1:
            return False
    return True


def clip_polygon_with_edge(subject_poly: Polygon, p1: Point, p2: Point) -> Polygon:
    """Sutherland-Hodgman edge clipping."""
    def is_inside(p: Point) -> bool:
        return (p2[0] - p1[0]) * (p[1] - p1[1]) - (p2[1] - p1[1]) * (p[0] - p1[0]) >= -1e-7

    def intersection(cp1: Point, cp2: Point) -> Point:
        dc = (cp1[0] - cp2[0], cp1[1] - cp2[1])
        dp = (p1[0] - p2[0], p1[1] - p2[1])
        n1 = cp1[0] * cp2[1] - cp1[1] * cp2[0]
        n2 = p1[0] * p2[1] - p1[1] * p2[0]
        denom = dc[0] * dp[1] - dc[1] * dp[0]
        if abs(denom) < 1e-9:
            return cp2
        return ((n1 * dp[0] - n2 * dc[0]) / denom, (n1 * dp[1] - n2 * dc[1]) / denom)

    clipped: Polygon = []
    if not subject_poly:
        return clipped
    s = subject_poly[-1]
    for e in subject_poly:
        if is_inside(e):
            if is_inside(s):
                clipped.append(e)
            else:
                clipped.append(intersection(s, e))
                clipped.append(e)
        elif is_inside(s):
            clipped.append(intersection(s, e))
        s = e
    return clipped


def polygon_intersection_area(poly1: Polygon, poly2: Polygon) -> float:
    """Computes exact intersection area of two convex polygons using clipping."""
    if not polygons_intersect(poly1, poly2):
        return 0.0
    
    # Try using Shapely if available for maximum speed/robustness
    try:
        from shapely.geometry import Polygon as ShapelyPoly
        sp1 = ShapelyPoly(poly1)
        sp2 = ShapelyPoly(poly2)
        if not sp1.is_valid:
            sp1 = sp1.buffer(0)
        if not sp2.is_valid:
            sp2 = sp2.buffer(0)
        inter = sp1.intersection(sp2)
        return float(inter.area)
    except ImportError:
        pass

    # Fallback to Sutherland-Hodgman
    clipped = list(poly1)
    n = len(poly2)
    for i in range(n):
        clipped = clip_polygon_with_edge(clipped, poly2[i], poly2[(i + 1) % n])
        if not clipped:
            return 0.0
    return polygon_area(clipped)


def point_in_polygon(x: float, y: float, polygon: Polygon) -> bool:
    """Ray casting algorithm for point-in-polygon check."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def is_polygon_inside_room(polygon: Polygon, room_width: float, room_length: float, wall_margin: float = 0.0) -> bool:
    """Checks whether the entire polygon fits inside the [0, room_width] x [0, room_length] bounds."""
    min_x, min_y, max_x, max_y = axis_aligned_bounds(polygon)
    return (min_x >= wall_margin and
            min_y >= wall_margin and
            max_x <= (room_width - wall_margin) and
            max_y <= (room_length - wall_margin))
