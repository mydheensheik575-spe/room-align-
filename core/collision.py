"""
RoomAlign AI - Collision and Clearance Engine
Performs physical collision detection, room boundary containment checks,
door clearance zone verification, and window obstruction analysis.
"""

from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass, field
from utils.geometry_utils import (
    polygons_intersect, polygon_intersection_area,
    is_polygon_inside_room, axis_aligned_bounds, polygon_area
)
from core.spatial_model import Room, Furniture, Door, Window
from config import DEFAULT_CLEARANCE


@dataclass
class CollisionReport:
    """Detailed collision, boundary, and clearance diagnostics."""
    has_collision: bool = False
    has_boundary_violation: bool = False
    has_door_violation: bool = False
    overlap_pairs: List[Tuple[str, str, float]] = field(default_factory=list)  # (name_a, name_b, area_cm2)
    boundary_violations: List[Tuple[str, float]] = field(default_factory=list)  # (name, outside_area)
    door_violations: List[Tuple[str, float]] = field(default_factory=list)  # (name, overlap_area)
    window_obstructions: List[Tuple[str, float]] = field(default_factory=list)  # (name, overlap_area)
    clearance_warnings: List[Tuple[str, str]] = field(default_factory=list)
    total_collision_penalty: float = 0.0

    @property
    def is_physically_valid(self) -> bool:
        return not (self.has_collision or self.has_boundary_violation or self.has_door_violation)


class CollisionEngine:
    """Evaluates spatial constraints and physical overlap."""

    def __init__(self, min_furniture_clearance: float = DEFAULT_CLEARANCE.min_furniture_clearance,
                 min_door_clearance: float = DEFAULT_CLEARANCE.min_door_clearance):
        self.min_furniture_clearance = min_furniture_clearance
        self.min_door_clearance = min_door_clearance

    def check_layout(self, room: Room, furniture_list: List[Furniture], wall_margin: float = 2.0) -> CollisionReport:
        """
        Runs complete collision, boundary, door, and window verification
        for a proposed layout.
        """
        report = CollisionReport()
        n = len(furniture_list)
        
        # 1. Check pairwise furniture collisions
        for i in range(n):
            f1 = furniture_list[i]
            poly1 = f1.footprint()
            
            # Boundary containment check
            if not is_polygon_inside_room(poly1, room.width, room.length, wall_margin):
                report.has_boundary_violation = True
                b = axis_aligned_bounds(poly1)
                # Approximate outside overflow
                overflow_x = max(0.0, -b[0]) + max(0.0, b[2] - room.width)
                overflow_y = max(0.0, -b[1]) + max(0.0, b[3] - room.length)
                report.boundary_violations.append((f1.name, overflow_x + overflow_y))
                report.total_collision_penalty += 800.0 + (overflow_x + overflow_y) * 10.0

            for j in range(i + 1, n):
                f2 = furniture_list[j]
                poly2 = f2.footprint()
                
                # Direct physical collision
                if polygons_intersect(poly1, poly2):
                    inter_area = polygon_intersection_area(poly1, poly2)
                    report.has_collision = True
                    report.overlap_pairs.append((f1.name, f2.name, round(inter_area, 2)))
                    report.total_collision_penalty += 1000.0 + inter_area * 15.0
                elif polygons_intersect(poly1, poly2, margin=self.min_furniture_clearance):
                    # Warning: Too cramped between items
                    report.clearance_warnings.append((f1.name, f2.name))
                    report.total_collision_penalty += 20.0

        # 1b. Check collisions against existing fixed room obstacles
        for obs in getattr(room, "obstacles", []) or []:
            obs_poly = obs.footprint()
            for f in furniture_list:
                f_poly = f.footprint()
                if polygons_intersect(f_poly, obs_poly):
                    inter_area = polygon_intersection_area(f_poly, obs_poly)
                    report.has_collision = True
                    report.overlap_pairs.append((f.name, f"Obstacle: {obs.name}", round(inter_area, 2)))
                    report.total_collision_penalty += 1000.0 + inter_area * 15.0
                elif polygons_intersect(f_poly, obs_poly, margin=self.min_furniture_clearance):
                    report.clearance_warnings.append((f.name, f"Obstacle: {obs.name}"))
                    report.total_collision_penalty += 20.0

        # 2. Check door clearance zones
        door_zones = room.door_clearance_zones(depth=self.min_door_clearance)
        for door_idx, dzone in enumerate(door_zones):
            for f in furniture_list:
                f_poly = f.footprint()
                if polygons_intersect(f_poly, dzone):
                    overlap = polygon_intersection_area(f_poly, dzone)
                    report.has_door_violation = True
                    report.door_violations.append((f.name, round(overlap, 2)))
                    report.total_collision_penalty += 600.0 + overlap * 12.0

        # 3. Check window light zones
        # Only tall furniture (height > window sill_height) is penalized for window blockage
        for w_idx, win in enumerate(room.windows):
            w_zone = win.get_light_zone(room.width, room.length, depth=50.0)
            for f in furniture_list:
                if f.height > win.sill_height:
                    f_poly = f.footprint()
                    if polygons_intersect(f_poly, w_zone):
                        overlap = polygon_intersection_area(f_poly, w_zone)
                        report.window_obstructions.append((f.name, round(overlap, 2)))
                        # Tall furniture blocking natural light gets a moderate penalty
                        report.total_collision_penalty += 80.0 + overlap * 2.0

        return report
