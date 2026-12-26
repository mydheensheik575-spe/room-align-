"""
RoomAlign AI - Spatial Constraints Engine
Enforces architectural rules, door/window clearances, wall alignment preferences,
and accessibility corridor minimums.
"""

import math
from typing import List, Tuple, Dict, Any
from core.spatial_model import Room, Furniture
from core.collision import CollisionEngine, CollisionReport
from config import ClearanceConfig, DEFAULT_CLEARANCE


class ConstraintEngine:
    """Evaluates adherence to real-world spatial constraints."""

    def __init__(self, config: ClearanceConfig = DEFAULT_CLEARANCE):
        self.config = config
        self.collision_engine = CollisionEngine(
            min_furniture_clearance=config.min_furniture_clearance,
            min_door_clearance=config.min_door_clearance
        )

    def evaluate_constraints(self, room: Room, furniture_list: List[Furniture],
                             mode: str = "normal") -> Tuple[CollisionReport, Dict[str, float]]:
        """
        Runs collision checking and scores constraint satisfaction.
        Returns (collision_report, constraint_scores_dict).
        """
        report = self.collision_engine.check_layout(room, furniture_list)
        
        # 1. Door clearance score (100 if clear, drops sharply if violated)
        door_score = 100.0
        if report.door_violations:
            total_door_overlap = sum(v[1] for v in report.door_violations)
            door_score = max(0.0, 100.0 - total_door_overlap * 0.05 - len(report.door_violations) * 30.0)

        # 2. Window natural light score
        window_score = 100.0
        if report.window_obstructions:
            total_win_overlap = sum(v[1] for v in report.window_obstructions)
            window_score = max(20.0, 100.0 - total_win_overlap * 0.03 - len(report.window_obstructions) * 15.0)

        # 3. Collision score (100 if zero collisions, drops to 0 if overlap occurs)
        collision_score = 100.0
        if report.has_collision or report.has_boundary_violation:
            collision_score = max(0.0, 100.0 - len(report.overlap_pairs) * 50.0 - len(report.boundary_violations) * 40.0)

        # 4. Wall alignment & arrangement quality
        # Furniture items with wall_preference (beds, wardrobes, sofas, desks) get higher score when near a wall
        wall_alignment_score = 0.0
        wall_pref_count = 0
        for f in furniture_list:
            if f.wall_preference:
                wall_pref_count += 1
                b = f.bounds()
                dist_west = b[0]
                dist_south = b[1]
                dist_east = room.width - b[2]
                dist_north = room.length - b[3]
                min_dist_to_wall = min(dist_west, dist_south, dist_east, dist_north)
                
                # Desirable wall gap: 0 to 20 cm
                if min_dist_to_wall <= 25.0:
                    wall_alignment_score += 100.0
                elif min_dist_to_wall <= 60.0:
                    wall_alignment_score += 60.0
                else:
                    wall_alignment_score += 20.0

        if wall_pref_count > 0:
            arrangement_score = wall_alignment_score / wall_pref_count
        else:
            arrangement_score = 90.0

        scores = {
            "door_clearance": round(door_score, 1),
            "natural_light": round(window_score, 1),
            "collision_score": round(collision_score, 1),
            "arrangement": round(arrangement_score, 1),
        }

        return report, scores
