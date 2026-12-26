"""
RoomAlign AI - Scoring and Explainable AI Engine
Computes multi-criteria objective scores and generates transparent,
plain-English rationales derived strictly from actual spatial checks.
"""

from typing import List, Dict, Optional
import math
from core.spatial_model import Room, Furniture, LayoutEvaluation
from core.collision import CollisionReport
from core.pathfinding import PathResult
from config import ScoringWeights, DEFAULT_WEIGHTS, DEFAULT_CLEARANCE


# Distinct objective weight profiles used by the multi-profile optimizer
PROFILE_WEIGHTS: Dict[str, ScoringWeights] = {
    "balanced": ScoringWeights(
        walkability=0.30,
        space_utilization=0.20,
        accessibility=0.20,
        door_clearance=0.15,
        natural_light=0.10,
        arrangement_balance=0.05,
    ),
    "open_floor": ScoringWeights(
        walkability=0.20,
        space_utilization=0.30,
        accessibility=0.10,
        door_clearance=0.10,
        natural_light=0.20,
        arrangement_balance=0.10,
    ),
    "accessibility": ScoringWeights(
        walkability=0.30,
        space_utilization=0.03,
        accessibility=0.40,
        door_clearance=0.20,
        natural_light=0.02,
        arrangement_balance=0.05,
    ),
}


def compute_open_center_score(room: Room, furniture_list: List[Furniture]) -> float:
    """
    Measures how open the central floor zone is (0-100).
    Higher when furniture sits closer to the room perimeter rather than the center.
    """
    if not furniture_list:
        return 100.0
    cx = room.width / 2.0
    cy = room.length / 2.0
    max_dist = max(1.0, math.hypot(cx, cy))
    avg_norm_dist = sum(math.hypot(f.x - cx, f.y - cy) / max_dist for f in furniture_list) / len(furniture_list)
    return round(min(100.0, max(0.0, avg_norm_dist * 145.0)), 1)


class LayoutScorer:
    """Evaluates multi-objective layout quality and produces XAI explanations."""

    def __init__(self, weights: ScoringWeights = DEFAULT_WEIGHTS):
        self.weights = weights

    def score_layout(self, room: Room, furniture_list: List[Furniture],
                     collision_report: CollisionReport,
                     path_result: PathResult,
                     constraint_scores: Dict[str, float],
                     layout_id: str,
                     layout_name: str,
                     mode: str = "normal",
                     weights_override: Optional[ScoringWeights] = None,
                     min_walkway_cm: Optional[float] = None,
                     min_door_clearance_cm: Optional[float] = None,
                     profile_key: Optional[str] = None) -> LayoutEvaluation:
        """
        Combines spatial metrics into a normalized 0-100 score,
        with plain-English rationales derived strictly from actual check outputs.
        """
        w = weights_override or self.weights

        # 1. Space Utilization & Open Center Score
        total_room_area = max(1.0, room.width * room.length)
        total_furn_area = sum(f.area() for f in furniture_list)
        occupancy_ratio = total_furn_area / total_room_area

        if 0.20 <= occupancy_ratio <= 0.45:
            space_util_score = 95.0
        elif occupancy_ratio < 0.20:
            space_util_score = 70.0 + (occupancy_ratio / 0.20) * 25.0
        else:
            space_util_score = max(30.0, 95.0 - (occupancy_ratio - 0.45) * 200.0)

        open_center_score = compute_open_center_score(room, furniture_list)
        # In the Open Floor profile, blend occupancy with central floor openness
        effective_space_score = (
            (0.45 * space_util_score + 0.55 * open_center_score)
            if profile_key == "open_floor"
            else space_util_score
        )

        # 2. Accessibility Score
        min_corridor = path_result.min_corridor_width_cm
        if min_walkway_cm is not None and min_walkway_cm > 0:
            target_width = float(min_walkway_cm)
        else:
            target_width = (DEFAULT_CLEARANCE.min_walkway_accessibility
                            if (mode == "accessibility" or profile_key == "accessibility")
                            else DEFAULT_CLEARANCE.min_walkway_normal)

        door_clearance_target = (float(min_door_clearance_cm)
                                 if (min_door_clearance_cm is not None and min_door_clearance_cm > 0)
                                 else DEFAULT_CLEARANCE.min_door_clearance)

        if min_corridor >= target_width:
            access_score = min(100.0, 85.0 + ((min_corridor - target_width) / 30.0) * 15.0)
        else:
            access_score = max(20.0, (min_corridor / max(1.0, target_width)) * 80.0)

        # 3. Pull subscores
        walk_score = path_result.walkability_score
        door_score = constraint_scores.get("door_clearance", 100.0)
        light_score = constraint_scores.get("natural_light", 100.0)
        arrangement_score = constraint_scores.get("arrangement", 85.0)
        collision_score = constraint_scores.get("collision_score", 100.0)

        composite_score = (
            w.walkability * walk_score +
            w.space_utilization * effective_space_score +
            w.accessibility * access_score +
            w.door_clearance * door_score +
            w.natural_light * light_score +
            w.arrangement_balance * arrangement_score
        )

        # Apply hard physical penalties if overlap or door block occurs
        is_feasible = collision_report.is_physically_valid and path_result.is_reachable
        violations: List[str] = []
        reasons_chosen: List[str] = []
        reasons_rejected: List[str] = []

        if collision_report.has_collision:
            for pair in collision_report.overlap_pairs:
                msg = f"Overlap between {pair[0]} and {pair[1]} ({pair[2]:.1f} cm²)."
                violations.append(msg)
                reasons_rejected.append(msg)
            composite_score = max(5.0, composite_score - 50.0)

        if collision_report.has_boundary_violation:
            for bv in collision_report.boundary_violations:
                msg = f"{bv[0]} extends past room boundary by {bv[1]:.1f} cm."
                violations.append(msg)
                reasons_rejected.append(msg)
            composite_score = max(5.0, composite_score - 40.0)

        if collision_report.has_door_violation:
            for dv in collision_report.door_violations:
                msg = f"{dv[0]} intrudes into door clearance zone ({door_clearance_target:.0f} cm) by {dv[1]:.1f} cm²."
                violations.append(msg)
                reasons_rejected.append(msg)
            composite_score = max(5.0, composite_score - 45.0)

        if not path_result.is_reachable:
            for unreach in path_result.unreachable_items:
                msg = f"No clear walking path from door to {unreach}."
                violations.append(msg)
                reasons_rejected.append(msg)
            composite_score = max(5.0, composite_score - 30.0)

        if collision_report.clearance_warnings:
            for cw in collision_report.clearance_warnings[:2]:
                reasons_rejected.append(f"Tight gap between {cw[0]} and {cw[1]} (below minimum furniture gap).")

        if is_feasible:
            reasons_chosen.append(f"0 collisions detected among {len(furniture_list)} furniture items.")
            if room.doors:
                reasons_chosen.append(
                    f"Door clearance zone ({door_clearance_target:.0f} cm depth) is unobstructed."
                )
            reasons_chosen.append(
                f"Floor coverage: {round(occupancy_ratio * 100, 1)}% "
                f"(central openness index: {open_center_score:.0f}/100)."
            )
            if min_corridor >= target_width:
                reasons_chosen.append(
                    f"Minimum navigation corridor ({min_corridor:.1f} cm) meets target ({target_width:.0f} cm)."
                )
            else:
                reasons_chosen.append(
                    f"Note: Minimum corridor ({min_corridor:.1f} cm) is below target ({target_width:.0f} cm)."
                )
            if light_score >= 90:
                reasons_chosen.append("Window light zone is unobstructed by tall furniture.")
            else:
                reasons_chosen.append(f"Partial window obstruction by tall furniture (light score: {light_score:.0f}/100).")
            if profile_key == "open_floor":
                reasons_chosen.append(
                    f"Ranked by Open Floor profile (weights: space {int(w.space_utilization*100)}%, "
                    f"light {int(w.natural_light*100)}%, walk {int(w.walkability*100)}%)."
                )
            elif profile_key == "accessibility":
                reasons_chosen.append(
                    f"Ranked by Accessibility profile (weights: access {int(w.accessibility*100)}%, "
                    f"walk {int(w.walkability*100)}%, door {int(w.door_clearance*100)}%)."
                )
            elif profile_key == "balanced":
                reasons_chosen.append(
                    f"Ranked by Balanced Optimal profile (weights: walk {int(w.walkability*100)}%, "
                    f"space {int(w.space_utilization*100)}%, access {int(w.accessibility*100)}%)."
                )

        metrics = {
            "walkability": round(walk_score, 1),
            "space_utilization": round(space_util_score, 1),
            "open_center": round(open_center_score, 1),
            "accessibility": round(access_score, 1),
            "door_clearance": round(door_score, 1),
            "natural_light": round(light_score, 1),
            "arrangement": round(arrangement_score, 1),
            "collision_score": round(collision_score, 1),
            "occupancy_pct": round(occupancy_ratio * 100, 1),
            "min_corridor_cm": round(min_corridor, 1),
            "target_corridor_cm": round(target_width, 1),
            "target_door_clearance_cm": round(door_clearance_target, 1),
        }

        final_score = round(max(0.0, min(100.0, composite_score)), 1)

        return LayoutEvaluation(
            layout_id=layout_id,
            name=layout_name,
            score=final_score,
            metrics=metrics,
            placements=[f for f in furniture_list],
            walking_path=path_result.path_points,
            is_feasible=is_feasible,
            violations=violations,
            reasons_chosen=reasons_chosen,
            reasons_rejected=reasons_rejected,
            mode=profile_key or mode
        )
