"""
RoomAlign AI - Spatial Layout Optimizer
Uses hybrid heuristic constraint satisfaction, spatial candidate generation,
and three genuinely distinct scoring profiles:
  A. Balanced Optimal
  B. Open Floor & Airflow
  C. Accessibility Focused
"""

import copy
import random
import math
from typing import List, Tuple, Dict, Optional
from core.spatial_model import Room, Furniture, LayoutEvaluation
from core.collision import CollisionEngine
from core.pathfinding import PathfindingEngine
from core.constraints import ConstraintEngine
from core.scoring import LayoutScorer, PROFILE_WEIGHTS
from config import OptimizerConfig, ClearanceConfig, DEFAULT_OPTIMIZER, DEFAULT_CLEARANCE


def _placement_distance(placements_a: List[Furniture], placements_b: List[Furniture]) -> float:
    """Computes total positional + rotational difference between two layouts."""
    map_a = {f.id: f for f in placements_a}
    map_b = {f.id: f for f in placements_b}
    common_ids = set(map_a.keys()) & set(map_b.keys())
    if not common_ids:
        return 0.0
    total = 0.0
    for fid in common_ids:
        fa, fb = map_a[fid], map_b[fid]
        total += math.hypot(fa.x - fb.x, fa.y - fb.y)
        if abs(fa.rotation - fb.rotation) % 360 != 0:
            total += 25.0
    return total


class LayoutOptimizer:
    """Intelligent layout generator and constraint optimizer."""

    def __init__(self,
                 config: OptimizerConfig = DEFAULT_OPTIMIZER,
                 min_walkway_cm: Optional[float] = None,
                 min_door_clearance_cm: Optional[float] = None,
                 min_furniture_clearance_cm: Optional[float] = None):
        self.config = config
        self.min_walkway_cm = min_walkway_cm
        self.min_door_clearance_cm = (
            float(min_door_clearance_cm)
            if min_door_clearance_cm is not None
            else DEFAULT_CLEARANCE.min_door_clearance
        )
        self.min_furniture_clearance_cm = (
            float(min_furniture_clearance_cm)
            if min_furniture_clearance_cm is not None
            else DEFAULT_CLEARANCE.min_furniture_clearance
        )

        self.clearance_config = ClearanceConfig(
            min_walkway_normal=(
                float(min_walkway_cm) if min_walkway_cm is not None else DEFAULT_CLEARANCE.min_walkway_normal
            ),
            min_walkway_accessibility=(
                max(DEFAULT_CLEARANCE.min_walkway_accessibility, float(min_walkway_cm))
                if min_walkway_cm is not None else DEFAULT_CLEARANCE.min_walkway_accessibility
            ),
            min_door_clearance=self.min_door_clearance_cm,
            min_furniture_clearance=self.min_furniture_clearance_cm,
        )
        self.collision_engine = CollisionEngine(
            min_furniture_clearance=self.min_furniture_clearance_cm,
            min_door_clearance=self.min_door_clearance_cm
        )
        self.constraint_engine = ConstraintEngine(config=self.clearance_config)
        self.pathfinding_engine = PathfindingEngine()
        self.scorer = LayoutScorer()

    def _generate_wall_anchors(self, room: Room, furniture: Furniture,
                               include_center: bool = True) -> List[Tuple[float, float, float]]:
        """
        Generates candidate (x, y, rotation) positions snapped along walls,
        plus optional center-island positions for non-wall items.
        """
        candidates: List[Tuple[float, float, float]] = []
        margin = 12.0

        for rot in [0.0, 90.0, 180.0, 270.0]:
            rad = math.radians(rot)
            eff_w = abs(furniture.width * math.cos(rad)) + abs(furniture.depth * math.sin(rad))
            eff_d = abs(furniture.width * math.sin(rad)) + abs(furniture.depth * math.cos(rad))

            hw = eff_w / 2.0
            hd = eff_d / 2.0

            # 1. South wall
            y_south = hd + margin
            for x in [hw + margin, room.width / 4, room.width / 2, 3 * room.width / 4, room.width - hw - margin]:
                if hw <= x <= room.width - hw and hd <= y_south <= room.length - hd:
                    candidates.append((round(x, 1), round(y_south, 1), rot))

            # 2. North wall
            y_north = room.length - hd - margin
            for x in [hw + margin, room.width / 4, room.width / 2, 3 * room.width / 4, room.width - hw - margin]:
                if hw <= x <= room.width - hw and hd <= y_north <= room.length - hd:
                    candidates.append((round(x, 1), round(y_north, 1), rot))

            # 3. West wall
            x_west = hw + margin
            for y in [hd + margin, room.length / 4, room.length / 2, 3 * room.length / 4, room.length - hd - margin]:
                if hw <= x_west <= room.width - hw and hd <= y <= room.length - hd:
                    candidates.append((round(x_west, 1), round(y, 1), rot))

            # 4. East wall
            x_east = room.width - hw - margin
            for y in [hd + margin, room.length / 4, room.length / 2, 3 * room.length / 4, room.length - hd - margin]:
                if hw <= x_east <= room.width - hw and hd <= y <= room.length - hd:
                    candidates.append((round(x_east, 1), round(y, 1), rot))

        if include_center and not furniture.wall_preference:
            candidates.append((round(room.width / 2.0, 1), round(room.length / 2.0, 1), 0.0))
            candidates.append((round(room.width / 2.0, 1), round(room.length / 2.0, 1), 90.0))

        return candidates

    def _pick_distinct_best(self, scored_list: List[LayoutEvaluation],
                            chosen: List[LayoutEvaluation],
                            min_diff: float = 80.0) -> Optional[LayoutEvaluation]:
        """Selects the highest-scoring candidate sufficiently distinct from already-chosen layouts."""
        for ev in scored_list:
            if all(_placement_distance(ev.placements, prev.placements) >= min_diff for prev in chosen):
                return copy.deepcopy(ev)
        # Relax threshold slightly if room is tight
        for ev in scored_list:
            if all(_placement_distance(ev.placements, prev.placements) >= 20.0 for prev in chosen):
                return copy.deepcopy(ev)
        return None

    def optimize_layouts(self, room: Room, furniture_list: List[Furniture],
                         mode: str = "normal", seed: int = 42,
                         min_walkway_cm: Optional[float] = None,
                         min_door_clearance_cm: Optional[float] = None,
                         min_furniture_clearance_cm: Optional[float] = None
                         ) -> Tuple[List[LayoutEvaluation], List[LayoutEvaluation]]:
        """
        Executes spatial optimization across a pool of feasible candidates, then scores
        every candidate independently under three distinct profiles:
          - Layout A — Balanced Optimal
          - Layout B — Open Floor & Airflow (rewards perimeter openness & natural light)
          - Layout C — Accessibility Focused (enforces wider walkway threshold)

        Optional clearance overrides take precedence over __init__ values.
        Returns:
            (top_layouts, actual_rejected_layouts)
        """
        random.seed(seed)
        if not furniture_list:
            return [], []

        active_walkway = min_walkway_cm if min_walkway_cm is not None else self.min_walkway_cm
        active_door = (
            float(min_door_clearance_cm)
            if min_door_clearance_cm is not None
            else self.min_door_clearance_cm
        )
        active_furn = (
            float(min_furniture_clearance_cm)
            if min_furniture_clearance_cm is not None
            else self.min_furniture_clearance_cm
        )

        # Build local engines honoring the active slider overrides
        active_clearance = ClearanceConfig(
            min_walkway_normal=(
                float(active_walkway) if active_walkway is not None else DEFAULT_CLEARANCE.min_walkway_normal
            ),
            min_walkway_accessibility=(
                max(DEFAULT_CLEARANCE.min_walkway_accessibility, float(active_walkway))
                if active_walkway is not None else DEFAULT_CLEARANCE.min_walkway_accessibility
            ),
            min_door_clearance=active_door,
            min_furniture_clearance=active_furn,
        )
        collision_engine = CollisionEngine(
            min_furniture_clearance=active_furn,
            min_door_clearance=active_door
        )
        constraint_engine = ConstraintEngine(config=active_clearance)

        sorted_furniture = sorted(furniture_list, key=lambda f: f.area(), reverse=True)
        num_items = len(sorted_furniture)

        item_candidates_all: Dict[str, List[Tuple[float, float, float]]] = {}
        item_candidates_perim: Dict[str, List[Tuple[float, float, float]]] = {}
        for f in sorted_furniture:
            item_candidates_all[f.id] = self._generate_wall_anchors(room, f, include_center=True)
            item_candidates_perim[f.id] = self._generate_wall_anchors(room, f, include_center=False)

        # Store raw valid candidate bundles: (placement, collision_report, constraint_scores, path_normal, path_access)
        valid_bundles = []
        rejected_evaluations: List[LayoutEvaluation] = []
        seen_signatures = set()

        iterations = min(self.config.max_candidates, 360)
        attempts = 0
        walk_normal_target = (
            float(active_walkway)
            if active_walkway is not None
            else (DEFAULT_CLEARANCE.min_walkway_accessibility if mode == "accessibility" else DEFAULT_CLEARANCE.min_walkway_normal)
        )
        walk_access_target = max(DEFAULT_CLEARANCE.min_walkway_accessibility, walk_normal_target)

        while attempts < iterations:
            attempts += 1
            # Mix wall-only exploration (helps Open Floor) with full exploration
            use_perimeter_only = (attempts % 3 == 0)
            current_placement: List[Furniture] = []
            last_failed_placement: Optional[List[Furniture]] = None

            for f in sorted_furniture:
                cands = item_candidates_perim[f.id] if use_perimeter_only else item_candidates_all[f.id]
                shuffled_cands = list(cands)
                random.shuffle(shuffled_cands)

                placed = False
                for cx, cy, rot in shuffled_cands[:12]:
                    if mode == "accessibility" or (attempts % 4 == 0):
                        cx += random.choice([-10.0, 0.0, 10.0])
                        cy += random.choice([-10.0, 0.0, 10.0])

                    test_f = copy.deepcopy(f)
                    test_f.x = cx
                    test_f.y = cy
                    test_f.rotation = rot

                    test_report = collision_engine.check_layout(room, current_placement + [test_f])
                    if test_report.is_physically_valid:
                        current_placement.append(test_f)
                        placed = True
                        break
                    elif last_failed_placement is None and len(rejected_evaluations) < 6:
                        # Record the ACTUAL conflicting attempt instead of inventing fake coordinates
                        last_failed_placement = current_placement + [test_f]

                if not placed:
                    break

            if len(current_placement) == num_items:
                sig = tuple((f.id, round(f.x / 10.0), round(f.y / 10.0), int(f.rotation)) for f in current_placement)
                if sig in seen_signatures:
                    continue
                seen_signatures.add(sig)

                report, c_scores = constraint_engine.evaluate_constraints(room, current_placement, mode=mode)
                path_normal = self.pathfinding_engine.evaluate_walkability(
                    room, current_placement, mode="normal", min_walkway_cm=walk_normal_target
                )
                path_access = self.pathfinding_engine.evaluate_walkability(
                    room, current_placement, mode="accessibility", min_walkway_cm=walk_access_target
                )

                if report.is_physically_valid and path_normal.is_reachable:
                    valid_bundles.append((current_placement, report, c_scores, path_normal, path_access))
                elif len(rejected_evaluations) < 6:
                    rej_eval = self.scorer.score_layout(
                        room, current_placement, report, path_normal, c_scores,
                        layout_id=f"rejected_{len(rejected_evaluations)+1}",
                        layout_name="Rejected Candidate",
                        mode=mode,
                        min_walkway_cm=walk_normal_target,
                        min_door_clearance_cm=active_door
                    )
                    rejected_evaluations.append(rej_eval)
            elif last_failed_placement is not None and len(rejected_evaluations) < 6:
                rep, c_scores = constraint_engine.evaluate_constraints(room, last_failed_placement, mode=mode)
                if not rep.is_physically_valid:
                    path_res = self.pathfinding_engine.evaluate_walkability(
                        room, last_failed_placement, mode=mode, min_walkway_cm=walk_normal_target
                    )
                    rej_eval = self.scorer.score_layout(
                        room, last_failed_placement, rep, path_res, c_scores,
                        layout_id=f"rejected_{len(rejected_evaluations)+1}",
                        layout_name="Rejected Candidate",
                        mode=mode,
                        min_walkway_cm=walk_normal_target,
                        min_door_clearance_cm=active_door
                    )
                    if rej_eval.reasons_rejected:
                        rejected_evaluations.append(rej_eval)

        # Fallback if no valid complete placement was found
        if not valid_bundles:
            safe_placement: List[Furniture] = []
            for f in sorted_furniture:
                for cx, cy, rot in item_candidates_perim[f.id]:
                    test_f = copy.deepcopy(f)
                    test_f.x = cx
                    test_f.y = cy
                    test_f.rotation = rot
                    rep = collision_engine.check_layout(room, safe_placement + [test_f])
                    if rep.is_physically_valid:
                        safe_placement.append(test_f)
                        break
            if safe_placement:
                rep, c_scores = constraint_engine.evaluate_constraints(room, safe_placement, mode=mode)
                path_normal = self.pathfinding_engine.evaluate_walkability(
                    room, safe_placement, mode="normal", min_walkway_cm=walk_normal_target
                )
                path_access = self.pathfinding_engine.evaluate_walkability(
                    room, safe_placement, mode="accessibility", min_walkway_cm=walk_access_target
                )
                valid_bundles.append((safe_placement, rep, c_scores, path_normal, path_access))

        if not valid_bundles:
            return [], rejected_evaluations[:3]

        # Score the candidate pool independently under EACH of the three distinct profiles
        balanced_evals: List[LayoutEvaluation] = []
        open_floor_evals: List[LayoutEvaluation] = []
        accessibility_evals: List[LayoutEvaluation] = []

        for idx, (placement, rep, c_scores, path_normal, path_access) in enumerate(valid_bundles):
            balanced_evals.append(self.scorer.score_layout(
                room, placement, rep, path_normal, c_scores,
                layout_id=f"bal_{idx}",
                layout_name="Layout A — Balanced Optimal",
                mode=mode,
                weights_override=PROFILE_WEIGHTS["balanced"],
                min_walkway_cm=walk_normal_target,
                min_door_clearance_cm=active_door,
                profile_key="balanced"
            ))
            open_floor_evals.append(self.scorer.score_layout(
                room, placement, rep, path_normal, c_scores,
                layout_id=f"open_{idx}",
                layout_name="Layout B — Open Floor & Airflow",
                mode="open_floor",
                weights_override=PROFILE_WEIGHTS["open_floor"],
                min_walkway_cm=walk_normal_target,
                min_door_clearance_cm=active_door,
                profile_key="open_floor"
            ))
            accessibility_evals.append(self.scorer.score_layout(
                room, placement, rep, path_access, c_scores,
                layout_id=f"acc_{idx}",
                layout_name="Layout C — Accessibility Focused",
                mode="accessibility",
                weights_override=PROFILE_WEIGHTS["accessibility"],
                min_walkway_cm=walk_access_target,
                min_door_clearance_cm=active_door,
                profile_key="accessibility"
            ))

        balanced_evals.sort(key=lambda ev: ev.score, reverse=True)
        open_floor_evals.sort(key=lambda ev: (ev.score, ev.metrics.get("open_center", 0.0)), reverse=True)
        accessibility_evals.sort(key=lambda ev: (ev.score, ev.metrics.get("min_corridor_cm", 0.0)), reverse=True)

        top_3: List[LayoutEvaluation] = []

        # Layout A — Balanced Optimal
        l_a = copy.deepcopy(balanced_evals[0])
        l_a.layout_id = "layout_a"
        l_a.name = "Layout A — Balanced Optimal"
        top_3.append(l_a)

        # Layout B — Open Floor & Airflow (distinct from A)
        l_b = self._pick_distinct_best(open_floor_evals, top_3, min_diff=80.0)
        if l_b is not None:
            l_b.layout_id = "layout_b"
            l_b.name = "Layout B — Open Floor & Airflow"
            top_3.append(l_b)

        # Layout C — Accessibility Focused (distinct from A and B)
        l_c = self._pick_distinct_best(accessibility_evals, top_3, min_diff=80.0)
        if l_c is not None:
            l_c.layout_id = "layout_c"
            l_c.name = "Layout C — Accessibility Focused"
            top_3.append(l_c)

        # Deduplicate rejected explanation entries cleanly
        unique_rejected: List[LayoutEvaluation] = []
        seen_rej_msgs = set()
        for rej in rejected_evaluations:
            key = tuple(rej.reasons_rejected[:2])
            if key and key not in seen_rej_msgs:
                seen_rej_msgs.add(key)
                unique_rejected.append(rej)

        return top_3, unique_rejected[:3]
