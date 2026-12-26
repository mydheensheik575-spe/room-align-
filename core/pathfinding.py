"""
RoomAlign AI - Grid-Based A* Pathfinding and Walkability Engine
Computes 2D walking paths from room entrance to all furniture objects,
detects navigation bottlenecks, and evaluates physical walkability.
"""

import heapq
import math
from typing import List, Tuple, Dict, Set, Optional
from dataclasses import dataclass, field
from utils.geometry_utils import Point, point_in_polygon
from core.spatial_model import Room, Furniture, Door
from config import DEFAULT_CLEARANCE


@dataclass
class PathResult:
    """Outcome of navigation and walkability analysis."""
    is_reachable: bool = False
    path_points: List[Point] = field(default_factory=list)
    path_length_cm: float = 0.0
    min_corridor_width_cm: float = 0.0
    bottlenecks: List[Point] = field(default_factory=list)
    unreachable_items: List[str] = field(default_factory=list)
    walkability_score: float = 0.0  # 0 to 100


class PathfindingEngine:
    """Computes grid-based navigation paths and clearance analysis."""

    def __init__(self, grid_res_cm: float = 15.0,
                 person_radius_cm: float = 25.0):
        self.res = grid_res_cm  # resolution in cm per cell
        self.person_radius = person_radius_cm

    def _build_occupancy_grid(self, room: Room, furniture_list: List[Furniture]) -> Tuple[List[List[bool]], int, int]:
        """
        Creates a 2D boolean grid where True = blocked, False = walkable.
        """
        cols = int(math.ceil(room.width / self.res))
        rows = int(math.ceil(room.length / self.res))
        grid = [[False for _ in range(cols)] for _ in range(rows)]

        # Pre-compute footprints
        polys = [f.footprint() for f in furniture_list]

        # Mark occupied cells (including buffer around furniture & fixed room obstacles)
        buffer = self.person_radius * 0.7  # person clearance
        obstacles = list(getattr(room, "obstacles", []) or [])
        buffered_polys = [f.clearance_polygon(margin=buffer) for f in (list(furniture_list) + obstacles)]

        for r in range(rows):
            cy = (r + 0.5) * self.res
            for c in range(cols):
                cx = (c + 0.5) * self.res
                
                # Check walls
                if cx < buffer or cx > (room.width - buffer) or cy < buffer or cy > (room.length - buffer):
                    grid[r][c] = True
                    continue

                # Check furniture footprints
                for bpoly in buffered_polys:
                    if point_in_polygon(cx, cy, bpoly):
                        grid[r][c] = True
                        break

        return grid, cols, rows

    def _world_to_grid(self, pt: Point, cols: int, rows: int) -> Tuple[int, int]:
        c = max(0, min(cols - 1, int(pt[0] / self.res)))
        r = max(0, min(rows - 1, int(pt[1] / self.res)))
        return c, r

    def _grid_to_world(self, c: int, r: int) -> Point:
        return (c + 0.5) * self.res, (r + 0.5) * self.res

    def _astar(self, grid: List[List[bool]], cols: int, rows: int,
               start_rc: Tuple[int, int], goal_rc: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        """Classic A* search with 8-connectivity."""
        sr, sc = start_rc
        gr, gc = goal_rc

        if (not (0 <= sr < rows and 0 <= sc < cols)) or (not (0 <= gr < rows and 0 <= gc < cols)):
            return None

        # If start or goal is marked blocked due to buffer, temporarily clear it
        grid[sr][sc] = False
        grid[gr][gc] = False

        open_set: List[Tuple[float, float, int, int]] = []
        heapq.heappush(open_set, (0.0, 0.0, sr, sc))
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], float] = {(sr, sc): 0.0}

        # 8 neighbors: cardinal and diagonal
        neighbors = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)
        ]

        while open_set:
            _, current_g, r, c = heapq.heappop(open_set)

            if (r, c) == (gr, gc):
                # Reconstruct path
                path = [(r, c)]
                while (r, c) in came_from:
                    r, c = came_from[(r, c)]
                    path.append((r, c))
                path.reverse()
                return path

            if current_g > g_score.get((r, c), float('inf')):
                continue

            for dr, dc, cost in neighbors:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    if grid[nr][nc]:
                        continue
                    tentative_g = current_g + cost
                    if tentative_g < g_score.get((nr, nc), float('inf')):
                        g_score[(nr, nc)] = tentative_g
                        # Euclidean distance heuristic
                        h = math.hypot(nr - gr, nc - gc)
                        f = tentative_g + h
                        came_from[(nr, nc)] = (r, c)
                        heapq.heappush(open_set, (f, tentative_g, nr, nc))

        return None

    def evaluate_walkability(self, room: Room, furniture_list: List[Furniture],
                             mode: str = "normal",
                             min_walkway_cm: Optional[float] = None) -> PathResult:
        """
        Runs comprehensive walkability pathfinding from the main door
        to every major furniture item and center room area.
        """
        if min_walkway_cm is not None and min_walkway_cm > 0:
            min_required_width = float(min_walkway_cm)
        else:
            min_required_width = (DEFAULT_CLEARANCE.min_walkway_accessibility
                                  if mode == "accessibility"
                                  else DEFAULT_CLEARANCE.min_walkway_normal)

        grid, cols, rows = self._build_occupancy_grid(room, furniture_list)

        # Determine start point: Door entrance
        if room.doors:
            d = room.doors[0]
            d_start, d_end = d.get_door_segment(room.width, room.length)
            door_center_x = (d_start[0] + d_end[0]) / 2.0
            door_center_y = (d_start[1] + d_end[1]) / 2.0
            
            # Step slightly inside the room from the door
            if d.wall == "south":
                start_pt = (door_center_x, 30.0)
            elif d.wall == "north":
                start_pt = (door_center_x, room.length - 30.0)
            elif d.wall == "west":
                start_pt = (30.0, door_center_y)
            else:
                start_pt = (room.width - 30.0, door_center_y)
        else:
            # Fallback door at south bottom center
            start_pt = (room.width / 2.0, 30.0)

        start_c, start_r = self._world_to_grid(start_pt, cols, rows)

        # Destinations: center of room + front interaction spot of each furniture
        goals: List[Tuple[str, Point]] = [("Room Center", (room.width / 2.0, room.length / 2.0))]
        for f in furniture_list:
            # Interaction point slightly in front of furniture
            rad = math.radians(f.rotation)
            front_x = f.x - math.sin(rad) * (f.depth / 2.0 + 35.0)
            front_y = f.y + math.cos(rad) * (f.depth / 2.0 + 35.0)
            # Bound within room
            front_x = max(20.0, min(room.width - 20.0, front_x))
            front_y = max(20.0, min(room.length - 20.0, front_y))
            goals.append((f.name, (front_x, front_y)))

        combined_path_points: List[Point] = []
        visited_nodes: Set[Tuple[int, int]] = set()
        unreachable: List[str] = []
        total_length = 0.0

        for name, goal_pt in goals:
            goal_c, goal_r = self._world_to_grid(goal_pt, cols, rows)
            path_cells = self._astar(grid, cols, rows, (start_r, start_c), (goal_r, goal_c))
            
            if path_cells:
                for r, c in path_cells:
                    if (r, c) not in visited_nodes:
                        visited_nodes.add((r, c))
                        combined_path_points.append(self._grid_to_world(c, r))
                # Add path segment length
                for idx in range(len(path_cells) - 1):
                    r1, c1 = path_cells[idx]
                    r2, c2 = path_cells[idx + 1]
                    total_length += math.hypot(c2 - c1, r2 - r1) * self.res
            else:
                unreachable.append(name)

        # Estimate clearance corridor width
        # Count free cells around visited path nodes
        min_corridor = 999.0
        bottlenecks = []
        for r, c in visited_nodes:
            # Measure clearance in 4 cardinal directions
            free_dist = 0
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                step = 1
                while step <= 10:
                    nr, nc = r + dr * step, c + dc * step
                    if 0 <= nr < rows and 0 <= nc < cols and not grid[nr][nc]:
                        step += 1
                    else:
                        break
                free_dist += (step - 1) * self.res
            avg_clearance = free_dist / 2.0
            if avg_clearance < min_corridor:
                min_corridor = avg_clearance
            if avg_clearance < min_required_width:
                bottlenecks.append(self._grid_to_world(c, r))

        if min_corridor > 500:
            min_corridor = 80.0

        # Calculate walkability score (0 - 100)
        reachability_ratio = (len(goals) - len(unreachable)) / max(1, len(goals))
        corridor_score = min(1.0, min_corridor / min_required_width)
        walk_score = (reachability_ratio * 0.7 + corridor_score * 0.3) * 100.0

        return PathResult(
            is_reachable=(len(unreachable) == 0),
            path_points=combined_path_points,
            path_length_cm=round(total_length, 1),
            min_corridor_width_cm=round(min_corridor, 1),
            bottlenecks=bottlenecks[:5],  # top 5 bottlenecks
            unreachable_items=unreachable,
            walkability_score=round(max(0.0, min(100.0, walk_score)), 1)
        )
