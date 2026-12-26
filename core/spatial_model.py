"""
RoomAlign AI - Spatial Model
Defines spatial representations for Room, Furniture, Doors, Windows,
Clearance Zones, and Layout evaluations.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional
import math
from utils.geometry_utils import (
    Point, Polygon, rotated_rectangle_vertices,
    axis_aligned_bounds, polygon_area
)
from config import DEFAULT_CLEARANCE


@dataclass
class Door:
    """Represents an entrance or interior door."""
    wall: str  # 'north', 'south', 'east', 'west'
    position_along_wall: float  # cm from start of wall (0 to wall_length)
    width: float = 90.0  # standard door width in cm
    swing_direction: str = "inward"  # 'inward', 'outward'
    confidence: Optional[float] = None
    source: str = "default"  # 'detected', 'estimated', 'default', 'manual'

    def get_door_segment(self, room_width: float, room_length: float) -> Tuple[Point, Point]:
        """Returns the start and end point of the door opening on the wall."""
        pos = self.position_along_wall
        w = self.width
        if self.wall == "south":  # bottom (y = 0)
            return (pos, 0.0), (pos + w, 0.0)
        elif self.wall == "north":  # top (y = room_length)
            return (pos, room_length), (pos + w, room_length)
        elif self.wall == "west":  # left (x = 0)
            return (0.0, pos), (0.0, pos + w)
        elif self.wall == "east":  # right (x = room_width)
            return (room_width, pos), (room_width, pos + w)
        return (pos, 0.0), (pos + w, 0.0)

    def get_clearance_zone(self, room_width: float, room_length: float, depth: float = 90.0) -> Polygon:
        """Computes the rectangular clearance zone extending into the room from the door."""
        pos = self.position_along_wall
        w = self.width
        if self.wall == "south":
            return [(pos, 0.0), (pos + w, 0.0), (pos + w, depth), (pos, depth)]
        elif self.wall == "north":
            return [(pos, room_length - depth), (pos + w, room_length - depth), (pos + w, room_length), (pos, room_length)]
        elif self.wall == "west":
            return [(0.0, pos), (depth, pos), (depth, pos + w), (0.0, pos + w)]
        elif self.wall == "east":
            return [(room_width - depth, pos), (room_width, pos), (room_width, pos + w), (room_width - depth, pos + w)]
        return [(pos, 0.0), (pos + w, 0.0), (pos + w, depth), (pos, depth)]


@dataclass
class Window:
    """Represents a window on a wall."""
    wall: str  # 'north', 'south', 'east', 'west'
    position_along_wall: float
    width: float = 120.0
    sill_height: float = 80.0
    height: float = 120.0
    confidence: Optional[float] = None
    source: str = "default"  # 'detected', 'estimated', 'default', 'manual'

    def get_window_segment(self, room_width: float, room_length: float) -> Tuple[Point, Point]:
        pos = self.position_along_wall
        w = self.width
        if self.wall == "south":
            return (pos, 0.0), (pos + w, 0.0)
        elif self.wall == "north":
            return (pos, room_length), (pos + w, room_length)
        elif self.wall == "west":
            return (0.0, pos), (0.0, pos + w)
        elif self.wall == "east":
            return (room_width, pos), (room_width, pos + w)
        return (pos, room_length), (pos + w, room_length)

    def get_light_zone(self, room_width: float, room_length: float, depth: float = 60.0) -> Polygon:
        """Area immediately in front of window where tall furniture should be penalized."""
        pos = self.position_along_wall
        w = self.width
        if self.wall == "south":
            return [(pos, 0.0), (pos + w, 0.0), (pos + w, depth), (pos, depth)]
        elif self.wall == "north":
            return [(pos, room_length - depth), (pos + w, room_length - depth), (pos + w, room_length), (pos, room_length)]
        elif self.wall == "west":
            return [(0.0, pos), (depth, pos), (depth, pos + w), (0.0, pos + w)]
        elif self.wall == "east":
            return [(room_width - depth, pos), (room_width, pos), (room_width, pos + w), (room_width - depth, pos + w)]
        return [(pos, room_length - depth), (pos + w, room_length - depth), (pos + w, room_length), (pos, room_length)]


@dataclass
class Furniture:
    """Represents a piece of furniture in physical cm coordinates."""
    id: str
    name: str
    width: float  # cm
    depth: float  # cm
    height: float  # cm
    x: float = 0.0  # Center X coordinate in cm
    y: float = 0.0  # Center Y coordinate in cm
    rotation: float = 0.0  # 0, 90, 180, 270 degrees
    category: str = "general"
    color: str = "#3B82F6"
    confidence: Optional[float] = None
    source: str = "manual"  # 'calibrated_card', 'room_scale', 'estimated', 'preset', 'manual'
    is_fixed: bool = False  # True if existing static obstacle
    clearance_front: float = 40.0
    wall_preference: bool = False

    def footprint(self) -> Polygon:
        """Returns the 4 corner points of this furniture on the floor."""
        return rotated_rectangle_vertices(self.x, self.y, self.width, self.depth, self.rotation)

    def clearance_polygon(self, margin: float = 12.0) -> Polygon:
        """Returns the expanded footprint including minimum safety clearance."""
        return rotated_rectangle_vertices(self.x, self.y, self.width + 2 * margin, self.depth + 2 * margin, self.rotation)

    def front_clearance_polygon(self) -> Polygon:
        """Returns the clearance zone in front of the furniture (e.g. sofa legroom/desk chair)."""
        rad = math.radians(self.rotation)
        # Vector pointing 'forward' from center
        forward_x = -math.sin(rad)
        forward_y = math.cos(rad)
        dist = (self.depth / 2.0) + (self.clearance_front / 2.0)
        fcx = self.x + forward_x * dist
        fcy = self.y + forward_y * dist
        return rotated_rectangle_vertices(fcx, fcy, self.width * 0.9, self.clearance_front, self.rotation)

    def bounds(self) -> Tuple[float, float, float, float]:
        return axis_aligned_bounds(self.footprint())

    def area(self) -> float:
        return self.width * self.depth

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "width": self.width,
            "depth": self.depth,
            "height": self.height,
            "x": self.x,
            "y": self.y,
            "rotation": self.rotation,
            "category": self.category,
            "color": self.color,
            "confidence": self.confidence,
            "is_fixed": self.is_fixed,
        }


@dataclass
class Room:
    """Represents the room boundary, doors, windows, and obstacles."""
    width: float = 400.0  # cm (e.g. 4.0 meters)
    length: float = 500.0  # cm (e.g. 5.0 meters)
    height: float = 260.0  # cm (e.g. 2.6 meters ceiling)
    doors: List[Door] = field(default_factory=list)
    windows: List[Window] = field(default_factory=list)
    obstacles: List[Furniture] = field(default_factory=list)
    scale_px_per_cm: Optional[float] = None
    scale_confidence: Optional[float] = None
    scale_source: str = "none"  # 'calibration_card', 'reference_dimension', 'manual', 'none'
    dimension_source: str = "default"  # 'estimated', 'default', 'manual'

    def total_area_m2(self) -> float:
        return (self.width * self.length) / 10000.0

    def boundary_polygon(self) -> Polygon:
        return [(0.0, 0.0), (self.width, 0.0), (self.width, self.length), (0.0, self.length)]

    def door_clearance_zones(self, depth: float = 90.0) -> List[Polygon]:
        return [d.get_clearance_zone(self.width, self.length, depth) for d in self.doors]

    def window_light_zones(self, depth: float = 60.0) -> List[Polygon]:
        return [w.get_light_zone(self.width, self.length, depth) for w in self.windows]


@dataclass
class LayoutEvaluation:
    """Contains evaluated metrics and explainable rationale for a specific furniture arrangement."""
    layout_id: str
    name: str  # e.g. "Layout A - Balanced Optimal"
    score: float  # 0 to 100
    metrics: Dict[str, float]  # walkability, space_utilization, accessibility, etc.
    placements: List[Furniture]
    walking_path: List[Point] = field(default_factory=list)
    is_feasible: bool = True
    violations: List[str] = field(default_factory=list)
    reasons_chosen: List[str] = field(default_factory=list)
    reasons_rejected: List[str] = field(default_factory=list)
    mode: str = "normal"  # 'normal', 'accessibility', 'maximum_space', 'open_walkway'
