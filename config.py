"""
RoomAlign AI - System Configuration
Defines default dimensions, clearance thresholds, optimization weights,
and Computer Vision parameters for spatial alignment.
"""

from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class CalibrationConfig:
    """ArUco and Calibration Card configuration."""
    aruco_dict_name: str = "DICT_4X4_50"
    marker_ids: list = field(default_factory=lambda: [0, 1, 2, 3])
    # The reference card is modeled on standard A4 / printable sheet
    # Physical distance between top-left marker (ID 0) and top-right (ID 1) in cm
    card_marker_dist_x_cm: float = 14.0
    # Physical distance between top-left marker (ID 0) and bottom-left (ID 2) in cm
    card_marker_dist_y_cm: float = 19.0
    # Reference ruler on card
    card_ruler_length_cm: float = 15.0
    # Minimum marker detection confidence
    min_confidence: float = 0.70


@dataclass
class ClearanceConfig:
    """Clearance constraints for furniture placement (in cm)."""
    # Minimum walkway width between furniture or between furniture and walls
    min_walkway_normal: float = 70.0
    min_walkway_accessibility: float = 95.0
    # Clearance in front of door swing / entry
    min_door_clearance: float = 90.0
    # Minimum clearance between distinct furniture pieces
    min_furniture_clearance: float = 12.0
    # Minimum clearance in front of seating (sofa/chair legroom)
    min_front_clearance: float = 40.0
    # Window obstruction threshold (percentage allowed: 0.0 - 1.0)
    max_window_obstruction_ratio: float = 0.25


@dataclass
class ScoringWeights:
    """Configurable weights for the multi-criteria objective function."""
    walkability: float = 0.30
    space_utilization: float = 0.20
    accessibility: float = 0.20
    door_clearance: float = 0.15
    natural_light: float = 0.10
    arrangement_balance: float = 0.05

    def to_dict(self) -> Dict[str, float]:
        return {
            "walkability": self.walkability,
            "space_utilization": self.space_utilization,
            "accessibility": self.accessibility,
            "door_clearance": self.door_clearance,
            "natural_light": self.natural_light,
            "arrangement_balance": self.arrangement_balance,
        }


@dataclass
class OptimizerConfig:
    """Hyperparameters for layout optimization search."""
    max_candidates: int = 400
    grid_step_cm: float = 15.0
    rotation_angles: list = field(default_factory=lambda: [0, 90, 180, 270])
    top_k_layouts: int = 3
    # Penalties
    collision_penalty: float = 1000.0
    boundary_violation_penalty: float = 800.0
    door_blocked_penalty: float = 600.0
    unreachable_penalty: float = 400.0


# Global defaults
DEFAULT_CALIBRATION = CalibrationConfig()
DEFAULT_CLEARANCE = ClearanceConfig()
DEFAULT_WEIGHTS = ScoringWeights()
DEFAULT_OPTIMIZER = OptimizerConfig()

# Standard furniture dimension presets (cm: width x depth x height)
FURNITURE_PRESETS: Dict[str, Dict[str, Any]] = {
    "Sofa": {
        "width": 180, "depth": 85, "height": 85,
        "category": "seating", "clearance_front": 50, "wall_preference": True,
        "color": "#3B82F6",  # vibrant blue
    },
    "Armchair": {
        "width": 80, "depth": 80, "height": 85,
        "category": "seating", "clearance_front": 40, "wall_preference": False,
        "color": "#60A5FA",
    },
    "Coffee Table": {
        "width": 100, "depth": 55, "height": 45,
        "category": "surface", "clearance_front": 20, "wall_preference": False,
        "color": "#F59E0B",  # amber
    },
    "Dining Table": {
        "width": 140, "depth": 85, "height": 75,
        "category": "surface", "clearance_front": 60, "wall_preference": False,
        "color": "#EAB308",
    },
    "Bed (Queen)": {
        "width": 160, "depth": 200, "height": 90,
        "category": "bed", "clearance_front": 60, "wall_preference": True,
        "color": "#8B5CF6",  # purple
    },
    "Bed (Single)": {
        "width": 100, "depth": 190, "height": 85,
        "category": "bed", "clearance_front": 50, "wall_preference": True,
        "color": "#A78BFA",
    },
    "Work Desk": {
        "width": 130, "depth": 65, "height": 75,
        "category": "workspace", "clearance_front": 65, "wall_preference": True,
        "color": "#10B981",  # emerald
    },
    "Bookshelf": {
        "width": 90, "depth": 35, "height": 180,
        "category": "storage", "clearance_front": 40, "wall_preference": True,
        "color": "#EC4899",  # pink
    },
    "Wardrobe": {
        "width": 120, "depth": 60, "height": 200,
        "category": "storage", "clearance_front": 70, "wall_preference": True,
        "color": "#F43F5E",  # rose
    },
    "TV Console": {
        "width": 150, "depth": 40, "height": 50,
        "category": "media", "clearance_front": 80, "wall_preference": True,
        "color": "#06B6D4",  # cyan
    },
}
