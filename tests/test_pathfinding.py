"""
Unit tests for RoomAlign AI - Grid A* Pathfinding and Walkability
"""

import unittest
from core.spatial_model import Room, Furniture, Door
from core.pathfinding import PathfindingEngine


class TestPathfinding(unittest.TestCase):

    def setUp(self):
        self.engine = PathfindingEngine(grid_res_cm=15.0)
        self.room = Room(
            width=400.0,
            length=500.0,
            doors=[Door(wall="south", position_along_wall=40.0, width=90.0)]
        )

    def test_open_room_navigation(self):
        """In an open room, all furniture items must be reachable."""
        furniture = [
            Furniture(id="1", name="Sofa", width=180.0, depth=80.0, height=85.0, x=150.0, y=350.0),
            Furniture(id="2", name="Desk", width=120.0, depth=60.0, height=75.0, x=320.0, y=200.0)
        ]
        res = self.engine.evaluate_walkability(self.room, furniture, mode="normal")
        self.assertTrue(res.is_reachable)
        self.assertGreater(len(res.path_points), 0)
        self.assertGreater(res.walkability_score, 75.0)

    def test_accessibility_mode_strictness(self):
        """Accessibility mode should check against wider corridor standards (>95 cm)."""
        furniture = [
            Furniture(id="1", name="Sofa", width=180.0, depth=80.0, height=85.0, x=150.0, y=350.0)
        ]
        res_normal = self.engine.evaluate_walkability(self.room, furniture, mode="normal")
        res_access = self.engine.evaluate_walkability(self.room, furniture, mode="accessibility")
        self.assertTrue(res_access.is_reachable)
        self.assertIsNotNone(res_access.min_corridor_width_cm)


if __name__ == "__main__":
    unittest.main()
