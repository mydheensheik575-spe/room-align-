"""
Unit tests for RoomAlign AI - Collision, Boundary, and Door Constraints
"""

import unittest
from core.spatial_model import Room, Furniture, Door, Window
from core.collision import CollisionEngine
from utils.geometry_utils import polygons_intersect, polygon_intersection_area


class TestCollision(unittest.TestCase):

    def setUp(self):
        self.engine = CollisionEngine(min_furniture_clearance=12.0, min_door_clearance=90.0)
        self.room = Room(
            width=400.0,
            length=500.0,
            doors=[Door(wall="south", position_along_wall=50.0, width=90.0)],
            windows=[Window(wall="north", position_along_wall=100.0, width=120.0, sill_height=80.0)]
        )

    def test_direct_collision_detection(self):
        """Two overlapping items must trigger has_collision = True."""
        f1 = Furniture(id="1", name="Sofa", width=180.0, depth=80.0, height=85.0, x=150.0, y=200.0)
        # Position f2 overlapping f1
        f2 = Furniture(id="2", name="Coffee Table", width=100.0, depth=50.0, height=45.0, x=170.0, y=210.0)
        
        report = self.engine.check_layout(self.room, [f1, f2])
        self.assertTrue(report.has_collision)
        self.assertFalse(report.is_physically_valid)
        self.assertEqual(len(report.overlap_pairs), 1)

    def test_clear_separated_furniture(self):
        """Two well-separated items must not collide."""
        f1 = Furniture(id="1", name="Sofa", width=180.0, depth=80.0, height=85.0, x=100.0, y=300.0)
        f2 = Furniture(id="2", name="Desk", width=120.0, depth=60.0, height=75.0, x=300.0, y=150.0)
        
        report = self.engine.check_layout(self.room, [f1, f2])
        self.assertFalse(report.has_collision)
        self.assertTrue(report.is_physically_valid)

    def test_boundary_overflow_detection(self):
        """Furniture extending outside the room perimeter must be flagged."""
        # Placed at x=390 with width 100 -> extends to 440 (exceeds room.width=400)
        f_outside = Furniture(id="3", name="Wardrobe", width=100.0, depth=60.0, height=200.0, x=380.0, y=250.0)
        report = self.engine.check_layout(self.room, [f_outside])
        self.assertTrue(report.has_boundary_violation)
        self.assertFalse(report.is_physically_valid)

    def test_door_clearance_obstruction(self):
        """Furniture placed directly in front of the door swing must trigger door violation."""
        # Door is at South wall (y=0), position_along_wall=50 to 140
        # Place sofa inside door zone (y=40)
        f_door_block = Furniture(id="4", name="Sofa", width=160.0, depth=80.0, height=85.0, x=90.0, y=40.0)
        report = self.engine.check_layout(self.room, [f_door_block])
        self.assertTrue(report.has_door_violation)
        self.assertFalse(report.is_physically_valid)


if __name__ == "__main__":
    unittest.main()
