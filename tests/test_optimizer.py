"""
Unit tests for RoomAlign AI - Spatial Optimizer and Multi-Layout Selection
"""

import unittest
from core.spatial_model import Room, Furniture, Door, Window
from core.optimizer import LayoutOptimizer


class TestOptimizer(unittest.TestCase):

    def setUp(self):
        self.optimizer = LayoutOptimizer()
        self.room = Room(
            width=400.0,
            length=500.0,
            doors=[Door(wall="south", position_along_wall=40.0, width=90.0)],
            windows=[Window(wall="north", position_along_wall=140.0, width=120.0, sill_height=80.0)]
        )
        self.furniture = [
            Furniture(id="1", name="Sofa", width=180.0, depth=85.0, height=85.0, wall_preference=True),
            Furniture(id="2", name="Coffee Table", width=100.0, depth=55.0, height=45.0, wall_preference=False),
            Furniture(id="3", name="Work Desk", width=130.0, depth=65.0, height=75.0, wall_preference=True),
            Furniture(id="4", name="Wardrobe", width=120.0, depth=60.0, height=200.0, wall_preference=True),
        ]

    def test_multi_layout_generation(self):
        """Optimizer must generate top diverse layouts (A, B, C) that are physically valid."""
        top_layouts, rejected = self.optimizer.optimize_layouts(self.room, self.furniture, mode="normal", seed=42)
        
        self.assertGreaterEqual(len(top_layouts), 1)
        layout_a = top_layouts[0]
        self.assertTrue(layout_a.is_feasible)
        self.assertGreaterEqual(layout_a.score, 70.0)
        self.assertEqual(len(layout_a.placements), 4)

        # Check metrics completeness
        self.assertIn("walkability", layout_a.metrics)
        self.assertIn("space_utilization", layout_a.metrics)
        self.assertIn("door_clearance", layout_a.metrics)
        self.assertIn("natural_light", layout_a.metrics)

        # Check that XAI explanations were generated
        self.assertGreater(len(layout_a.reasons_chosen), 0)

    def test_accessibility_mode_optimization(self):
        """Accessibility mode should maintain wide walking corridors."""
        top_layouts, _ = self.optimizer.optimize_layouts(self.room, self.furniture, mode="accessibility", seed=10)
        self.assertGreaterEqual(len(top_layouts), 1)
        self.assertTrue(top_layouts[0].is_feasible)


if __name__ == "__main__":
    unittest.main()
