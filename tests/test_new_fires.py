"""Criteria of the inventory of new fires (docs/NEW_FIRES.md)."""
import importlib.util
from pathlib import Path
import unittest

from pandion.cems_catalog import ACTIVATIONS, FIXED_SPLIT_INCIDENTS

SOURCE = Path(__file__).resolve().parents[1] / "experiments/new-fires/inventory.py"
spec = importlib.util.spec_from_file_location("new_fires_inventory", SOURCE)
I = importlib.util.module_from_spec(spec)
spec.loader.exec_module(I)

GOOD = {"burnt_ha": 900.0, "window_shape": [40, 40], "window_burnt_cells": 400, "nearest_km": 80.0,
        "burnable_share": 0.9, "two_foci": True, "water_km": 12.0}


class InventoryTests(unittest.TestCase):
    def test_every_used_fire_has_a_known_window(self):
        self.assertEqual(set(I.KNOWN), set(ACTIVATIONS))
        self.assertTrue(set(FIXED_SPLIT_INCIDENTS["reserved"]) <= set(I.KNOWN))

    def test_each_criterion_rejects_on_its_own(self):
        self.assertEqual(I.reasons(GOOD), [])
        for change in ({"burnt_ha": 299.0}, {"window_shape": [39, 40]}, {"window_burnt_cells": 99}, {"burnable_share": 0.49},
                       {"two_foci": False}, {"water_km": None}, {"water_km": 30.1}, {"nearest_km": 9.9}):
            self.assertEqual(len(I.reasons({**GOOD, **change})), 1, change)

    def test_without_land_cover_only_the_other_criteria_count(self):
        early = {k: GOOD[k] for k in ("burnt_ha", "window_shape", "window_burnt_cells", "nearest_km")}
        self.assertEqual(I.reasons(early), [])
        self.assertEqual(I.reasons({**early, "burnt_ha": 10.0}), ["burnt area under 300 ha"])

    def test_distance(self):
        self.assertAlmostEqual(I.distance_km((0.0, 40.0), (0.0, 41.0)), 110.9, places=1)
        self.assertAlmostEqual(I.distance_km((0.0, 60.0), (1.0, 60.0)), 55.66, places=1)


if __name__ == "__main__":
    unittest.main()
