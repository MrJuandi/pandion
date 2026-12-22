"""Tests for the water-parameter sensitivity tool."""

import unittest

from pandion import geographic_integrated as gi
from pandion import water_sensitivity as ws


class WaterSensitivityTests(unittest.TestCase):
    def tearDown(self):
        ws.apply_variant(ws.BASE_LIMITS, 1.0)

    def test_variants_change_hold_limits_and_delay(self):
        ws.apply_variant(((1, 500.0), (3, 1600.0)), 0.0)
        self.assertEqual(gi.drops_needed(400.0), 1)
        self.assertEqual(gi.drops_needed(900.0), 3)
        self.assertEqual(gi.drops_needed(2000.0), float("inf"))
        self.assertEqual(gi.WATER_HEATING_KJ_KG + gi.WATER_EVAPORATION_KJ_KG, 0.0)
        ws.apply_variant(ws.BASE_LIMITS, 1.0)
        self.assertEqual(gi.drops_needed(900.0), 1)
        self.assertAlmostEqual(gi.WATER_HEATING_KJ_KG + gi.WATER_EVAPORATION_KJ_KG, 4.186 * 80.0 + 2257.0)

    def test_baseline_variant_matches_simulator_defaults(self):
        name, limits, scale = ws.VARIANTS[0]
        self.assertEqual(name, "baseline")
        self.assertEqual(limits, gi.DROP_HOLD_LIMITS_KW_M)
        self.assertEqual(scale, 1.0)

    def test_summary_reports_growth_prevented_and_gap_to_containment(self):
        rows = []
        cases = (("a", 2.0, 10.0, 6.0, 7.0), ("b", 8.0, 30.0, 24.0, 23.0))
        for scenario, initial, none, heuristic, containment in cases:
            rows += [(scenario, "baseline", "no_intervention", none, initial),
                     (scenario, "baseline", "heuristic", heuristic, initial),
                     (scenario, "baseline", "containment_heuristic", containment, initial)]
        (row,) = ws.summarize(rows)
        self.assertEqual(row["initial_ha"], 5.0)
        self.assertEqual(row["no_intervention_ha"], 20.0)
        self.assertEqual(row["heuristic_ha"], 15.0)
        self.assertEqual(row["growth_prevented_by_heuristic_pct"], 33.3)
        self.assertEqual(row["heuristic_minus_containment_ha"], 0.0)

    def test_summary_has_no_percentage_without_growth(self):
        (row,) = ws.summarize([
            ("a", "baseline", policy, 2.0, 2.0)
            for policy in ("no_intervention", *ws.POLICIES)
        ])
        self.assertIsNone(row["growth_prevented_by_heuristic_pct"])


if __name__ == "__main__":
    unittest.main()
