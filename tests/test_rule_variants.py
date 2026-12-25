from importlib.util import find_spec
import math
import unittest

from experiments.rules.variants import View, term, variant


def observation(burning, *, wind=(2.0, 0.0), drops=(), fleet=()):
    cells = [[{"fire_detected": False} for _ in range(12)] for _ in range(9)]
    for (r, c), heat in burning.items():
        cells[r][c] = {"fire_detected": True, "visible_state": "burning", "arrival_time_s": 0, "thermal_byte": heat}
    return {"fire": {"cells": cells}, "fuel_model": [["GR1"] * 12 for _ in cells], "cell_size_m": 100,
            "elevation_m": [[0] * 12 for _ in cells], "midflame_wind_to_m_s": wind, "known_burning_drops": drops,
            "aircraft": {"position_m": [0, 0]}, "fleet": fleet, "time_s": 600, "water_on_burning": True}


@unittest.skipUnless(find_spec("torch") and find_spec("pyretechnics"), "requires torch and pyretechnics")
class RuleVariantTests(unittest.TestCase):
    def test_isolation_counts_only_other_burning_cells_within_two_cells(self):
        obs = observation({(4, 4): 90, (4, 6): 90, (5, 5): 90, (6, 6): 90, (1, 9): 110})
        obs["fire"]["cells"][4][2] = {"fire_detected": True, "visible_state": "burned", "fire_state": "burning"}
        obs["fire"]["cells"][2][4] = None
        view = View(obs)
        self.assertEqual(term("isolated")(view, (4, 4)), 2)
        self.assertEqual(term("isolated")(view, (1, 9)), 0)
        self.assertEqual(term("sparse6")(view, (4, 4)), 92)

    def test_wind_position_and_head_distance(self):
        burning = {(2, 1): 90, (2, 2): 90, (2, 3): 90, (6, 7): 90, (6, 8): 90, (6, 9): 90}
        view = View(observation(burning))
        self.assertEqual(term("focusrear")(view, (6, 7)), 0)
        self.assertEqual(term("focusrear")(view, (6, 8)), 0.5)
        self.assertEqual(term("firerear")(view, (6, 7)), 0.75)
        self.assertEqual(term("firerear")(view, (2, 1)), 0)
        self.assertEqual(term("rear20")(view, (6, 7)), 95)  # brightness 90, 10 minutes alight, 0.75 of the way to the head
        self.assertEqual(term("farhead")(view, (6, 9)), 0)
        self.assertEqual(term("farhead")(view, (2, 1)), -math.hypot(4, 8))
        west = View(observation(burning, wind=(-3.0, 0.0)))
        self.assertEqual(term("firerear")(west, (6, 9)), 0)
        calm = View(observation(burning, wind=(0.0, 0.0)))
        self.assertEqual(term("firerear")(calm, (6, 9)), 0.5)
        self.assertEqual(term("farhead")(calm, (6, 9)), 0)

    def test_early_rule_switches_to_finishing_order_at_fleet_drop_count(self):
        burning = {(2, 1): 80, (2, 2): 100, (6, 9): 160}
        choose = variant("early4_isolated+most+score0_1_0")
        cells = [[2, 1], [2, 2], [6, 9]]
        self.assertEqual(choose(observation(burning, drops=[(8, 11)] * 3), cells), [6, 9])
        self.assertEqual(choose(observation(burning, drops=[(8, 11)] * 4), cells), [2, 1])
        self.assertEqual(choose(observation(burning, drops=[(8, 11)] * 3 + [(2, 2)]), cells), [2, 2])

    def test_focus_gain_recomputes_drop_need_from_observed_resistance(self):
        burning = {(2, 2): 150, (2, 3): 160, (6, 8): 80}
        cells = [[2, 2], [2, 3], [6, 8]]
        choose = variant("focusgain+most+score0_1_0")
        obs = observation(burning)
        obs["fuel_model"][5][8] = "NONE"
        self.assertEqual(choose(obs, cells), [2, 2])
        obs["known_burning_drops"] = [(6, 8)] * 4
        self.assertEqual(choose(obs, cells), [6, 8])
        obs["known_burning_drops"] = [(2, 3)]
        self.assertEqual(choose(obs, cells), [2, 3])

    def test_fleet_shares_foci_using_only_pending_targets(self):
        burning = {(2, 1): 80, (2, 2): 100, (6, 9): 160}
        fleet = [{"index": 1, "phase": "transit_to_drop", "target_m": [100, 200]}]
        obs = observation(burning, fleet=fleet)
        obs["fuel_model"][5][9] = "NONE"  # leaves the far focus 5 open edges for its drop; the near one has 7 per drop
        cells = [[2, 2], [6, 9]]
        self.assertEqual(variant("focusgain+most+score0_1_0")(obs, cells), [2, 2])
        self.assertEqual(variant("elsewhere+focusgain+most+score0_1_0")(obs, cells), [6, 9])
        self.assertEqual(variant("together+focusgain+most+score0_1_0")(obs, cells), [2, 2])
        fleet[0]["phase"] = "refill"
        self.assertEqual(variant("elsewhere+focusgain+most+score0_1_0")(obs, cells), [2, 2])
