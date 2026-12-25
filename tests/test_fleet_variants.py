"""Fleet scenario transforms and aircraft availability in geographic flights."""
from copy import deepcopy
from importlib.util import find_spec
import unittest

from pandion.fleet_variants import with_variant
from pandion.geographic_family import canonical_hash


def _scenario():
    scenario = {
        "scenario_id": "fleet-variant-test",
        "seed": 10,
        "grid": {"rows": 4, "cols": 4, "cell_size_m": 100, "origin_utm_easting_m": 200000, "origin_utm_northing_m": 4000000},
        "fire": {"fuel_grid": [[102] * 4 for _ in range(4)],
                 "burn_mask": [[r == c == 1 for c in range(4)] for r in range(4)], "horizon_s": 3700},
        "aircraft": {"fleet_size": 2, "initial_position_utm": [200010, 4000000], "water_scooping_utm": [200000, 4000000],
                     "cruise_speed_m_s": 3, "refill_service_time_s": 20},
        "provenance": {"source": "synthetic"},
    }
    scenario["scenario_hash"] = canonical_hash(scenario)
    return scenario


class TestFleetVariants(unittest.TestCase):
    def test_positions_and_loss_variants(self):
        for name, changes in {
            "both_from_base": {"fleet_initial_positions_utm": [[200010, 4000000]]},
            "both_from_water": {"initial_position_utm": [200000, 4000000]},
            "lose_second_at_start": {"fleet_available_until_s": [None, 0]},
            "lose_second_10min": {"fleet_available_until_s": [None, 600]},
            "lose_second_30min": {"fleet_available_until_s": [None, 1800]},
        }.items():
            with self.subTest(name=name):
                self._check_variant(name, changes)

    @unittest.skipUnless(find_spec("pyretechnics"), "install requirements-standard.txt")
    def test_speed_and_refill_variants(self):
        for name, changes in {
            "slow": {"cruise_speed_m_s": 2.25},
            "fast": {"cruise_speed_m_s": 3.75},
            "slow_refill": {"refill_service_time_s": 40.0},
        }.items():
            with self.subTest(name=name):
                self._check_variant(name, changes)

    def _check_variant(self, name, changes):
        scenario = _scenario()
        original = deepcopy(scenario)
        expected = deepcopy(scenario)
        expected["aircraft"].update(changes)
        expected["provenance"]["fleet_variant"] = {"name": name, "original_scenario_hash": expected.pop("scenario_hash")}
        expected["scenario_hash"] = canonical_hash(expected)
        changed, = with_variant([scenario], name)
        self.assertEqual(changed, expected)
        self.assertNotEqual(changed["scenario_hash"], scenario["scenario_hash"])
        changed["fire"]["fuel_grid"][0][0] = 0
        self.assertEqual(scenario, original)

    def test_position_fallbacks(self):
        scenario = _scenario()
        aircraft = scenario["aircraft"]
        aircraft.pop("initial_position_utm")
        aircraft.pop("water_scooping_utm")
        aircraft["water_waypoints"] = [{"utm_easting_m": 200200}]
        based, = with_variant([scenario], "both_from_base")
        wet, = with_variant([scenario], "both_from_water")
        self.assertEqual(based["aircraft"]["fleet_initial_positions_utm"], [[200320, 4000320]])
        self.assertEqual(wet["aircraft"]["initial_position_utm"], [200200, 4000000])

    def test_rejects_unknown_variant_wrong_size_and_short_horizon(self):
        scenario = _scenario()
        with self.assertRaisesRegex(ValueError, "Unknown fleet variant"):
            with_variant([scenario], "unknown")
        for size in (1, 3, 2.5, None):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "fleet_size of 2"):
                scenario["aircraft"]["fleet_size"] = size
                with_variant([scenario], "both_from_base")
        scenario["aircraft"]["fleet_size"] = 2
        scenario["fire"]["horizon_s"] = 1800
        with self.assertRaisesRegex(ValueError, "horizon longer than 1800 s"):
            with_variant([scenario], "lose_second_30min")


@unittest.skipUnless(find_spec("pyretechnics"), "install requirements-standard.txt")
class TestFleetAvailability(unittest.TestCase):
    def setUp(self):
        from pandion.geographic_integrated import run_geographic_integrated

        self.fly = run_geographic_integrated
        self.scenario = _scenario()
        self.scenario["fire"]["horizon_s"] = 180

    def test_loss_during_drop_is_hidden_until_the_aircraft_stops(self):
        actions = [{"type": "HOLD"}, {"type": "DROP", "target_m": [300, 0]}]
        baseline = self.fly(self.scenario, "no_intervention", _actions=actions)
        self.scenario["aircraft"]["fleet_available_until_s"] = [None, 25]
        loss = self.fly(self.scenario, "no_intervention", _actions=actions)
        stopped_at = loss["aircraft_initial_state"][1]["lost_at_s"]
        self.assertEqual(stopped_at, 100)
        self.assertIsNone(loss["aircraft_initial_state"][0]["lost_at_s"])

        def prefix(replay):
            return [d["observation"] for d in replay["decisions"] if d["decision_time_s"] < stopped_at]

        self.assertEqual(prefix(baseline), prefix(loss))
        in_flight = prefix(loss)[-1]
        self.assertEqual(in_flight["time_s"], 60)
        self.assertEqual(in_flight["fleet"][1]["phase"], "transit_to_drop")
        self.assertEqual([d["decision_time_s"] for d in loss["decisions"] if d["aircraft_index"] == 1], [0])
        self.assertEqual(loss["drops"], baseline["drops"])
        self.assertEqual([(d["aircraft_index"], d["time_s"]) for d in loss["drops"]], [(1, 100)])

        last = loss["decisions"][-1]
        self.assertEqual((last["aircraft_index"], last["decision_time_s"]), (0, 120))
        other = last["observation"]["fleet"][1]
        self.assertEqual((other["position_m"], other["phase"], other["target_m"], other["busy_remaining_s"]),
                         ([300, 0], "holding", None, 60))

    def test_hold_finishes_at_its_usual_time(self):
        self.scenario["aircraft"]["fleet_available_until_s"] = [None, 30]
        replay = self.fly(self.scenario, "no_intervention")
        holds = [d for d in replay["decisions"] if d["aircraft_index"] == 1]
        self.assertEqual([(d["decision_time_s"], d["completed_at_s"]) for d in holds], [(0, 60)])
        self.assertEqual(replay["aircraft_initial_state"][1]["lost_at_s"], 60)
        observed = next(d["observation"]["fleet"][1] for d in replay["decisions"] if d["decision_time_s"] == 60)
        self.assertEqual((observed["phase"], observed["target_m"], observed["busy_remaining_s"]), ("holding", None, 120))

    def test_second_aircraft_lost_at_start(self):
        scenario, = with_variant([self.scenario], "lose_second_at_start")
        replay = self.fly(scenario, "no_intervention")
        self.assertEqual({d["aircraft_index"] for d in replay["decisions"]}, {0})
        self.assertEqual(replay["aircraft_initial_state"][1]["lost_at_s"], 0)
        other = replay["decisions"][0]["observation"]["fleet"][1]
        self.assertEqual((other["phase"], other["target_m"], other["busy_remaining_s"]), ("holding", None, 180))

    def test_both_from_water_overrides_explicit_secondary_start(self):
        self.scenario["aircraft"]["fleet_initial_positions_utm"] = [[200999, 4000999]]
        scenario, = with_variant([self.scenario], "both_from_water")
        replay = self.fly(scenario, "no_intervention")
        self.assertEqual([state["position_m"] for state in replay["aircraft_initial_state"]], [[0, 0], [0, 0]])

    def test_rejects_invalid_availability(self):
        for value in (None, {}, (None, 0), [], [None], [None, 0, None], [0, 1],
                      [None, -1], [None, float("inf")], [None, float("-inf")], [None, float("nan")], [None, "0"], [None, True]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, r"aircraft\.fleet_available_until_s"):
                self.scenario["aircraft"]["fleet_available_until_s"] = value
                self.fly(self.scenario, "no_intervention")

    def test_availability_without_a_loss_changes_nothing(self):
        from tests.test_geographic_integrated import growing_fire_scenario

        scenario = growing_fire_scenario(horizon_s=600.0)
        scenario["aircraft"]["fleet_size"] = 2
        baseline = self.fly(scenario, "heuristic")
        self.assertTrue(all("lost_at_s" not in state for state in baseline["aircraft_initial_state"]))
        scenario["aircraft"]["fleet_available_until_s"] = [None, None]
        replay = self.fly(scenario, "heuristic")
        self.assertEqual([state.pop("lost_at_s") for state in replay["aircraft_initial_state"]], [None, None])
        self.assertEqual(replay, baseline)


if __name__ == "__main__":
    unittest.main()
