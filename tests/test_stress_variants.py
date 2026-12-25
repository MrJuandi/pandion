"""The same fires with drops that fail, stronger wind or drier fuel."""
from copy import deepcopy
from importlib.util import find_spec
from random import Random
import unittest

from pandion.geographic_family import canonical_hash
from pandion.stress_variants import STRESS_VARIANTS, with_stress

MOISTURE = {"dead_1h": 0.06, "dead_10h": 0.07, "dead_100h": 0.08, "dead_herbaceous": 0.06, "live_herbaceous": 0.6, "live_woody": 0.9}


def _scenario(size=10):
    scenario = {
        "scenario_id": "stress-test", "seed": 3,
        "grid": {"rows": size, "cols": size, "cell_size_m": 100},
        "fire": {"fuel_grid": [[102] * size for _ in range(size)], "burn_mask": [[r == c == 4 for c in range(size)] for r in range(size)],
                 "horizon_s": 3600.0, "wind_to_m_s": [2.0, -1.0], "moisture": dict(MOISTURE)},
        "environment": {"schema_version": "nightjar-environment-0.1", "weather_mode": "synthetic_intervals", "forcing": [
            {"start_s": 1800.0 * k, "end_s": 1800.0 * (k + 1), "available_at_s": 1800.0 * k,
             "midflame_wind_to_m_s": [2.0, 1.0 - 2 * k], "moisture": dict(MOISTURE)} for k in range(2)]},
        "aircraft": {"fleet_size": 2, "initial_position_utm": [0.0, 0.0], "refill_service_time_s": 60.0},
        "water_model": {"burning_cells": True, "max_stacked_drops": None},
    }
    scenario["scenario_hash"] = canonical_hash(scenario)
    return scenario


class StressVariantTests(unittest.TestCase):
    def test_each_variant_changes_one_thing_in_a_copy(self):
        for name in STRESS_VARIANTS:
            with self.subTest(name=name):
                scenario = _scenario()
                original = deepcopy(scenario)
                changed, = with_stress([scenario], name)
                self.assertEqual(scenario, original)
                self.assertEqual(changed["provenance"].pop("stress_variant"),
                                 {"name": name, "original_scenario_hash": original["scenario_hash"]})
                self.assertNotEqual(changed["scenario_hash"], original["scenario_hash"])
                kind, _, size = name.rpartition("_x") if "_x" in name else name.rpartition("_")
                records = [changed["fire"], *changed["environment"]["forcing"]]
                for record, before in zip(records, [original["fire"], *original["environment"]["forcing"]], strict=True):
                    wind = next(key for key in record if "wind" in key)
                    factor = float(size) if kind == "wind" else 1.0
                    self.assertEqual(record.pop(wind), [value * factor for value in before.pop(wind)])
                    dead = float(size) if kind == "dry" else 1.0
                    self.assertEqual(record.pop("moisture"), {key: value * dead if "dead" in key else value for key, value in MOISTURE.items()})
                    before.pop("moisture")
                if kind == "drops_fail":
                    self.assertEqual(changed["water_model"].pop("drop_failure"), {"rate": int(size) / 100, "seed": 0})
                for item in (changed, original):
                    item.pop("scenario_hash"), item.pop("provenance", None)
                self.assertEqual(changed, original)
        with self.assertRaisesRegex(ValueError, "Unknown stress variant"):
            with_stress([_scenario()], "slow")


@unittest.skipUnless(find_spec("pyretechnics"), "install requirements-standard.txt")
class DropFailureTests(unittest.TestCase):
    def test_wind_and_dry_variants_scale_the_simulator_defaults(self):
        from pandion.geographic_integrated import run_geographic_integrated

        scenario = _scenario()
        scenario.pop("environment")
        scenario["fire"].pop("wind_to_m_s")
        scenario["fire"].pop("moisture")

        def observe(scenario):
            return run_geographic_integrated(scenario, "no_intervention", _stop_after_steps=0)["pending_observation"]

        baseline = observe(scenario)
        wind, = with_stress([scenario], "wind_x1.25")
        dry, = with_stress([scenario], "dry_x0.75")
        self.assertEqual(observe(wind)["midflame_wind_to_m_s"], [v * 1.25 for v in baseline["midflame_wind_to_m_s"]])
        self.assertEqual(observe(dry)["fuel_moisture"],
                         {k: v * 0.75 if k.startswith("dead_") else v for k, v in baseline["fuel_moisture"].items()})

        forcing = _scenario()["environment"]
        scenario["environment"] = forcing
        wind, = with_stress([scenario], "wind_x1.25")
        self.assertNotIn("wind_to_m_s", wind["fire"])
        self.assertEqual(observe(wind)["midflame_wind_to_m_s"], [2.5, 1.25])

    def fly(self, failure=None, policy="blind_hold_aware_heuristic", **options):
        from pandion.geographic_integrated import run_geographic_integrated
        scenario = _scenario()
        if failure is not None:
            scenario["water_model"]["drop_failure"] = failure
        return run_geographic_integrated(scenario, policy, **options)

    def test_rate_zero_changes_nothing_and_rate_one_is_a_fire_without_aircraft(self):
        plain = self.fly()
        self.assertGreater(len(plain["drops"]), 3)
        lucky = self.fly({"rate": 0, "seed": 1})
        # Compared as booleans: the text of a difference between two replays takes minutes to build.
        self.assertTrue(all(lucky[key] == plain[key] for key in plain.keys() | lucky.keys() if key != "scenario_hash"))
        useless, untouched = self.fly({"rate": 1.0, "seed": 1}), self.fly(policy="no_intervention")
        self.assertTrue(useless["arrival_time_s"] == untouched["arrival_time_s"])
        self.assertLess(plain["affected_area_ha"], untouched["affected_area_ha"])
        self.assertTrue(useless["drops"] and all(drop["failed"] and not drop["treated_cells_count"] for drop in useless["drops"]))

    def test_a_failed_drop_costs_the_trip_and_is_never_shown_as_water_on_the_ground(self):
        replay = self.fly({"rate": 0.5, "seed": 0})
        failed = [drop for drop in replay["drops"] if drop.get("failed")]
        self.assertTrue(0 < len(failed) < len(replay["drops"]))
        self.assertEqual(replay["aircraft_metrics"]["total_water_dropped_l"], sum(drop["water_l"] for drop in replay["drops"]))
        worked = [drop["time_s"] for drop in replay["drops"] if drop["treated_cells_count"]]
        for decision in replay["decisions"]:
            seen, now = decision["observation"], decision["observation"]["time_s"]
            self.assertEqual(len(seen["known_treated_cells"]) + len(seen["known_burning_drops"]), sum(time <= now + 0.01 for time in worked))
            self.assertNotIn("fail", " ".join(seen))

    def test_luck_depends_on_the_drop_number_and_not_on_the_controller_or_the_rate(self):
        def luck(policy, rate):
            drops = self.fly({"rate": rate, "seed": 5}, policy)["drops"]
            return [[bool(drop.get("failed")) for drop in drops if drop["aircraft_index"] == k] for k in (0, 1)]
        for ours, other, unluckier in zip(luck("heuristic", 0.3), luck("blind_hold_aware_heuristic", 0.3), luck("heuristic", 0.6)):
            shared = min(map(len, (ours, other, unluckier)))
            self.assertGreater(shared, 2)
            self.assertEqual(ours[:shared], other[:shared])
            self.assertTrue(all(b or not a for a, b in zip(ours, unluckier)))
        # The count is per aircraft, so what one does never changes the luck of the other.
        self.assertEqual(luck("heuristic", 0.3), [[Random(f"stress-test:5:{k}:{n}").random() < 0.3 for n in range(len(drops))]
                                                  for k, drops in enumerate(luck("heuristic", 0.3))])

    def test_bad_values_are_refused(self):
        for failure in (0.2, {}, {"rate": 0.2}, {"rate": 1.2, "seed": 0}, {"rate": -0.1, "seed": 0}, {"rate": True, "seed": 0},
                        {"rate": "0.2", "seed": 0}, {"rate": float("nan"), "seed": 0}, {"rate": 0.2, "seed": 0.5}):
            with self.subTest(failure=failure), self.assertRaisesRegex(ValueError, "drop_failure"):
                self.fly(failure)


if __name__ == "__main__":
    unittest.main()
