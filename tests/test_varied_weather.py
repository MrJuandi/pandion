"""Tests for the training copies of a fire with another synthetic hour (D-169)."""
from copy import deepcopy
from math import hypot
import random
import unittest
from unittest.mock import patch

from pandion.augmentation import NUM_TRANSFORMS, augment_scenario, transform_vector
from pandion.geographic_family import build_synthetic_cems_fixture, canonical_hash, generate_geographic_scenario
from pandion.geographic_integrated import run_geographic_integrated
from pandion.multi_ignition_family import derive_scenario
from pandion.varied_weather import new_fires, vary_weather

try:
    import torch
except ImportError:
    torch = None


def scenario():
    fixture = build_synthetic_cems_fixture("EMSR578", utm_zone=31, rows=50, cols=50)
    parent = generate_geographic_scenario(fixture, index=0, split="development", window_rows=40, window_cols=40,
                                          horizon_s=1800.0)
    parent["fire"]["burn_mask"] = [[8 <= r < 32 and 8 <= c < 32 for c in range(40)] for r in range(40)]
    parent.pop("environment", None)
    parent.pop("scenario_hash")
    parent["scenario_hash"] = canonical_hash(parent)
    return derive_scenario(parent, 0, corrected=True)


class NewFiresTests(unittest.TestCase):
    def test_only_the_fires_and_the_labels_change(self):
        case = scenario()
        before = deepcopy(case)
        copy = new_fires(case, 7)
        self.assertEqual(case, before)
        self.assertNotEqual(copy["fire"].pop("burn_mask"), before["fire"].pop("burn_mask"))
        self.assertEqual(copy["scenario_hash"], new_fires(case, 7)["scenario_hash"])
        self.assertNotEqual(copy["scenario_hash"], new_fires(case, 8)["scenario_hash"])
        for item in (before, copy):
            for key in ("scenario_id", "scenario_hash", "provenance"):
                item.pop(key)
        self.assertEqual(copy, before)

    def test_the_fires_are_apart_and_on_burnable_ground(self):
        case = scenario()
        for seed in range(30):
            copy = new_fires(case, seed)
            foci = [tuple(f["centre_row_col"]) for f in copy["provenance"]["foci"]]
            self.assertTrue(2 <= len(foci) <= 4)
            self.assertEqual({(r, c) for r, row in enumerate(copy["fire"]["burn_mask"]) for c, lit in enumerate(row) if lit}, set(foci))
            self.assertTrue(all(max(abs(a - c), abs(b - d)) >= 6 for a, b in foci for c, d in foci if (a, b) != (c, d)))
        self.assertGreater(run_geographic_integrated(new_fires(case, 3), policy="heuristic")["affected_area_ha"], 0)

    def test_the_record_of_a_turned_copy_says_where_its_fires_are(self):
        case = vary_weather(new_fires(scenario(), 3), 5)
        self.assertEqual(case["provenance"]["assumptions"]["initial_state"], "synthetic_multi_focus_anywhere_on_the_map")
        wind = case["environment"]["synthetic_wind"]["base_wind_to_m_s"]
        for t in range(NUM_TRANSFORMS):
            copy = augment_scenario(case, t)
            foci = {tuple(f["centre_row_col"]) for f in copy["provenance"]["foci"]}
            self.assertEqual({(r, c) for r, row in enumerate(copy["fire"]["burn_mask"]) for c, lit in enumerate(row) if lit}, foci)
            self.assertEqual(copy["environment"]["synthetic_wind"]["base_wind_to_m_s"], list(transform_vector(wind, t)))

    def test_a_map_with_little_ground_keeps_its_fires(self):
        case = scenario()
        case["fire"]["fuel_grid"] = [[0] * 40 for _ in range(40)]
        self.assertIs(new_fires(case, 1), case)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_training_starts_the_fires_elsewhere(self):
        from pandion.geographic_ppo import train_geographic_ppo
        seen = []

        def note(case, seed):
            seen.append(seed)
            return new_fires(case, seed)

        random.seed(0)
        with patch("pandion.varied_weather.new_fires", note):
            train_geographic_ppo([scenario()], updates=2, episodes_per_update=2, new_fires=True, vary_weather=True,
                                 input_mode="cells", action_mode="parametric")
        self.assertEqual(len(set(seen)), 4)


class VariedWeatherTests(unittest.TestCase):
    def setUp(self):
        self.scenario = scenario()

    def test_only_the_weather_and_the_labels_change(self):
        before = deepcopy(self.scenario)
        copy = vary_weather(self.scenario, 7)
        self.assertEqual(self.scenario, before)
        self.assertNotEqual(copy["environment"]["forcing"], before["environment"]["forcing"])
        for item in (before, copy):
            for key in ("scenario_id", "scenario_hash"):
                item.pop(key)
            item["provenance"].pop("varied_weather", None)
            item["environment"].pop("forcing")
            item["environment"]["synthetic_wind"].pop("base_wind_to_m_s")
            for key in ("wind_to_m_s", "moisture"):
                item["fire"].pop(key)
        self.assertEqual(copy, before)

    def test_the_seed_decides_the_hour_and_the_hash_matches(self):
        one, same, other = (vary_weather(self.scenario, seed) for seed in (1, 1, 2))
        self.assertEqual(one, same)
        self.assertNotEqual(one["environment"]["forcing"], other["environment"]["forcing"])
        self.assertEqual(one["scenario_hash"], canonical_hash({k: v for k, v in one.items() if k != "scenario_hash"}))

    def test_the_hour_stays_in_the_range_of_the_family(self):
        old = self.scenario["environment"]["forcing"]
        for seed in range(60):
            copy = vary_weather(self.scenario, seed)
            hours = copy["environment"]["forcing"]
            self.assertEqual([(h["start_s"], h["end_s"], h["available_at_s"]) for h in hours],
                             [(h["start_s"], h["end_s"], h["available_at_s"]) for h in old])
            self.assertEqual(copy["fire"]["wind_to_m_s"], hours[0]["midflame_wind_to_m_s"])
            for hour in hours:
                self.assertEqual(hour["moisture"], copy["fire"]["moisture"])
                self.assertTrue(0.499 <= hypot(*hour["midflame_wind_to_m_s"]) <= 6.001)
                dead = hour["moisture"]["dead_1h"]
                self.assertTrue(0.03 <= dead <= 0.12)
                self.assertLessEqual(abs(dead - old[0]["moisture"]["dead_1h"]), 0.015001)
                self.assertAlmostEqual(hour["moisture"]["live_herbaceous"] - old[0]["moisture"]["live_herbaceous"],
                                       10 * (dead - old[0]["moisture"]["dead_1h"]), places=4)

    def test_the_copy_flies(self):
        self.assertGreater(run_geographic_integrated(vary_weather(self.scenario, 3), policy="heuristic")["affected_area_ha"], 0)

    def test_measured_weather_is_left_alone(self):
        self.scenario["environment"].pop("synthetic_wind")
        self.assertIs(vary_weather(self.scenario, 1), self.scenario)

    @unittest.skipIf(torch is None, "needs PyTorch")
    def test_training_draws_new_hours_and_prepares_each_one_once(self):
        from pandion.geographic_ppo import train_geographic_ppo
        drawn = []

        def note(case, seed):
            drawn.append(seed)
            return vary_weather(case, seed)

        random.seed(3)
        torch.manual_seed(0)
        with patch("pandion.varied_weather.vary_weather", note):
            train_geographic_ppo([self.scenario], updates=3, episodes_per_update=2, augment=True, vary_weather=True,
                                 rollout_workers=2, input_mode="cells", gamma=1.0, vine_states=1, vine_actions=2,
                                 skip_forced=True)
        self.assertEqual(len(drawn), 6)
        self.assertEqual(len(set(drawn)), 6)


if __name__ == "__main__":
    unittest.main()
