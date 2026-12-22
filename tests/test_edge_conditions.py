"""Behaviour at the edges of the supported configurations (D-116)."""

from copy import deepcopy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pandion.action_features import target_feature_array
from pandion.environment import MOISTURE_KEYS
from pandion.geographic_integrated import geographic_episode, run_geographic_integrated
from pandion.geographic_training_env import GeographicTrainingEnv, reference_area_curve
from pandion.learned_burn import burn_channels
from pandion.learned_spread import cached_head_speed, learned_head_speed
from pandion.parametric_actions import FrontierActionMapper, ParametricActionMapper
from pandion.policies import NONBURNABLE_CODES, candidate_cells, choose_order
from pandion.policy_inputs import fuel_family
from pandion.vine import allocate_vine_states
from tests.test_water_on_burning import HOLD, REFILL, burning_corridor, corridor


def drop(x, y=0.0):
    return {"type": "DROP", "target_m": [x, y]}


def first_observation(scenario):
    return next(geographic_episode(scenario, "no_intervention"))[0]


class KnockdownTests(unittest.TestCase):
    def test_a_knocked_down_cell_stays_out_when_another_front_reaches_its_last_neighbour(self):
        scenario = burning_corridor(-1.0)
        scenario["grid"]["cols"] = 3
        scenario["fire"].update(fuel_grid=[[101, 102, 102]], burn_mask=[[True, False, True]], horizon_s=1000)
        scenario["aircraft"]["initial_position_utm"] = [0.0, 0.0]
        replay = run_geographic_integrated(scenario, "no_intervention", _actions=[drop(0)])
        self.assertIsNotNone(replay["arrival_time_s"][0][1])
        cells = [d["observation"]["fire"]["cells"][0][0] for d in replay["decisions"][1:]]
        self.assertGreater(len(cells), 10)
        self.assertEqual({cell["visible_state"] for cell in cells}, {"burned"})
        self.assertEqual({cell["thermal_byte"] for cell in cells}, {None})


class NonburnableCodeTests(unittest.TestCase):
    def test_codes_are_those_of_the_fuel_catalogue(self):
        from pyretechnics import fuel_models
        catalogue = {code for code in range(1, 300) if fuel_models.fuel_model_exists(code)
                     and not fuel_models.get_fuel_model(code)["burnable"]}
        self.assertEqual(set(NONBURNABLE_CODES), catalogue)

    def test_no_rule_mapper_or_learned_map_uses_them_as_fuel(self):
        for code in NONBURNABLE_CODES:
            with self.subTest(code=code):
                scenario = corridor()
                scenario["fire"]["fuel_grid"] = [[102, code]]
                observation = first_observation(scenario)
                self.assertEqual(candidate_cells(observation), [])
                self.assertEqual(choose_order("heuristic", observation), HOLD)
                self.assertEqual(burn_channels(observation, 900.0)[24].tolist(), [[1.0, 0.0]])
                scenario["grid"]["cols"] = 3
                scenario["fire"].update(fuel_grid=[[102, 102, code]], burn_mask=[[True, False, False]])
                targets = ParametricActionMapper(100, (0, 1)).targets(first_observation(scenario))
                self.assertEqual(set(targets.values()), {(0, 1)})


class ParametricDirectAttackTests(unittest.TestCase):
    def scenario(self, **water):
        scenario = burning_corridor()
        scenario["grid"].update(rows=3, cols=4)
        scenario["fire"].update(fuel_grid=[[102] * 4] * 3,
                                burn_mask=[[False] * 4, [False, True, False, False], [False] * 4])
        scenario["water_model"].update(water)
        return scenario

    def test_an_isolated_ignition_is_a_target(self):
        observation = first_observation(self.scenario(candidates="burning_only"))
        details = ParametricActionMapper(100, (0, 1)).target_details(observation)
        self.assertEqual({(r, c, d) for r, c, _, _, d in details.values()}, {(1, 1, 0)})
        self.assertEqual(details[2][2:4], (0, 1))  # the head points downwind, to the cell it protects
        self.assertEqual(set(FrontierActionMapper(100).targets(observation).values()), {(1, 1)})

    def test_the_environment_accepts_the_drop(self):
        env = GeographicTrainingEnv(self.scenario(candidates="burning_only"), action_mode="parametric")
        observation = env.reset()
        order = env.action_mapper().to_order(2, observation)
        self.assertEqual(order, drop(100.0, 100.0))
        self.assertIn(order, env.action_mask)
        env.step(order)

    def test_mixed_targets_include_the_burning_cell_and_keep_the_fronts(self):
        observation = first_observation(self.scenario())
        details = ParametricActionMapper(100, (0, 1)).target_details(observation)
        self.assertIn((1, 1), {(r, c) for r, c, *_ in details.values()})
        self.assertTrue(all(tuple(cell) in {(1, 1), (0, 1), (1, 0), (1, 2), (2, 1)}
                            for *cell, _, _, d in details.values() if d == 0))


class ReferenceCurveTests(unittest.TestCase):
    def test_scenarios_that_share_a_label_do_not_share_a_curve(self):
        fast = burning_corridor()
        fast["scenario_id"] = "same-label"
        for stale in (None, "same-hash"):
            with self.subTest(scenario_hash=stale):
                if stale:
                    fast["scenario_hash"] = stale
                slow = deepcopy(fast)
                slow["fire"]["fuel_grid"][0][1] = 0
                self.assertEqual(reference_area_curve(fast, "no_intervention")(900), 2.0)
                self.assertEqual(reference_area_curve(slow, "no_intervention")(900), 1.0)


class EarlyStopTests(unittest.TestCase):
    def fleet(self):
        scenario = burning_corridor()
        scenario["aircraft"].update(fleet_size=2, initial_position_utm=[0.0, 0.0])
        return scenario

    def test_a_flight_in_progress_is_not_counted_as_done(self):
        prefix = run_geographic_integrated(self.fleet(), "no_intervention", _actions=[drop(100)], _stop_after_steps=1)
        self.assertEqual(prefix["pending_observation"]["time_s"], 0.0)
        self.assertEqual(prefix["drops"], [])
        metrics = prefix["aircraft_metrics"]
        self.assertEqual((metrics["drops_count"], metrics["total_water_dropped_l"],
                          metrics["total_flight_distance_km"]), (0, 0, 0.0))
        self.assertEqual({entry["time_s"] for entry in prefix["aircraft_track"]}, {0.0})

    def test_the_track_ends_at_the_position_flown(self):
        # Aircraft 1 holds for 60 s; aircraft 0 is then half-way through a longer flight.
        scenario = self.fleet()
        scenario["aircraft"]["cruise_speed_m_s"] = 1.0
        prefix = run_geographic_integrated(scenario, "no_intervention", _actions=[drop(100), HOLD], _stop_after_steps=2)
        self.assertEqual(prefix["pending_observation"]["time_s"], 60.0)
        self.assertEqual(prefix["aircraft_metrics"]["total_flight_distance_km"], 0.06)
        last = [entry for entry in prefix["aircraft_track"] if entry["aircraft_index"] == 0][-1]
        self.assertEqual((last["time_s"], last["position_m"]), (60.0, [60.0, 0.0]))

    def test_a_full_episode_counts_every_drop_and_flight(self):
        full = run_geographic_integrated(self.fleet(), "no_intervention", _actions=[drop(100), HOLD, REFILL])
        metrics = full["aircraft_metrics"]
        self.assertEqual(metrics["drops_count"], len(full["drops"]))
        self.assertEqual(metrics["total_water_dropped_l"], sum(d["water_l"] for d in full["drops"]))
        self.assertGreater(metrics["total_flight_distance_km"], 0.0)


class LearnedSpeedTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = str(Path(temporary.name) / "spread.npz")
        rng = np.random.default_rng(0)
        idx = np.zeros(300, dtype=int)
        width = 2 * 2 + 11 + len(MOISTURE_KEYS)
        np.savez(self.path, **{"0/idx": idx, "0/emb": rng.normal(size=(1, 2)),
                               "0/w0": rng.normal(size=(8, width)), "0/b0": np.zeros(8),
                               "0/w1": rng.normal(size=(8, 8)), "0/b1": np.zeros(8),
                               "0/w2": rng.normal(size=(1, 8)), "0/b2": np.zeros(1)})

    def observation(self, rows, cols, cell_size=100.0, fuel=102):
        return {"fuel_model": [[str(fuel)] * cols for _ in range(rows)],
                "elevation_m": [[20.0 * r + 30.0 * c for c in range(cols)] for r in range(rows)],
                "cell_size_m": cell_size, "midflame_wind_to_m_s": [2.0, 1.0],
                "fuel_moisture": {key: 0.1 for key in MOISTURE_KEYS}}

    def test_cache_distinguishes_cell_sizes(self):
        cached_head_speed(self.observation(5, 5), self.path)
        fine = self.observation(5, 5, 50.0)
        np.testing.assert_array_equal(cached_head_speed(fine, self.path),
                                      learned_head_speed(fine, self.path).astype(np.float32))

    def test_single_row_and_single_column_maps(self):
        for shape in ((1, 4), (4, 1)):
            with self.subTest(shape=shape):
                speed = learned_head_speed(self.observation(*shape), self.path)
                self.assertEqual(speed.shape, shape)
                self.assertTrue((speed > 0).all())

    def test_nonburnable_codes_have_no_speed(self):
        self.assertFalse(learned_head_speed(self.observation(3, 3, fuel=98), self.path).any())


class AllocationTests(unittest.TestCase):
    def test_leftover_places_go_to_the_largest_remainders(self):
        self.assertEqual(allocate_vine_states([10, 10, 10], [2, 3, 5], 2), [2, 2, 2])
        self.assertEqual(allocate_vine_states([10, 10, 10], [1, 1, 2], 2, floor=0), [2, 1, 3])

    def test_what_a_full_episode_cannot_take_is_shared_again(self):
        self.assertEqual(allocate_vine_states([2, 10, 10], [8, 1, 1], 4, floor=0), [2, 5, 5])


class EquallyBrightSourcesTests(unittest.TestCase):
    def observation(self, elevation, wind, burning):
        cells = [[{"fire_detected": (r, c) in burning, "fire_state": "burning" if (r, c) in burning else "unburned",
                   "visible_state": "burning" if (r, c) in burning else "unburned",
                   "thermal_byte": 120 if (r, c) in burning else None} for c in range(3)] for r in range(3)]
        return {"time_s": 0.0, "fire": {"cells": cells}, "fuel_model": [["102"] * 3 for _ in range(3)],
                "elevation_m": elevation, "cell_size_m": 100.0, "midflame_wind_to_m_s": wind,
                "aircraft": {"position_m": [100.0, 100.0], "water_l": 6137, "capacity_l": 6137, "phase": "idle"},
                "water_source_m": [100.0, 100.0], "known_treated_cells": [], "max_stacked_drops": 3}

    def centre(self, observation):
        mapper = FrontierActionMapper(100.0)
        index = next(i for i, cell in mapper.targets(observation).items() if cell == (1, 1))
        return target_feature_array(observation, mapper, fuel_family)[index - 2, 1:]

    def test_features_do_not_depend_on_the_orientation_of_the_map(self):
        heights = np.array([[0.0, 10.0, 40.0]] * 3)
        fire = np.zeros((3, 3), bool)
        fire[1, 0] = fire[1, 2] = True

        def features(rotations, mirrored):
            h, f, (east, north) = heights, fire, (5.0, 0.0)
            if mirrored:
                h, f, east = h[:, ::-1], f[:, ::-1], -east
            for _ in range(rotations):
                # Row 0 is south: rot90 with this sign turns east into north.
                h, f, (east, north) = np.rot90(h, -1), np.rot90(f, -1), (-north, east)
            return self.centre(self.observation(h.tolist(), [east, north], {tuple(x) for x in np.argwhere(f)}))

        reference = features(0, False)
        self.assertGreater(reference[10], 0.0)  # the source upwind of the target
        for rotations in range(4):
            for mirrored in (False, True):
                with self.subTest(rotations=rotations, mirrored=mirrored):
                    np.testing.assert_allclose(features(rotations, mirrored), reference, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
