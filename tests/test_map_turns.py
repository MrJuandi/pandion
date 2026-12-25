"""The stored samples turn the same way as the scenario and its recorded observations."""
from importlib.util import find_spec
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pandion.augmentation import NUM_TRANSFORMS, augment_scenario, transform_cell
from pandion.environment import MOISTURE_KEYS
from tests.test_generalisation import load

M = load("fit_maps")
SIZE = 5
TARGET = (2, 2)
SOURCES = ((1, 2), (2, 1))


def scenario():
    fuel = 101 + (np.arange(SIZE ** 2).reshape(SIZE, SIZE) % 4)
    north, east = np.indices((SIZE, SIZE))
    elevation = 6 * east ** 2 + 8 * north ** 2 + east * north      # the steepest source is not the downwind one
    burned = np.zeros_like(fuel, dtype=bool)
    burned[SOURCES[0]] = True
    return {"scenario_id": "map-turn-fixture", "grid": {"rows": SIZE, "cols": SIZE, "cell_size_m": 100},
            "fire": {"fuel_grid": fuel.tolist(), "elevation_m": elevation.tolist(), "burn_mask": burned.tolist(),
                     "wind_to_m_s": [3.0, -2.0], "horizon_s": 3600},
            "environment": {"forcing": [{"start_s": 0.0, "midflame_wind_to_m_s": [3.0, -2.0],
                                         "moisture": {key: (i + 1) / 100 for i, key in enumerate(MOISTURE_KEYS)}}]}}


def flight(s, t):
    def cell(pos):
        return transform_cell(*pos, t, SIZE, SIZE)

    time = [[None] * SIZE for _ in range(SIZE)]
    cells = [[{"fire_detected": False, "visible_state": "unburned", "arrival_time_s": None, "thermal_byte": None}
              for _ in range(SIZE)] for _ in range(SIZE)]
    for i, source in enumerate(SOURCES):
        r, c = cell(source)
        time[r][c] = i * 10.0
        cells[r][c] = {"fire_detected": True, "visible_state": "burning", "arrival_time_s": time[r][c], "thermal_byte": 111}
    r, c = cell(TARGET)
    time[r][c] = 550.0
    forcing = s["environment"]["forcing"][0]
    obs = {"fire": {"cells": cells}, "time_s": 240, "cell_size_m": 100,
           "elevation_m": s["fire"]["elevation_m"], "fuel_model": s["fire"]["fuel_grid"],
           "midflame_wind_to_m_s": forcing["midflame_wind_to_m_s"], "fuel_moisture": forcing["moisture"],
           "known_treated_cells": [list(cell(TARGET)), list(cell((2, 3)))]}
    return {"decisions": [{"observation": obs}], "arrival_time_s": time, "drops": []}


def speed_record(s, t):
    forcing = s["environment"]["forcing"]
    arrival = np.array([[math.inf if v is None else v for v in row] for row in flight(s, t)["arrival_time_s"]], np.float32)
    drops = [(50.0, *transform_cell(*TARGET, t, SIZE, SIZE)), (80.0, *transform_cell(2, 3, t, SIZE, SIZE))]
    return {"fuel": np.array(s["fire"]["fuel_grid"]), "elev": np.array(s["fire"]["elevation_m"]), "forcing": forcing,
            "init": np.array(s["fire"]["burn_mask"]), "changes": [], "runs": [{"arrival": arrival, "drops": drops}]}


@unittest.skipUnless(find_spec("torch") and find_spec("pyretechnics"), "requires torch and pyretechnics")
class MapTurnTests(unittest.TestCase):
    def test_arrival_channels_and_targets(self):
        s = scenario()
        with patch("pandion.geographic_integrated.run_geographic_integrated", return_value=flight(s, 0)):
            original = M._arrival_grids(s, "heuristic", 1)[0]
        for t in range(NUM_TRANSFORMS):
            with self.subTest(turn=t):
                turned = augment_scenario(s, t)
                with patch("pandion.geographic_integrated.run_geographic_integrated", return_value=flight(turned, t)):
                    expected = M._arrival_grids(turned, "heuristic", 1)[0]
                for i, (src, dst) in enumerate(zip(original, expected)):
                    np.testing.assert_array_equal(M._turn_arrival(src[None], t, channels=i == 0)[0], dst)

    def test_speed_inputs_include_turned_sources_and_flank_drops(self):
        import torch

        s = scenario()
        original = speed_record(s, 0)
        with patch.object(M, "N", SIZE):
            samples = M._speed_samples([original])
            self.assertTrue(samples["wet"].any())
            self.assertTrue((samples["wo"] > 0).any())
            for t in range(NUM_TRANSFORMS):
                with self.subTest(turn=t):
                    expected = speed_record(augment_scenario(s, t), t)
                    static = M._turn_speed_static(original, t)
                    for key in ("fuel", "elev"):
                        np.testing.assert_array_equal(static[key], expected[key])
                    self.assertEqual(list(static["forcing"][0]["midflame_wind_to_m_s"]), expected["forcing"][0]["midflame_wind_to_m_s"])
                    cells, before = (torch.from_numpy(a) for a in M._speed_turn_indices(t, SIZE))
                    actual = M._turn_speed_batch(samples, torch.arange(len(samples["s"])), cells, before, 0)
                    turned = M._speed_samples([expected])
                    for name in turned:
                        torch.testing.assert_close(actual[name][actual["j"].argsort()], turned[name][turned["j"].argsort()], rtol=0, atol=0)

    def test_water_row_with_flight_tie_break_is_invariant(self):
        s = scenario()
        legacy = set()
        for t in range(NUM_TRANSFORMS):
            turned = augment_scenario(s, t)
            oriented = []
            with self.subTest(turn=t), patch("pandion.geographic_integrated.run_geographic_integrated", return_value=flight(turned, t)), \
                    patch("pandion.policies.candidate_cells", return_value=[transform_cell(*TARGET, t, SIZE, SIZE)]):
                [(row, target)] = M._hold_rows(turned, "heuristic", oriented)
                legacy.add(tuple(row[3:5]))
                row[3:5] = oriented[0]
                if t == 0:
                    original = row
                    self.assertEqual(target, 1.0)
                    self.assertEqual(row[3:5], [0.20, 0.3])
                np.testing.assert_array_equal(row, original)
        self.assertGreater(len(legacy), 1)

    def test_new_water_projections_equal_the_row_read_in_flight(self):
        from pandion.action_features import target_feature_array
        from pandion.parametric_actions import FrontierActionMapper
        from pandion.policy_inputs import fuel_family

        s = scenario()
        for t in range(NUM_TRANSFORMS):
            turned, oriented = augment_scenario(s, t), []
            flown, target = flight(turned, t), transform_cell(*TARGET, t, SIZE, SIZE)
            with self.subTest(turn=t), patch("pandion.geographic_integrated.run_geographic_integrated", return_value=flown), \
                    patch("pandion.policies.candidate_cells", return_value=[target]):
                [(row, _)] = M._hold_rows(turned, "heuristic", oriented)
                row[3:5] = oriented[0]
                obs = {**flown["decisions"][0]["observation"], "water_source_m": [0.0, 0.0], "max_stacked_drops": 3,
                       "aircraft": {"position_m": [0.0, 0.0], "water_l": 1, "capacity_l": 1, "phase": "idle"}}
                with patch("pandion.action_features.risk_before_and_after", return_value=(np.zeros(1), np.zeros(1))) as predict:
                    target_feature_array(obs, FrontierActionMapper(100.0), fuel_family, "hold.npz", details={2: (*target, 0, 0, 0)})
                np.testing.assert_array_equal(np.array([row], np.float32), predict.call_args.args[0])

    def test_default_hold_fit_ignores_sidecar(self):
        import torch

        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            x = rng.normal(size=(100, 21)).astype(np.float32)
            np.savez(data / "hold.npz", X=x, y=(x[:, 3] > 0).astype(np.float32), fire=np.repeat([f"EMSR{i}" for i in range(10)], 10))
            expected, summary = M._fit_hold(data, ())
            turned_without_sidecar, _ = M._fit_hold(data, (), turns=True)
            np.save(data / "hold_oriented.npy", x[:, 3:5] + 1)
            actual, default_summary = M._fit_hold(data, ())
            turned, _ = M._fit_hold(data, (), turns=True)
        self.assertEqual(summary, default_summary)
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name])
            np.testing.assert_array_equal(turned_without_sidecar[name], expected[name])
        self.assertGreater(turned["mu"][3], expected["mu"][3])
