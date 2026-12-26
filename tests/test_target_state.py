"""The optional columns about the cell that gets the water (``--target-state``)."""
import random
import unittest

import numpy as np

from pandion.action_features import TARGET_STATE_NAMES, target_state_array
from pandion.augmentation import NUM_TRANSFORMS, transform_cell, turn_observation
from pandion.environment import MOISTURE_KEYS
from pandion.geographic_integrated import thermal_byte
from pandion.model import HAS_TORCH
from pandion.parametric_actions import FrontierActionMapper, ParametricActionMapper
from pandion.policies import candidate_cells, choose_order
from pandion.policy_artifact import inference_config
from pandion.policy_inputs import GeographicInputTensorizer

SIZE, ROWS, COLS = 100.0, 8, 8
SCENARIO = {"grid": {"rows": ROWS, "cols": COLS, "cell_size_m": SIZE}, "water_model": {"burning_cells": True}}


def synthetic_observation(seed: int) -> dict:
    """Burning cells with many equal brightnesses, ages and distances, and 0 to 5 drops on each."""
    rng = random.Random(seed)
    cells = [[{"fire_detected": False, "fire_state": "unburned", "visible_state": "unburned", "thermal_byte": None,
               "arrival_time_s": None} for _ in range(COLS)] for _ in range(ROWS)]
    # Some states have only spent cells, so that the rule also picks among 3, 4 and 5 drops.
    levels = rng.choice(((0,), (0, 1), (0, 1, 2), (0, 1, 2, 3, 4, 5), (3,), (3, 4), (3, 4, 5)))
    drops = []
    for r, c in rng.sample([(r, c) for r in range(ROWS) for c in range(COLS)], rng.randint(6, 20)):
        state = "burning" if rng.random() < 0.85 else "burned"
        cells[r][c] = {"fire_detected": True, "fire_state": state, "visible_state": state,
                       "thermal_byte": rng.choice((90, 91, 92, 180)) if state == "burning" else None,
                       "arrival_time_s": rng.choice((0.0, 60.0, 120.0, 600.0, 1500.0, 1501.0))}
        drops += [[r, c]] * rng.choice(levels)
    return {
        "time_s": 1800.0, "cell_size_m": SIZE, "fire": {"cells": cells},
        "fuel_model": [[102] * COLS for _ in range(ROWS)],
        "elevation_m": [[float(r + c) for c in range(COLS)] for r in range(ROWS)],
        "midflame_wind_to_m_s": list(rng.choice(((0.0, 0.0), (2.0, 2.0), (3.0, 0.0), (-1.3, 2.7)))),
        # On a cell, between cells and far away, as at a water source.
        "aircraft": {"position_m": list(rng.choice(((300.0, 300.0), (350.0, 350.0), (-15000.0, 9000.0)))),
                     "water_l": 6000, "capacity_l": 6000, "phase": "idle"},
        "max_stacked_drops": None, "water_on_burning": True, "known_treated_cells": [], "known_burning_drops": drops,
        "observation_mode": "realtime",
    }


def choice_from_columns(features: np.ndarray, names: list[str], cols: int) -> tuple[int, int]:
    """``finish_limited_heuristic`` recomputed from the columns of an action array, column 0 aside."""
    column = {name: features[:, 1 + i] for i, name in enumerate(names)}

    def key(row: int) -> tuple:
        share = float(column["own_burning_drops"][row])
        drops = round(3 * share / (1 - share))
        urgency = 255 * float(column["own_brightness"][row]) - 60 * float(column["own_burning_time"][row])
        # The last tie break of the rule, row then column, is the flat cell index of column 0.
        return (drops >= 3, -drops, round(urgency, 3), -float(column["downwind"][row]),
                float(column["own_distance"][row]), int(features[row, 0]))

    burning = [row for row in range(len(features)) if column["valid"][row] and column["target_burning"][row]]
    return divmod(int(features[min(burning, key=key), 0]), cols)


def column_names(measured: bool) -> list[str]:
    from pandion.action_features import ACTION_FEATURE_NAMES, BURNING_FEATURE_NAMES, TARGET_FEATURE_NAMES
    return list((TARGET_FEATURE_NAMES if measured else ACTION_FEATURE_NAMES) + BURNING_FEATURE_NAMES + TARGET_STATE_NAMES)


def tensorizer(**options) -> GeographicInputTensorizer:
    return GeographicInputTensorizer(SCENARIO, None, explicit_fire=True, focus_slots=True, action_features=True, **options)


class TargetStateTests(unittest.TestCase):
    def test_the_rule_can_be_recomputed_from_the_columns(self):
        inputs = tensorizer(frontier=True, measured_intensity=True, target_state=True)
        names, seen = column_names(measured=True), set()
        for seed in range(400):
            observation = synthetic_observation(seed)
            order = choose_order("finish_limited_heuristic", observation)
            if order["type"] != "DROP":
                continue
            features = inputs.extract_arrays(observation)[-1]
            self.assertEqual(features.shape[1], 1 + len(names))
            r, c = choice_from_columns(features, names, COLS)
            self.assertEqual([c * SIZE, r * SIZE], order["target_m"], seed)
            seen.add(sum(cell == [r, c] for cell in observation["known_burning_drops"]))
        self.assertEqual(seen, {0, 1, 2, 3, 4, 5})

    def test_columns_describe_the_water_cell_and_are_bounded(self):
        observation = synthetic_observation(3)
        mapper = FrontierActionMapper(SIZE, ceiling=320)
        details = mapper.target_details(observation)
        columns = target_state_array(observation, mapper, details)
        drops = observation["known_burning_drops"]
        ax, ay = observation["aircraft"]["position_m"]
        burning = 0
        for index, (r, c, *_) in details.items():
            row, cell = columns[index - 2], observation["fire"]["cells"][r][c]
            self.assertAlmostEqual(row[2], min(np.hypot(c * SIZE - ax, r * SIZE - ay) / 10000, 5), places=6)
            if cell["visible_state"] == "burning":
                burning += 1
                n = drops.count([r, c])
                np.testing.assert_allclose(row[[0, 1, 3]], (cell["thermal_byte"] / 255,
                                                            (1800 - cell["arrival_time_s"]) / 3600, n / (n + 3)), rtol=1e-6)
            else:
                np.testing.assert_array_equal(row[[0, 1, 3]], 0)
        self.assertGreater(burning, 0)
        self.assertTrue(((columns >= 0) & (columns <= 5)).all())
        invalid = [i for i in range(mapper.num_actions - 2) if i + 2 not in details]
        np.testing.assert_array_equal(columns[invalid], 0)
        for unable in ({"phase": "transit_to_drop"}, {"water_l": 0}):
            gone = {**observation, "aircraft": {**observation["aircraft"], **unable}}
            np.testing.assert_array_equal(target_state_array(gone, mapper, details), 0)

    def test_turned_cases_give_the_turned_values(self):
        observation = synthetic_observation(11)
        for mapper in (FrontierActionMapper(SIZE, ceiling=320), ParametricActionMapper(SIZE)):
            def by_cell(view):
                details = mapper.target_details(view)
                columns = target_state_array(view, mapper, details)
                return {(r, c): columns[i - 2] for i, (r, c, *_) in details.items()}

            plain = by_cell(observation)
            for t in range(1, NUM_TRANSFORMS):
                turned = by_cell(turn_observation(observation, t))
                if mapper.action_mode == "frontier":  # the four aspects may pick other cells once turned
                    self.assertEqual(len(turned), len(plain))
                shared = 0
                for cell, values in plain.items():
                    there = transform_cell(*cell, t, ROWS, COLS)
                    if there in turned:
                        shared += 1
                        np.testing.assert_allclose(turned[there], values, rtol=1e-6)
                self.assertGreater(shared, 0)

    def test_the_present_downwind_column_already_orders_as_the_rule(self):
        mapper = FrontierActionMapper(SIZE, ceiling=320)
        from pandion.action_features import ACTION_FEATURE_NAMES, action_feature_array
        from pandion.policies import _downwind_rank
        for seed in range(40):
            observation = synthetic_observation(seed)
            details = mapper.target_details(observation)
            column = action_feature_array(observation, mapper, None, details)[:, 1 + ACTION_FEATURE_NAMES.index("downwind")]
            speed = np.hypot(*observation["midflame_wind_to_m_s"])
            for index, (r, c, *_) in details.items():
                if observation["fire"]["cells"][r][c]["visible_state"] == "burning":
                    downwind = -_downwind_rank(observation, [r, c])[0]
                    self.assertAlmostEqual(float(column[index - 2]) * speed, downwind, places=5)

    def test_without_the_option_the_inputs_are_the_same_columns(self):
        observation = synthetic_observation(5)
        observation["fuel_moisture"] = dict(zip(MOISTURE_KEYS, (0.04, 0.05, 0.07, 0.04, 0.30, 0.60)))
        for measured in (False, True):
            options = {"frontier": True, "measured_intensity": measured}
            old = tensorizer(**options).extract_arrays(observation)
            new = tensorizer(**options, target_state=True).extract_arrays(observation)
            for a, b in zip(old[:-1], new[:-1], strict=True):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(new[-1][:, :old[-1].shape[1]], old[-1])
            self.assertEqual(new[-1].shape[1], old[-1].shape[1] + len(TARGET_STATE_NAMES))

    def test_the_report_records_it_only_when_on(self):
        report = {"recurrent": True, "input_mode": "cells", "action_mode": "frontier", "action_features": True}
        self.assertNotIn("target_state", inference_config(report))
        self.assertNotIn("target_state", inference_config({**report, "target_state": False}))
        self.assertIs(inference_config({**report, "target_state": True})["target_state"], True)
        with self.assertRaisesRegex(ValueError, "target_state"):
            inference_config({**report, "target_state": "yes"})


@unittest.skipUnless(HAS_TORCH, "requires PyTorch")
class TargetStateModelTests(unittest.TestCase):
    def test_weights_and_model_must_agree(self):
        from pandion.geographic_ppo import build_policy_model
        options = {"input_mode": "cells", "action_mode": "frontier", "action_features": True, "action_skip": True}
        plain = build_policy_model(SCENARIO, **options)
        wider = build_policy_model(SCENARIO, **options, target_state=True)
        self.assertNotIn("target_state", plain.state_dict())
        self.assertEqual(plain.team_inputs, {})
        self.assertEqual(wider.team_inputs, {"target_state": True})
        self.assertEqual(wider.action_feature_dim, plain.action_feature_dim + len(TARGET_STATE_NAMES))
        plain.load_state_dict(plain.state_dict())
        wider.load_state_dict(wider.state_dict())
        with self.assertRaisesRegex(RuntimeError, "trained with --target-state and the model was built without"):
            plain.load_state_dict(wider.state_dict())
        with self.assertRaisesRegex(RuntimeError, "trained without --target-state and the model was built with"):
            wider.load_state_dict(plain.state_dict(), strict=False)

    def test_it_needs_action_features(self):
        from pandion.geographic_ppo import build_policy_model
        for options in ({}, {"input_mode": "cells", "action_mode": "parametric"},
                        {"input_mode": "cells", "action_mode": "spatial", "action_features": True}):
            with self.assertRaisesRegex(ValueError, "--target-state"):
                build_policy_model(SCENARIO, **options, target_state=True)


if __name__ == "__main__":
    unittest.main()
