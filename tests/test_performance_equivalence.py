"""The shortcuts that make flights faster give the same bits as the plain computation (docs/TRAINING_PERFORMANCE.md)."""

from copy import deepcopy
import os
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pandion.action_features import target_feature_array
from pandion.geographic_training_env import GeographicTrainingEnv, _copy, valid_geographic_actions
from pandion.model import HAS_TORCH
from pandion.parametric_actions import slot_masks
from pandion.policy_inputs import GeographicInputTensorizer, fuel_family
from tests.test_geographic_integrated import growing_fire_scenario, with_weather

PX = 4


def flight_scenario(burning=True, fleet=2):
    scenario = with_weather(growing_fire_scenario(), (0.03, 0.04, 0.05, 0.03, 0.3, 0.6), (2.83, 2.83))
    scenario["aircraft"]["fleet_size"] = fleet
    scenario["water_model"] = {"burning_cells": burning, "max_stacked_drops": None}
    return scenario


def flight(scenario):
    """An environment flown to the end with a fixed pattern of actions; yields it at every decision."""
    env = GeographicTrainingEnv(scenario, action_mode="frontier", drop_bonus_per_cell=0.0)
    observation, done, step = env.reset(), False, 0
    while not done:
        yield env, observation
        valid = [i for i, ok in enumerate(env.action_mapper().compute_mask(observation)) if ok]
        observation, _, done, _ = env.step_discrete(valid[-1 - step % len(valid)])
        step += 1


def base_image(scenario):
    shape = (scenario["grid"]["rows"] * PX, scenario["grid"]["cols"] * PX, 3)
    return np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)


def random_burn_net(path):
    from pandion.learned_burn import NUM_CHANNELS
    rng = np.random.default_rng(1)
    names = {"inp.weight": (32, NUM_CHANNELS, 3, 3), "inp.bias": (32,), "out.weight": (5, 32, 1, 1), "out.bias": (5,)}
    for i in range(7):
        for j in (0, 2):
            names[f"blocks.{i}.{j}.weight"], names[f"blocks.{i}.{j}.bias"] = (32, 32, 3, 3), (32,)
    np.savez(path, mu=np.zeros(NUM_CHANNELS, np.float32), sd=np.ones(NUM_CHANNELS, np.float32),
             minutes=np.array([1, 3, 10, 30, 1e9], np.float32),
             **{"net/" + n: (rng.normal(size=shape) * 0.1).astype(np.float32) for n, shape in names.items()})


class EnvironmentShortcuts(unittest.TestCase):
    def test_valid_orders_are_computed_once_per_observation(self):
        env = GeographicTrainingEnv(flight_scenario(), action_mode="frontier")
        with patch.object(env, "_mask", wraps=env._mask) as compute:
            observation = env.reset()
            orders = env.action_mask
            self.assertEqual(env.action_mask, orders)
            drop = next(i for i, ok in enumerate(env.action_mapper().compute_mask(observation)) if i >= 2 and ok)
            _, _, done, info = env.step_discrete(drop)
            self.assertFalse(done)
            self.assertEqual(env.action_mask, info["action_mask"])
            self.assertEqual(compute.call_count, 2)
            self.assertIsNot(compute.call_args_list[0].args[0], compute.call_args_list[1].args[0])

    def test_the_observation_copy_is_equal_and_independent(self):
        for env, observation in flight(flight_scenario()):
            private = env._observation
            reference = pickle.loads(pickle.dumps(private))
            copied = _copy(private)
            self.assertEqual(copied, reference)
            self.assertEqual(list(copied), list(reference))
            copied["fire"]["cells"][0][0]["fire_state"] = copied["fuel_model"][0][0] = "tampered"
            copied["elevation_m"][0][0] = copied["aircraft"]["position_m"][0] = -1.0
            copied["known_treated_cells"].append([0, 0])
            copied["fleet"][0]["position_m"][0] = -1.0
            self.assertEqual(private, reference)
        self.assertIsNone(_copy(None))

    def test_orders_worked_out_once_match_the_mapper_and_the_current_observation(self):
        for burning in (True, False):
            drops = 0
            for env, observation in flight(flight_scenario(burning)):
                self.assertEqual(env.action_mask, valid_geographic_actions(observation))
                env.action_mask[0]["type"] = "tampered"
                self.assertEqual(env.action_mask, valid_geographic_actions(observation))
                mapper = env.action_mapper()
                orders = [mapper.to_order(i, observation=observation)
                          for i, ok in enumerate(mapper.compute_mask(observation)) if ok and i >= 2]
                taken = []
                env.step, step = lambda order: taken.append(order), env.step  # noqa: B023
                for j in range(len(orders)):
                    env.step_discrete(2 + j)
                env.step = step
                self.assertEqual(taken, orders)
                drops += len(orders)
            self.assertGreater(drops, 0)


class InputShortcuts(unittest.TestCase):
    def test_slot_and_target_inputs_match_the_separate_computations(self):
        scenario = flight_scenario()
        tensorizer = GeographicInputTensorizer(scenario, base_image(scenario), include_thermal=True, measured_intensity=True,
                                               focus_slots=True, action_features=True, frontier=True, fleet_features=True)
        for env, observation in flight(scenario):
            _, cells, _, actions = tensorizer.extract_arrays(observation)
            slots = np.asarray(slot_masks(observation), dtype=np.float32)
            np.testing.assert_array_equal(cells[-len(slots):], slots)
            np.testing.assert_array_equal(actions, target_feature_array(observation, env.action_mapper(), fuel_family))


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class LearnedMapShortcuts(unittest.TestCase):
    def test_the_burn_map_is_the_one_of_the_plain_network(self):
        import torch
        from pandion.learned_burn import _patch_product, _product_is_exact, burn_channels, burn_outputs, load_net
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "arrival.npz")
            random_burn_net(path)
            net = load_net(path)[0]
            for _, observation in flight(flight_scenario()):
                x = burn_channels(observation, 3600.0)
                with torch.no_grad():
                    h = torch.nn.functional.silu(net.inp(torch.from_numpy(x)[None]))
                    for block in net.blocks[1:-1]:
                        product, plain = _patch_product(block[0], h), block[0](h)
                        # Right on every build; the same bits wherever burn_outputs uses it.
                        torch.testing.assert_close(product, plain, rtol=1e-4, atol=1e-4)
                        self.assertTrue(torch.equal(product, plain) or not _product_is_exact(path, *x.shape[1:]))
                    for block in net.blocks:
                        h = torch.nn.functional.silu(h + block(h))
                    probs = 1.0 / (1.0 + np.exp(-np.clip(net.out(h)[0].numpy(), -30, 30)))
                expected = np.where(x[0] > 0, 1.0, np.where(x[24] > 0, probs, 0.0))
                expected = np.maximum.accumulate(expected, axis=0).astype(np.float32)
                np.testing.assert_array_equal(burn_outputs(observation, 3600.0, path)[0], expected)

    def test_the_fixed_burn_channels_follow_the_terrain_and_fuel(self):
        from pandion import learned_burn
        _, observation = next(flight(flight_scenario()))
        changed = deepcopy(observation)
        changed["fuel_model"][0][0], changed["elevation_m"][1][1] = "0", 900.0
        fresh = []
        for case in (observation, changed):
            learned_burn._STATIC[:] = [None, None]
            fresh.append(learned_burn.burn_channels(case, 3600.0))
        self.assertFalse(np.array_equal(*fresh))
        for case, expected in ((observation, fresh[0]), (changed, fresh[1]), (observation, fresh[0])):
            learned_burn.burn_channels(case, 3600.0)[:] = -1.0  # a caller cannot spoil the kept channels
            np.testing.assert_array_equal(learned_burn.burn_channels(case, 3600.0), expected)
        observation["fuel_model"][0][0], observation["elevation_m"][1][1] = "0", 900.0  # changed in place
        np.testing.assert_array_equal(learned_burn.burn_channels(observation, 3600.0), fresh[1])

    @unittest.skipUnless(hasattr(os, "fork"), "needs os.fork")
    def test_a_branch_hands_back_the_speed_maps_it_computed(self):
        from pandion import learned_spread
        from pandion.vine import _forked_return
        speeds = np.arange(6, dtype=np.float32).reshape(2, 3)

        def branch():
            learned_spread._SPEED_CACHE["test-key"] = speeds
            return 1.5

        self.addCleanup(learned_spread._SPEED_CACHE.pop, "test-key", None)
        self.assertEqual(_forked_return(branch), 1.5)
        np.testing.assert_array_equal(learned_spread._SPEED_CACHE["test-key"], speeds)


if __name__ == "__main__":
    unittest.main()
