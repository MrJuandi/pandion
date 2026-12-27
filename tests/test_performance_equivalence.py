"""The shortcuts that make flights faster give the same bits as the plain computation (docs/TRAINING_PERFORMANCE.md)."""

from copy import deepcopy
import json
import os
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pandion import geographic_integrated, geographic_split
from pandion.action_features import target_feature_array
from pandion.augmentation import NUM_TRANSFORMS, augment_scenario
from pandion.fleet_variants import FLEET_VARIANTS, with_variant
from pandion.geographic_family import build_synthetic_cems_fixture, canonical_hash, generate_geographic_scenario
from pandion.geographic_split import load_geographic_split, with_fleet, with_water_model
from pandion.identity import scenario_entry
from pandion.stress_variants import with_stress
from pandion.geographic_training_env import GeographicTrainingEnv, _copy, valid_geographic_actions
from pandion.imagery_composite import _distance_to_nearest, state_masks
from pandion.model import HAS_TORCH
from pandion.parametric_actions import slot_masks
from pandion.policies import _DROP_FOOTPRINT, _candidate_cells, _is_burnable_fuel, claimed_cells, full_cells
from pandion.policy_inputs import GeographicInputTensorizer, fuel_family
from tests.shared_cases import unchanged_cases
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


def several_flights():
    """One and two aircraft, water on burning cells or only ahead of them, and a calm fire that water can put out."""
    calm = with_weather(growing_fire_scenario(), (0.08, 0.09, 0.10, 0.08, 0.6, 0.9), (0.7, 0.7))
    calm["water_model"] = {"burning_cells": True, "max_stacked_drops": None}
    for burning, fleet in ((True, 2), (False, 1), (True, 1)):
        yield flight_scenario(burning, fleet)
    for fleet in (1, 2):
        calm["aircraft"]["fleet_size"] = fleet
        yield deepcopy(calm)


def whole_flight(scenario):
    """Every observation of ``flight`` and the replay."""
    observations = []
    for env, observation in flight(scenario):
        observations.append(observation)
    return observations, env.replay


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

    def test_a_shared_observation_is_the_usual_one_and_its_candidates_are_worked_out_once(self):
        from pandion import policies
        for burning in (True, False):
            plain = GeographicTrainingEnv(flight_scenario(burning), action_mode="frontier")
            shared = GeographicTrainingEnv(flight_scenario(burning), action_mode="frontier", share_observations=True)
            expected, seen, done, step = plain.reset(), shared.reset(), False, 0
            while not done:
                self.assertEqual(seen, expected)
                before = deepcopy(seen)
                with patch.object(policies, "_candidate_cells", wraps=policies._candidate_cells) as compute:
                    mask = shared.action_mapper().compute_mask(seen)
                    self.assertEqual(mask, plain.action_mapper().compute_mask(before))
                    self.assertEqual(sum(call.args[0] is seen for call in compute.call_args_list), 0 if step else 1)
                action = [i for i, ok in enumerate(mask) if ok][-1 - step % sum(mask)]
                (expected, reward, done, _), (following, other, finished, _) = plain.step_discrete(action), shared.step_discrete(action)
                self.assertEqual((reward, done), (other, finished))
                self.assertEqual(seen, before)  # the simulator does not touch what it has delivered
                seen, step = following, step + 1
            self.assertEqual(shared.replay, plain.replay)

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


class ObservationShortcuts(unittest.TestCase):
    """Each shortcut against the plain computation, on the observations of several flights."""

    @classmethod
    def setUpClass(cls):
        cls.flights = [(scenario, whole_flight(scenario)) for scenario in several_flights()]
        cls.observations = [observation for _, (observations, _) in cls.flights for observation in observations]

    def test_the_flights_have_what_the_shortcuts_must_handle(self):
        found = set()
        for observation in self.observations:
            found.update((cell["fire_state"], cell["visible_state"]) for line in observation["fire"]["cells"] for cell in line)
            found.update(name for name in ("known_treated_cells", "known_burning_drops") if observation.get(name))
        # Put out by water, held by water with the front still alight, and both kinds of drop.
        self.assertLessEqual({("burning", "burned"), ("burned", "burning"), "known_treated_cells", "known_burning_drops"}, found)

    def test_fronts_no_longer_looked_at_give_the_same_flight(self):
        class Forgets(geographic_integrated.SpentFronts):
            def add(self, cell):
                pass

        for scenario, flown in self.flights:
            with patch.object(geographic_integrated, "SpentFronts", Forgets):
                plain = whole_flight(scenario)
            self.assertEqual(json.dumps(flown), json.dumps(plain))

    def test_masks_match_one_comparison_per_cell(self):
        for observation in self.observations:
            for key in ("fire_state", "visible_state"):
                masks = state_masks(observation, key)
                for name in ("burning", "burned"):
                    plain = np.array([[cell[key] == name for cell in line] for line in observation["fire"]["cells"]])
                    self.assertEqual((masks[name].dtype, masks[name].tobytes()), (plain.dtype, plain.tobytes()))

    def test_distances_to_the_fire_match_every_pair(self):
        rng = np.random.default_rng(0)
        masks = [state_masks(observation)["burning"] for observation in self.observations]
        masks += [rng.random(shape) < share for shape in ((1, 1), (7, 13), (40, 40)) for share in (0.02, 0.5, 1.0)]
        for mask in masks:
            burning = np.argwhere(mask)
            if not len(burning):
                continue
            grid = np.argwhere(np.ones(mask.shape, dtype=bool))
            plain = np.hypot(grid[:, None, 0] - burning[None, :, 0], grid[:, None, 1] - burning[None, :, 1]).min(axis=1)
            found = _distance_to_nearest(burning, *mask.shape)
            self.assertEqual((found.dtype, found.tobytes()), (plain.dtype, plain.tobytes()))

    def test_cells_to_wet_ahead_match_a_look_at_every_neighbour(self):
        compared = 0
        for observation in self.observations:
            observation = {**observation, "water_on_burning": False}
            cells, fuel = observation["fire"]["cells"], observation["fuel_model"]
            excluded = full_cells(observation) | claimed_cells(observation)
            plain = sorted({(r + dr, c + dc) for r, line in enumerate(cells) for c, cell in enumerate(line)
                            if cell["fire_detected"] for dr, dc in _DROP_FOOTPRINT[1:]
                            if 0 <= r + dr < len(cells) and 0 <= c + dc < len(line) and (r + dr, c + dc) not in excluded
                            and _is_burnable_fuel(fuel[r + dr][c + dc]) and cells[r + dr][c + dc]["fire_detected"] is False})
            self.assertEqual(_candidate_cells(observation), [list(cell) for cell in plain])
            compared += len(plain)
        self.assertGreater(compared, 0)

    def test_arrival_chances_match_the_curve_of_each_cell(self):
        from pandion.learned_burn import arrival_curves, reached_before
        rng = np.random.default_rng(0)
        probs = np.maximum.accumulate(rng.random((5, 6, 7)), axis=0).astype(np.float32)
        minutes = np.array([1, 3, 10, 30, 1e9], np.float32)
        curves = arrival_curves(probs, minutes)
        for r, c in np.ndindex(6, 7):
            for within in (0.0, 0.5, 1.0, 2.7, 10.0, 29.99, 1000.0, float(rng.random() * 40)):
                plain = float(np.interp(within, np.concatenate([[0.0], minutes[:-1]]), np.concatenate([[0.0], probs[:-1, r, c]])))
                self.assertEqual(reached_before(curves, r, c, within).hex(), plain.hex())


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
        from pandion.learned_burn import burn_channels, burn_outputs, load_net
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "arrival.npz")
            random_burn_net(path)
            net = load_net(path)[0]
            for _, observation in flight(flight_scenario()):
                x = burn_channels(observation, 3600.0)
                with torch.no_grad():
                    h = torch.nn.functional.silu(net.inp(torch.from_numpy(x)[None]))
                    for block in net.blocks:
                        h = torch.nn.functional.silu(h + block(h))
                    probs = 1.0 / (1.0 + np.exp(-np.clip(net.out(h)[0].numpy(), -30, 30)))
                expected = np.where(x[0] > 0, 1.0, np.where(x[24] > 0, probs, 0.0))
                expected = np.maximum.accumulate(expected, axis=0).astype(np.float32)
                np.testing.assert_array_equal(burn_outputs(observation, 3600.0, path)[0], expected)

    def test_the_speed_maps_worked_out_ahead_are_those_the_flight_asks_for(self):
        from pandion import learned_spread
        scenario, asked = flight_scenario(), {}
        with patch.object(learned_spread, "_SPEED_CACHE", {}) as cache, patch.object(
                learned_spread, "learned_head_speed", lambda seen, path: np.full((2, 2), seen["midflame_wind_to_m_s"][0])):
            for _, observation in flight(scenario):
                learned_spread.cached_head_speed(observation, "speed.npz")
            asked.update(cache)
            cache.clear()
            learned_spread.keep_scenario_speeds(scenario, "speed.npz")
            self.assertTrue(asked)
            self.assertLessEqual(set(asked), set(cache))
            for key, speeds in asked.items():
                np.testing.assert_array_equal(cache[key], speeds)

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


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class NetworkShortcuts(unittest.TestCase):
    def test_convolutions_by_strips_have_the_bits_of_torch(self):
        import torch
        from pandion.cpu_convolution import _by_strips, _exact_way, convolve
        for filters, image, stride, padding, dilation in (
                ((16, 4, 3, 3), (1, 4, 160, 160), 1, 1, 1), ((16, 16, 3, 3), (1, 16, 160, 160), 1, 1, 1),
                ((32, 16, 4, 4), (1, 16, 160, 160), 4, 0, 1), ((32, 32, 3, 3), (1, 32, 40, 40), 1, 8, 8),
                ((8, 3, 3, 3), (1, 3, 7, 5), 1, 1, 1)):
            for scale in (0.1, 30.0):
                x, w, b = torch.randn(image) * scale, torch.randn(filters), torch.randn(filters[0])
                expected = torch.nn.functional.conv2d(x, w, b, stride, padding, dilation)
                self.assertTrue(torch.equal(convolve(x, w, b, stride, padding, dilation), expected))
                turned = x.to(memory_format=torch.channels_last)  # the same image in another order in memory
                self.assertTrue(torch.equal(convolve(turned, w, b, stride, padding, dilation),
                                            torch.nn.functional.conv2d(turned, w, b, stride, padding, dilation)))
                # Right on every build, also where the bits differ and convolve leaves it to torch.
                strips = _by_strips(x, w, b, stride, padding, dilation, bool(_exact_way(filters, image, stride, padding, dilation)))
                torch.testing.assert_close(strips, expected, rtol=1e-4, atol=1e-3)

    def test_the_gradients_of_the_convolution_are_those_of_torch(self):
        import torch
        from pandion.image_model import _ConvWithFastBias
        x, w, b = (torch.randn(shape, dtype=torch.float64, requires_grad=True) for shape in ((3, 4, 12, 12), (5, 4, 4, 4), (5,)))
        for stride, padding in ((4, 0), (1, 1)):
            plain, fast = (f(x, w, b, (stride,) * 2, (padding,) * 2) for f in (torch.nn.functional.conv2d, _ConvWithFastBias.apply))
            self.assertTrue(torch.equal(plain, fast))
            seed = torch.randn_like(plain)
            for one, other in zip(torch.autograd.grad(plain, (x, w, b), seed), torch.autograd.grad(fast, (x, w, b), seed)):
                torch.testing.assert_close(one, other)

    def test_an_episode_on_an_apple_gpu_matches_the_cpu(self):
        import torch
        from pandion.image_model import ImageActorCritic
        if not torch.backends.mps.is_available():
            self.skipTest("needs an Apple GPU")
        torch.manual_seed(0)
        model = ImageActorCritic(cell_channels=6, vector_dim=5, px_per_cell=4, grid_rows=8, grid_cols=8)
        inputs = torch.rand(7, 3, 32, 32), torch.rand(7, 6, 8, 8), torch.rand(7, 5)
        found = []
        for device in ("cpu", "mps"):
            model.to(device).zero_grad()
            log_probs, entropy, values = model.evaluate_log_probs(*(t.to(device) for t in inputs),
                                                                  torch.ones(7, model.action_dim, dtype=torch.bool, device=device))
            (log_probs[:, 0].sum() + values.square().sum() + entropy.sum()).backward()
            found.append([log_probs.detach().cpu(), values.detach().cpu(), *[p.grad.cpu().clone() for p in model.parameters()]])
        for one, other in zip(*found):
            torch.testing.assert_close(one, other, rtol=1e-3, atol=1e-4)

    def test_records_and_kept_answers_survive_the_trip_between_processes(self):
        import torch
        from pandion.geographic_ppo import _pack_records, _pack_trail, _unpack_records, _unpack_trail
        records = [{"time_s": 60.0 * i, "inputs": (torch.randint(0, 256, (4, 8, 8), dtype=torch.uint8), torch.rand(3)),
                    "mask": torch.tensor([True, i > 0]), "action": torch.tensor(i), "return": torch.rand(()), "value": 0.1 * i}
                   for i in range(3)]
        trail = [(torch.rand(5), (torch.rand(1, 4), torch.rand(1, 4)), torch.rand(5)) for _ in range(3)]

        def same(one, other):
            if torch.is_tensor(one):
                self.assertEqual(one.dtype, other.dtype)
                self.assertTrue(torch.equal(one, other))
            elif isinstance(one, (list, tuple)):
                self.assertEqual(len(one), len(other))
                for pair in zip(one, other):
                    same(*pair)
            elif isinstance(one, dict):
                self.assertEqual(list(one), list(other))
                same(list(one.values()), list(other.values()))
            else:
                self.assertEqual(one, other)

        same(records, _unpack_records(pickle.loads(pickle.dumps(_pack_records(records)))))
        same(trail, _unpack_trail(pickle.loads(pickle.dumps(_pack_trail(trail)))))
        same([(row, None, probs) for row, _, probs in trail],
             _unpack_trail(_pack_trail([(row, None, probs) for row, _, probs in trail])))
        self.assertEqual((_unpack_records(_pack_records([])), _unpack_trail(_pack_trail([]))), ([], []))


class SharedCaseTests(unittest.TestCase):
    """Loaded cases hold the same objects for what they repeat, so nothing may change them in place."""

    WATER = {"burning_cells": True, "max_stacked_drops": None}

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "development").mkdir()
        manifest = {"source_kind": "synthetic_fixture", "scenarios": {"development": []}}
        for activation in ("EMSR578", "EMSR583"):
            fixture = build_synthetic_cems_fixture(activation, rows=25, cols=25)
            made = generate_geographic_scenario(fixture, index=0, split="development", window_rows=15,
                                                window_cols=15, horizon_s=2400.0)  # longer than the latest loss of an aircraft
            made["fire"]["elevation_m"] = [[float(activation[-3:]) + row + col for col in range(15)] for row in range(15)]
            for number in range(3):  # the same ground three times, as the cases of one area
                case = {**made, "scenario_id": f"{activation}-{number}", "seed": number}
                case.pop("scenario_hash")
                case["scenario_hash"] = canonical_hash(case)
                manifest["scenarios"]["development"].append({**scenario_entry(case), "hash": case["scenario_hash"]})
                (self.root / "development" / f"{activation}-{number}.json").write_text(json.dumps(case))
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        self.plain = [json.loads(path.read_text()) for path in sorted((self.root / "development").glob("*.json"))]
        self.loaded = load_geographic_split("development", self.root, synthetic=True)
        self.fleet = with_fleet(self.loaded, 2)
        self.flown = with_water_model(self.fleet, self.WATER)

    def assert_unchanged(self):
        for cases in (self.loaded, self.fleet, self.flown):
            for case in cases:
                self.assertEqual(canonical_hash({k: v for k, v in case.items() if k != "scenario_hash"}),
                                 case["scenario_hash"], case["scenario_id"])

    def test_cases_equal_full_copies_and_pickle_no_larger(self):
        def full_copy(case, part, values, record):
            copy = deepcopy(case)
            copy.setdefault(part, {}).update(deepcopy(values))
            copy.setdefault("provenance", {})[record[0]] = {**record[1], "original_scenario_hash": case["scenario_hash"]}
            copy.pop("scenario_hash")
            copy["scenario_hash"] = canonical_hash(copy)
            return copy

        fleet = [full_copy(case, "aircraft", {"fleet_size": 2}, ("fleet_override", {"fleet_size": 2}))
                 for case in self.plain]
        flown = [full_copy(case, "water_model", self.WATER, ("water_model_override", {"water_model": dict(self.WATER)}))
                 for case in fleet]
        for plain, shared in ((self.plain, self.loaded), (fleet, self.fleet), (flown, self.flown)):
            self.assertEqual([json.dumps(case) for case in shared], [json.dumps(case) for case in plain])
            for one, other in zip(shared, plain):
                # A read-only part pickles as a plain one with a few bytes more.
                self.assertLessEqual(len(pickle.dumps(one, 5)), len(pickle.dumps(other, 5)) + 100)

    def test_repeated_parts_are_one_object_only_between_cases(self):
        first, second, other = self.flown[0], self.flown[1], self.flown[3]
        for part, key in (("fire", "fuel_grid"), ("fire", "water_mask"), ("fire", "elevation_m")):
            self.assertIs(first[part][key], second[part][key])
        self.assertIs(first["observation_schedule"], second["observation_schedule"])
        self.assertIsNot(first["fire"]["elevation_m"], other["fire"]["elevation_m"])
        copy = deepcopy(first)  # what is changed in a copy reaches no other case
        copy["fire"]["water_mask"][0][0] = not copy["fire"]["water_mask"][0][0]
        copy["fire"]["burn_mask"][0][0] = not copy["fire"]["burn_mask"][0][0]
        self.assert_unchanged()

    def test_every_way_to_write_below_the_top_of_a_case_is_refused(self):
        writes = {
            list: (lambda v: v.__setitem__(0, 1), lambda v: v.__setitem__(slice(None), []), lambda v: v.__delitem__(0),
                   lambda v: v.__iadd__([1]), lambda v: v.__imul__(2), lambda v: v.append(1), lambda v: v.extend([1]),
                   lambda v: v.insert(0, 1), list.pop, lambda v: v.remove(v[0]), list.sort, list.reverse, list.clear),
            dict: (lambda v: v.__setitem__("x", 1), lambda v: v.__delitem__(next(iter(v))), lambda v: v.__ior__({}),
                   dict.clear, lambda v: v.pop("x", None), dict.popitem, lambda v: v.setdefault("x", 1),
                   lambda v: v.update(x=1)),
        }
        for cases in (self.loaded, self.fleet, self.flown):
            case = cases[0]
            for value in (case["fire"], case["fire"]["burn_mask"], case["fire"]["burn_mask"][0],
                          case["fire"]["elevation_m"][0], case["grid"], case["observation_schedule"]):
                kind = list if isinstance(value, list) else dict
                before = json.dumps(value)
                for write in writes[kind]:
                    name = next(name for name in ("pop", "popitem", "sort", "reverse", "clear", None)
                                if name is None or write is getattr(kind, name, None))
                    with self.subTest(kind=kind.__name__, write=name), self.assertRaises(TypeError):
                        getattr(value, name)() if name else write(value)
                self.assertEqual(json.dumps(value), before)
        with self.assertRaises(TypeError):
            self.loaded[0]["aircraft"]["tank_capacity_l"] = 0
        self.assert_unchanged()

    def test_read_only_parts_behave_as_lists_and_dicts_and_their_copies_are_plain(self):
        def kinds(value):
            yield type(value)
            for item in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
                yield from kinds(item)

        case, plain = self.loaded[0], self.plain[0]
        self.assertEqual(case, plain)
        self.assertEqual(canonical_hash(case), canonical_hash(plain))
        grid = case["fire"]["elevation_m"]
        self.assertIsInstance(grid, list)
        self.assertIsInstance(case["fire"], dict)
        self.assertEqual((np.asarray(grid).dtype, np.asarray(grid).tobytes()),
                         (np.asarray(plain["fire"]["elevation_m"]).dtype, np.asarray(plain["fire"]["elevation_m"]).tobytes()))
        for name, copy in (("deepcopy", deepcopy(case)), ("pickle", pickle.loads(pickle.dumps(case))),
                           ("case", {key: deepcopy(value) for key, value in case.items()})):
            with self.subTest(name):
                self.assertEqual(json.dumps(copy), json.dumps(plain))
                self.assertEqual(set(kinds(copy)) - {int, float, str, bool, type(None)}, {list, dict})
                copy["fire"]["elevation_m"][0][0] += 1.0
                copy["observation_schedule"].append(None)
        self.assertIs(type(grid[0].copy()), list)
        self.assertIs(type(case["fire"].copy()), dict)
        self.assert_unchanged()

    def test_the_guard_of_other_tests_sees_a_change_in_place(self):
        with self.assertRaisesRegex(AssertionError, "changed in place"), unchanged_cases(geographic_split):
            cases = geographic_split.load_geographic_split("development", self.root, synthetic=True)
            cases[0]["seed"] = -1  # the top level of a case takes writes; only the hash can tell

    def test_flights_and_copies_leave_every_case_as_it_was(self):
        for case in self.flown:
            for _ in flight(case):
                pass
            geographic_integrated.run_geographic_integrated(case, "heuristic")
            for transform in range(1, NUM_TRANSFORMS):
                augment_scenario(case, transform)
        for name in sorted(FLEET_VARIANTS):
            with_variant(self.flown, name)
        for name in ("drops_fail_10", "wind_x1.25", "dry_x0.5"):
            with_stress(self.flown, name)
        self.assert_unchanged()

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_a_training_step_leaves_every_case_as_it_was(self):
        import torch

        from pandion.geographic_ppo import train_geographic_ppo

        torch.manual_seed(0)
        train_geographic_ppo(self.flown, updates=2, episodes_per_update=3, augment=True, input_mode="cells",
                             action_mode="frontier", action_features=True, measured_intensity=True, vine_states=1, vine_actions=2,
                             reward_reference="heuristic")
        self.assert_unchanged()


if __name__ == "__main__":
    unittest.main()
