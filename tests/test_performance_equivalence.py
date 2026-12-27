"""The shortcuts that make flights faster give the same bits as the plain computation (docs/TRAINING_PERFORMANCE.md)."""

from copy import copy, deepcopy
import json
import os
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pandion import geographic_integrated, policies
from pandion.action_features import target_feature_array
from pandion.geographic_integrated import run_geographic_integrated
from pandion.geographic_training_env import GeographicTrainingEnv, _copy, valid_geographic_actions
from pandion.imagery_composite import _distance_to_nearest, state_masks
from pandion.model import HAS_TORCH
from pandion.parametric_actions import slot_masks
from pandion.policies import _DROP_FOOTPRINT, _candidate_cells, _is_burnable_fuel, claimed_cells, full_cells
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


def hard_flights():
    """Delayed observations, drops that fail and an aircraft that is lost, each with its observation mode."""
    for name, mode in (("plain", "realtime"), ("delayed", "scheduled"), ("failures", "realtime"), ("lost", "realtime")):
        scenario = flight_scenario()
        if name == "delayed":
            scenario["observation_schedule"] = [{"observed_at_s": t, "available_at_s": t + 600} for t in (0, 900, 1800)]
        if name == "failures":
            scenario["water_model"]["drop_failure"] = {"rate": 0.5, "seed": 1}
        if name == "lost":
            scenario["aircraft"]["fleet_available_until_s"] = [None, 600]
        yield name, scenario, mode


def without_observations(replay):
    for decision in replay["decisions"]:
        decision.pop("observation", None)
    return json.dumps(replay)


class ReachedCells(unittest.TestCase):
    """Candidates from the reached cells a view carries, against a search of the whole grid."""

    def test_the_cells_a_view_carries_are_the_ones_it_shows_as_reached(self):
        for name, scenario, mode in hard_flights():
            if mode != "realtime":
                continue  # delayed views are built from reports and carry nothing
            with self.subTest(name):
                env = GeographicTrainingEnv(scenario, action_mode="frontier", share_observations=True)
                seen, done, step = env.reset(), False, 0
                while not done:
                    cells = seen["fire"]["cells"]
                    self.assertEqual(cells.reached, {(r, c) for r, line in enumerate(cells)
                                                     for c, record in enumerate(line) if record["fire_detected"]})
                    self.assertEqual(policies._candidate_cells(seen, cells.reached), policies._candidate_cells(seen))
                    valid = [i for i, ok in enumerate(env.action_mapper().compute_mask(seen)) if ok]
                    seen, _, done, _ = env.step_discrete(valid[-1 - step % len(valid)])
                    step += 1
                self.assertGreater(step, 5)

    def test_copies_recorded_observations_and_pickles_are_plain_grids(self):
        observation, _, _ = next(geographic_integrated.geographic_episode(flight_scenario(), "heuristic"))
        replay = run_geographic_integrated(flight_scenario(), "heuristic")
        for cells in (deepcopy(observation)["fire"]["cells"], pickle.loads(pickle.dumps(observation))["fire"]["cells"],
                      replay["decisions"][-1]["observation"]["fire"]["cells"]):
            self.assertIs(type(cells), list)

    def test_the_record_shared_by_unreached_cells_cannot_be_written(self):
        observation, _, _ = next(geographic_integrated.geographic_episode(flight_scenario(), "heuristic"))
        record = observation["fire"]["cells"][0][0]
        self.assertFalse(record["fire_detected"])
        self.assertIs(record, observation["fire"]["cells"][0][1])
        before = dict(record)
        writes = (lambda: record.__setitem__("fire_state", "burned"), lambda: record.__delitem__("fire_state"),
                  lambda: record.update(fire_state="burned"), lambda: record.pop("fire_state"), record.popitem,
                  record.clear, lambda: record.setdefault("other", 1), lambda: record.__ior__({"age_s": 1.0}))
        for write in writes:
            with self.assertRaises(TypeError):
                write()
        self.assertEqual(record, before)

    def test_every_kind_of_copy_gives_records_that_can_be_written(self):
        env = GeographicTrainingEnv(flight_scenario())
        observation, _, _ = next(geographic_integrated.geographic_episode(flight_scenario(), "heuristic"))
        stopped = run_geographic_integrated(flight_scenario(), "heuristic", _stop_after_steps=1)
        replay = run_geographic_integrated(flight_scenario(), "heuristic")
        cells = observation["fire"]["cells"]
        copies = {"environment": env.reset()["fire"]["cells"],
                  "deep": deepcopy(observation)["fire"]["cells"],
                  "pickle": pickle.loads(pickle.dumps(observation))["fire"]["cells"],
                  "recorded": replay["decisions"][0]["observation"]["fire"]["cells"],
                  "stopped, deep": deepcopy(stopped["pending_observation"])["fire"]["cells"],
                  "record": copy(cells[0][0]), "own": cells[0][0].copy()}
        for name, value in copies.items():
            with self.subTest(name):
                record = value if name in ("record", "own") else value[0][0]
                self.assertIs(type(record), dict)
                record["fire_state"] = "tampered"
                if name not in ("record", "own"):
                    self.assertEqual(value[0][1]["fire_state"], "unburned")
        self.assertEqual(cells[0][0]["fire_state"], "unburned")
        # A row or a record copied on its own is still the shared one, or a copy that refuses too.
        for record in (deepcopy(cells[0])[0], deepcopy(cells[0][0]), pickle.loads(pickle.dumps(cells[0]))[0]):
            with self.assertRaises(TypeError):
                record["fire_state"] = "tampered"


class UnreadFlights(unittest.TestCase):
    """A flight whose observations nobody reads gives the replay of one that builds them."""

    def test_no_intervention_without_recording_builds_no_observation_and_flies_the_same(self):
        for name, scenario, mode in hard_flights():
            with self.subTest(name):
                # Orders of a rule, so that water is dropped whatever the policy of the replay.
                orders = [d["order"] for d in run_geographic_integrated(scenario, "heuristic", observation_mode=mode)["decisions"]]
                self.assertIn("DROP", {order["type"] for order in orders})
                for actions in (None, orders):
                    options = {"observation_mode": mode, "_actions": actions}
                    recorded = run_geographic_integrated(scenario, "no_intervention", **options)
                    with patch.object(geographic_integrated, "without_end", side_effect=AssertionError("observation built")):
                        unread = run_geographic_integrated(scenario, "no_intervention", _record_observations=False, **options)
                    self.assertEqual(json.dumps(unread), without_observations(recorded))

    def test_a_stopped_flight_keeps_its_pending_observation(self):
        options = {"policy": "no_intervention", "_stop_after_steps": 3}
        unrecorded = run_geographic_integrated(flight_scenario(), _record_observations=False, **options)
        self.assertEqual(unrecorded["pending_observation"],
                         run_geographic_integrated(flight_scenario(), **options)["pending_observation"])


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


if __name__ == "__main__":
    unittest.main()
