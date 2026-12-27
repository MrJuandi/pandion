"""One network per aircraft and controllers that do not see the other aircraft."""
from contextlib import redirect_stderr
from importlib.util import find_spec
import io
import json
import os
import random
import unittest
from unittest.mock import patch

from pandion import geographic_ppo as ppo
from pandion.fold_report import check_comparable
from pandion.parametric_actions import ParametricActionMapper
from pandion.policies import claimed_cells
from pandion.policy_artifact import inference_config, load_policy_artifact

if not (ppo.HAS_TORCH and find_spec("pyretechnics")):
    raise unittest.SkipTest("requires torch and pyretechnics")

import numpy as np
import torch

from pandion.fleet_metrics import _evaluate_row as fleet_row
from pandion.geographic_family import build_synthetic_cems_fixture, generate_geographic_scenario
from pandion.geographic_rollouts import rollout_geographic_batch
from pandion.geographic_training_env import GeographicTrainingEnv
from pandion.headline_eval import _evaluate_row as headline_row
from pandion.image_model import ImageActorCritic
from pandion.team_model import BlindTeamEnv, TeamActorCritic, alone
from pandion.vine import vine_episode
from tests import test_training_state

INPUTS = {"input_mode": "cells", "measured_intensity": True}
MODEL = {**INPUTS, "action_mode": "frontier", "action_features": True, "action_skip": True}
FLIGHT = {**INPUTS, "skip_forced": True, "drop_bonus_per_cell": 0.0}
# Of the model and the inputs built in test_defaults_are_those_of_before, recorded with commit 4f05c50.
BEFORE = {"tensors": 40, "parameters": 240377, "weights": 9284.828, "shapes": [[22, 15, 15], [18], [320, 21]], "inputs": [504.8706, 7.51, 2782.7488]}


def scenarios(count=1, fleet_size=2, horizon_s=1500.0):
    fixture = build_synthetic_cems_fixture("EMSR578", utm_zone=31, rows=25, cols=25)
    made = [generate_geographic_scenario(fixture, index=i, split="development", window_rows=15, window_cols=15, horizon_s=horizon_s)
            for i in range(count)]
    return ppo.with_water_model(ppo.with_fleet(made, fleet_size), {"burning_cells": True, "max_stacked_drops": None})


def build(scenario, seed=0, sharp=1.0, **options):
    """A model with random heads (they start at zero); ``sharp`` makes it nearly deterministic."""
    torch.manual_seed(seed)
    model = ppo.build_policy_model(scenario, **{**MODEL, **options})
    with torch.no_grad():
        for name, value in model.named_parameters():
            if "actor_head" in name or "target_skip" in name or "film" in name:
                value.add_(0.3 * torch.randn_like(value))
            if sharp != 1.0 and (name.endswith(("global_actor_head.weight", "global_actor_head.bias")) or "actor_head.2" in name
                                 or "target_skip" in name):
                value.mul_(sharp)
    return model.eval()


def opinionated(scenario, **options):
    """Aircraft 0 always waits and aircraft 1 never does if it can do something else."""
    model = build(scenario, team="separate", **options)
    with torch.no_grad():
        for network, bias in zip(model.networks, (1e3, -1e3)):
            network.global_actor_head.bias[0] = bias
    return model


def number_of(record):
    return int(record["inputs"][1][-1])  # cells, vector, actions


def stacked(records):
    return tuple(torch.stack(part) for part in zip(*(r["inputs"] for r in records))), torch.stack([r["mask"] for r in records])


def bits(module):
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


def changed(before, module):
    return [name for name, value in module.state_dict().items() if not torch.equal(value, before[name])]


class TestDecisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenarios = scenarios(2)
        cls.scenario = cls.scenarios[0]

    def fly(self, model, seed=0, deterministic=False, scenario=None):
        torch.manual_seed(seed)
        replays = []
        with torch.no_grad():
            records, metrics = ppo.rollout_geographic(model, scenario or self.scenario, deterministic=deterministic, replay_out=replays, **FLIGHT)
        return records, metrics, replays[0]

    def assert_same_records(self, first, second, exact=False):
        self.assertEqual([int(r["action"]) for r in first], [int(r["action"]) for r in second])
        for a, b in zip(first, second):
            self.assertEqual(a["reward"], b["reward"])
            for x, y in zip(a["inputs"], b["inputs"], strict=True):
                self.assertTrue(torch.equal(x, y))
            for key in ("log_prob", "return", "advantage"):
                torch.testing.assert_close(a[key], b[key], **({"rtol": 0, "atol": 0} if exact else {"rtol": 1e-4, "atol": 1e-4}))

    def test_each_decision_goes_to_the_network_of_its_aircraft(self):
        for recurrent in (True, False):
            with self.subTest(recurrent=recurrent):
                model = opinionated(self.scenario, recurrent=recurrent)
                records, _, replay = self.fly(model)
                orders = {k: [d["order"]["type"] for d in replay["decisions"] if d["aircraft_index"] == k] for k in (0, 1)}
                self.assertEqual(set(orders[0]), {"HOLD"})
                self.assertIn("DROP", orders[1])
                numbers = [number_of(r) for r in records]
                self.assertEqual(set(numbers), {0, 1})
                self.assertTrue(all((int(r["action"]) == 0) == (number_of(r) == 0) for r in records))

                chosen = [numbers.index(0), numbers.index(1), len(records) - 1]
                actions = [int(r["action"]) for r in records]
                options = {"branch_actions": 3, "seed": 1, **FLIGHT}
                branches = vine_episode(model, self.scenario, actions, chosen, **options)
                for branch in branches:
                    self.assertEqual({a == 0 for a in branch["actions"]}, {numbers[branch["decision"]] == 0})
                if hasattr(os, "fork"):
                    self.assertEqual(vine_episode(model, self.scenario, actions, chosen, snapshot=True, **options), branches)
                    trail = []
                    torch.manual_seed(0)
                    with torch.no_grad():
                        again, _ = ppo.rollout_geographic(model, self.scenario, trail=trail, **FLIGHT)
                    actions = [int(r["action"]) for r in again]
                    chosen = [0, len(again) - 1]
                    self.assertEqual(vine_episode(model, self.scenario, actions, chosen, snapshot=True, trail=trail, **options),
                                     vine_episode(model, self.scenario, actions, chosen, **options))

    def test_batched_and_worker_collection_give_the_serial_records(self):
        for options in ({"team": "separate"}, {"team": "separate", "blind_team": True}, {"team": "separate", "recurrent": False},
                        {"blind_team": True, "recurrent": False}):
            with self.subTest(options):
                model = build(self.scenario, **options)
                serial = [self.fly(model, deterministic=True, scenario=s)[:2] for s in self.scenarios]
                for workers in (0, 2) if options.get("blind_team") and "team" in options else (0,):
                    records, metrics = rollout_geographic_batch(model, self.scenarios, deterministic=True, rollout_envs=2,
                                                                rollout_workers=workers, **FLIGHT)
                    for (mine, my_metrics), theirs, their_metrics in zip(serial, records, metrics):
                        self.assert_same_records(mine, theirs)
                        self.assertEqual(my_metrics, their_metrics)

    def test_branches_continue_the_flight_with_the_memory_of_both(self):
        # With a policy that is sure of itself the branch of the order given is the flight itself.
        model = build(self.scenario, team="separate", sharp=1e4)
        records, _, _ = self.fly(model, deterministic=True)
        actions = [int(r["action"]) for r in records]
        branches = vine_episode(model, self.scenario, actions, list(range(len(actions))), branch_actions=2, seed=3, **FLIGHT)
        for branch in branches:
            t = branch["decision"]
            self.assertEqual(branch["actions"], [actions[t]] * 2)
            self.assertAlmostEqual(branch["returns"][0], sum(r["reward"] for r in records[t:]), places=6)
            self.assertAlmostEqual(branch["log_probs"][0], float(records[t]["log_prob"]), places=3)

        outputs, forward = [], model.forward

        def spy(*inputs, state=None):
            result = forward(*inputs, state=state)
            outputs.append(result[0])
            return result

        model.forward = spy
        self.fly(model, deterministic=True)
        flight, outputs = outputs, []
        vine_episode(model, self.scenario, actions, [1], branch_actions=2, seed=3, **FLIGHT)
        self.assertEqual(len(outputs), len(flight))
        for mine, reference in zip(outputs, flight):  # equal only if the branch goes on with the memory of the flight
            self.assertTrue(torch.equal(mine, reference))

    def test_the_update_sees_the_memory_of_the_flight_and_only_its_own_turns(self):
        model = build(self.scenario, team="separate")
        records, _, _ = self.fly(model)
        inputs, masks = stacked(records)
        actions = torch.stack([r["action"] for r in records])
        with torch.no_grad():
            log_probs, _, values = model.evaluate_actions(*inputs, masks, actions)
            torch.testing.assert_close(log_probs, torch.stack([r["log_prob"] for r in records]), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(values, torch.tensor([r["value"] for r in records]), rtol=1e-4, atol=1e-4)
            for own in (0, 1):
                rows = inputs[1][:, -1] == own
                self.assertGreater(int(rows.sum()), 1)
                disturbed = [t.clone() for t in inputs]
                disturbed[0][~rows] += 1.0
                after, _, after_values = model.evaluate_actions(*disturbed, masks, actions)
                self.assertTrue(torch.equal(after[rows], log_probs[rows]))
                self.assertTrue(torch.equal(after_values[rows], values[rows]))
                self.assertFalse(torch.equal(after_values[~rows], values[~rows]))
                alone_in_order = model.networks[own].evaluate_actions(inputs[0][rows], inputs[1][rows][:, :-1], inputs[2][rows],
                                                                      masks[rows], actions[rows])[0]
                torch.testing.assert_close(alone_in_order, log_probs[rows])

    def test_two_copies_fly_like_the_single_network(self):
        one = build(self.scenario, recurrent=False)
        two = build(self.scenario, seed=1, recurrent=False, team="separate")
        for network in two.networks:
            network.load_state_dict(one.state_dict())
        flights = [self.fly(model, seed=5) for model in (one, two)]
        self.assertEqual(flights[0][1], flights[1][1])
        numbers = [number_of(r) for r in flights[1][0]]
        self.assertEqual(set(numbers), {0, 1})
        for record in flights[1][0]:
            cells, vector, actions = record["inputs"]
            record["inputs"] = (cells, vector[:-1], actions)
        self.assert_same_records(flights[0][0], flights[1][0], exact=True)

    def test_an_unknown_aircraft_is_an_error(self):
        model = build(self.scenario, team="separate")
        records, _, _ = self.fly(model)
        inputs, _ = stacked(records[:1])
        inputs[1][0, -1] = 2
        with self.assertRaisesRegex(ValueError, "expected aircraft 0 to 1"):
            model(*inputs)


class TestUpdate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenario = scenarios()[0]

    def collect(self, model):
        torch.manual_seed(0)
        with torch.no_grad():
            records, _ = ppo.rollout_geographic(model, self.scenario, **FLIGHT)
        return records

    def branch(self, records):
        for record in records:
            options = torch.nonzero(record["mask"]).reshape(-1)[:2]
            record["vine"] = {"action": options, "log_prob": torch.full((2,), -1.0), "advantage": torch.tensor([1.0, -1.0])}

    def test_packed_worker_episodes_keep_loss_gradients_and_saved_weights(self):
        from copy import deepcopy
        from tempfile import TemporaryDirectory
        from pathlib import Path

        case = scenarios()[0]
        for team in ("one", "separate"):
            for branched in (False, True):
                with self.subTest(team=team, branched=branched):
                    initial = build(case, team=team, recurrent=True)
                    steps, _ = ppo.rollout_geographic(initial, case, deterministic=True, **FLIGHT)
                    self.assertGreater(len(steps), 2)
                    episodes = [steps, [], steps[:2]]
                    views = [ppo._unpack_records(ppo._pack_records(ep), keep_packed=True) for ep in episodes]
                    for records in filter(None, views):
                        records[0]["return"] = records[0]["return"] + 0.125
                        records[0]["advantage"] = records[0]["advantage"] - 0.25
                        if branched:
                            self.branch([records[1]])
                            self.assertEqual(records[1]["vine"]["action"].numel(), 2)
                        actual = ppo._pack_episode(records)
                        self.assertEqual(actual["inputs"][0].data_ptr(), records[0]["inputs"][0].data_ptr())
                        torch.testing.assert_close(actual["return"][0], records[0]["return"], atol=0, rtol=0)
                    runs = []
                    with TemporaryDirectory() as directory:
                        for i, record_input in enumerate(([list(ep) for ep in views], views)):
                            torch.manual_seed(2)
                            net = deepcopy(initial).train()
                            optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
                            diagnostics = {}
                            loss = ppo.ppo_update_geographic(net, optimizer, record_input, epochs=2,
                                                             normalize_advantages=True, diagnostics=diagnostics)
                            self.assertEqual(ppo.ppo_update_geographic(net, optimizer, [record_input[1]]), 0.0)
                            target = Path(directory) / f"{i}.pt"
                            torch.save(net.state_dict(), target)
                            weights = torch.load(target, weights_only=True)
                            gradients = [None if param.grad is None else param.grad.detach().reshape(-1).view(torch.uint8)
                                         for param in net.parameters()]
                            runs.append((loss, diagnostics, weights, gradients))
                    self.assertEqual(runs[0][:2], runs[1][:2])
                    self.assertEqual(runs[0][2].keys(), runs[1][2].keys())
                    for key in runs[0][2]:
                        self.assertTrue(torch.equal(runs[0][2][key].reshape(-1).view(torch.uint8),
                                                    runs[1][2][key].reshape(-1).view(torch.uint8)), key)
                    for left, right in zip(runs[0][3], runs[1][3], strict=True):
                        self.assertTrue(left is right if left is None or right is None else torch.equal(left, right))

    def test_an_update_moves_only_the_network_that_decided(self):
        for branched in (False, True):
            for own in (0, 1):
                with self.subTest(branched=branched, own=own):
                    model = build(self.scenario, team="separate").train()
                    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
                    records = self.collect(model)
                    if branched:
                        self.branch(records)
                    ppo.ppo_update_geographic(model, optimizer, records)  # both networks now have momentum
                    before = [bits(network) for network in model.networks]
                    ppo.ppo_update_geographic(model, optimizer, [r for r in records if number_of(r) == own], epochs=2)
                    self.assertTrue(changed(before[own], model.networks[own]))
                    self.assertEqual(changed(before[1 - own], model.networks[1 - own]), [])

    def test_each_network_has_its_own_gradient_limit(self):
        model = build(self.scenario, team="separate").train()
        records = self.collect(model)
        for record in records:
            record["return"] = torch.tensor(1e4)
        before = [torch.nn.utils.parameters_to_vector(network.parameters()).detach().clone() for network in model.networks]
        ppo.ppo_update_geographic(model, torch.optim.SGD(model.parameters(), lr=1.0), records)
        for old, network in zip(before, model.networks):
            step = torch.nn.utils.parameters_to_vector(network.parameters()).detach() - old
            self.assertAlmostEqual(float(step.norm()), 0.5, places=3)


class TestBlindInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenario = scenarios()[0]
        cls.observation = GeographicTrainingEnv(cls.scenario, action_mode="frontier").reset()
        size = cls.observation["cell_size_m"]
        target = ParametricActionMapper(size).targets(cls.observation)[2]  # a target of both action sets
        cls.other = {"index": 1, "position_m": [100.0, 200.0], "water_l": 0, "phase": "transit_to_drop",
                     "target_m": [target[1] * size, target[0] * size], "busy_remaining_s": 60.0}

    def seen(self, other):
        fleet = [a for a in self.observation["fleet"] if a["index"] == 0] + ([other] if other else [])
        return {**self.observation, "fleet": fleet}

    def others(self):
        yield "flying to a target", self.other
        yield "moves", {**self.other, "position_m": [900.0, 700.0]}
        yield "refills", {**self.other, "phase": "refill", "water_l": 6000, "target_m": [0.0, 0.0]}
        yield "changes target", {**self.other, "target_m": [self.other["target_m"][0], self.other["target_m"][1] + 100.0]}
        yield "waits", {**self.other, "phase": "holding", "target_m": None, "busy_remaining_s": 5.0}

    def test_blind_inputs_are_those_of_a_flight_without_others(self):
        for mode, input_mode in (("frontier", "cells"), ("parametric", "cells"), ("frontier", "image")):
            def tensorizer(**options):
                base = {"imagery_dir": "unused", "include_thermal": True} if input_mode == "image" else {}
                return ppo.make_input_tensorizer(self.scenario, input_mode=input_mode, measured_intensity=True, focus_slots=True,
                                                 action_features=True, frontier=mode == "frontier", **base, **options)

            image = np.zeros((15 * 4, 15 * 4, 3), dtype=np.uint8)
            with patch("pandion.imagery_acquire.load_activation_image", return_value=image), patch.dict(ppo._IMAGE_CACHE, clear=True):
                sees, blind = tensorizer(), tensorizer(blind_team=True)
                numbered = tensorizer(blind_team=True, aircraft_number=True)
            nobody = sees.extract_arrays(self.seen(None))
            sights = []
            for name, other in self.others():
                with self.subTest(mode=mode, input_mode=input_mode, other=name):
                    observation = self.seen(other)
                    for mine, reference in zip(blind.extract_arrays(observation), nobody, strict=True):
                        np.testing.assert_array_equal(mine, reference)
                    for ego in (0, 1):
                        vector = numbered.extract_arrays({**observation, "aircraft_index": ego})[-2]
                        np.testing.assert_array_equal(vector, np.append(nobody[-2], np.float32(ego)))
                    sights.append(sees.extract_arrays(observation))
                    self.assertFalse(all(np.array_equal(a, b) for a, b in zip(sights[-1], nobody)))
            for later in sights[1:]:
                self.assertFalse(all(np.array_equal(a, b) for a, b in zip(sights[0], later)))
            self.assertFalse(np.array_equal(sights[0][-1], nobody[-1]))  # the action features tell it too

    def test_forbidden_drops_are_masked_and_the_others_keep_their_number(self):
        for mode in ("frontier", "parametric"):
            with self.subTest(mode=mode):
                mapper = BlindTeamEnv(self.scenario, action_mode=mode).action_mapper()
                observation = self.seen(self.other)
                free, valid = mapper.targets(alone(observation)), mapper.targets(observation)
                claimed = claimed_cells(observation)
                self.assertTrue(claimed & set(free.values()))
                self.assertEqual(valid, {i: cell for i, cell in free.items() if cell not in claimed})
                mask = mapper.compute_mask(observation)
                self.assertEqual({i for i, ok in enumerate(mask) if ok and i > 1}, set(valid))
                with self.assertRaisesRegex(ValueError, "no valid target"):
                    mapper.to_order(min(set(free) - set(valid)), observation)

    def test_the_drop_lands_on_the_cell_the_network_chose(self):
        for mode in ("frontier", "parametric"):
            with self.subTest(mode=mode):
                distances = (0,) if mode == "frontier" else (0, 1)
                model = build(self.scenario, action_mode=mode, team="separate", blind_team=True, drop_distances=distances)
                torch.manual_seed(2)
                replays = []
                with torch.no_grad():
                    records, metrics = ppo.rollout_geographic(model, self.scenario, replay_out=replays, **FLIGHT)
                self.assertEqual(metrics["rejected_orders"], 0)
                chosen = [divmod(int(r["inputs"][2][int(r["action"]) - 2, 0]), 15) for r in records if int(r["action"]) > 1]
                flown = [d["order"]["target_m"] for d in replays[0]["decisions"] if d["order"]["type"] == "DROP"]
                self.assertGreater(len(flown), 3)
                self.assertEqual([[c * 100.0, r * 100.0] for r, c in chosen], flown)


class TestConfiguration(unittest.TestCase):
    def test_defaults_are_those_of_before(self):
        scenario = scenarios()[0]
        torch.manual_seed(42)
        model = ppo.build_policy_model(scenario, **MODEL)
        self.assertIs(type(model), ImageActorCritic)
        observation = GeographicTrainingEnv(scenario, action_mode="frontier").reset()
        inputs = ppo.make_input_tensorizer(scenario, **INPUTS, focus_slots=True, frontier=True, action_features=True).extract_arrays(observation)
        self.assertEqual(len(model.state_dict()), BEFORE["tensors"])
        self.assertEqual(sum(p.numel() for p in model.parameters()), BEFORE["parameters"])
        self.assertAlmostEqual(sum(float(v.abs().sum()) for v in model.state_dict().values()), BEFORE["weights"], places=1)
        self.assertEqual([list(a.shape) for a in inputs], BEFORE["shapes"])
        for array, total in zip(inputs, BEFORE["inputs"]):
            self.assertAlmostEqual(float(np.abs(array).sum(dtype=np.float64)), total, places=2)

    def test_separate_networks_are_built_one_after_the_other(self):
        scenario = scenarios()[0]
        torch.manual_seed(42)
        expected = [ppo.build_policy_model(scenario, **MODEL) for _ in range(2)]
        torch.manual_seed(42)
        model = ppo.build_policy_model(scenario, **MODEL, team="separate")
        self.assertIsInstance(model, TeamActorCritic)
        for network, reference in zip(model.networks, expected, strict=True):
            self.assertEqual(changed(bits(reference), network), [])
        self.assertTrue(changed(bits(expected[0]), expected[1]))

    def test_other_configurations_are_refused(self):
        frontier = ["--input-mode", "cells", "--action-mode", "frontier", "--action-features"]
        for options, message in ((["--team", "separate", *frontier], "fleet of two or more"),
                                 (["--blind-team", *frontier], "fleet of two or more"),
                                 (["--team", "separate", "--fleet-size", "2"], "image or cells inputs"),
                                 (["--blind-team", "--feedforward", "--fleet-size", "2", "--input-mode", "cells"], "parametric or frontier"),
                                 (["--blind-team", "--fleet-size", "2", *frontier], "memory of one recurrent network")):
            errors = io.StringIO()
            with self.subTest(options), patch("sys.argv", ["geographic_ppo", *options]), redirect_stderr(errors), \
                    self.assertRaises(SystemExit):
                ppo.main()
            self.assertIn(message, " ".join(errors.getvalue().split()))

    def test_reports_name_the_options_only_when_enabled(self):
        report = {"recurrent": True, "fleet_size": 2, "input_mode": "cells", "action_mode": "frontier"}
        plain = inference_config(report)
        self.assertFalse({"team", "blind_team"} & set(plain))
        self.assertEqual(inference_config({**report, "team": "one", "blind_team": False}), plain)
        self.assertEqual(inference_config({**report, "team": "separate", "blind_team": True}), {**plain, "team": "separate", "blind_team": True})
        for wrong in ({"team": "three"}, {"blind_team": "yes"}):
            with self.assertRaisesRegex(ValueError, "team must be"):
                inference_config({**report, **wrong})
        folds = [{**report, "_path": name, "seed": seed, "holdout_activation": "EMSR1", **options}
                 for seed, (name, options) in enumerate((("a", {}), ("b", {"team": "separate"}), ("c", {"team": "separate", "blind_team": True})))]
        check_comparable([folds[0], {**folds[0], "seed": 9}])
        for first, second, field in ((0, 1, "team"), (1, 2, "blind_team")):
            with self.assertRaisesRegex(ValueError, f"in: {field}"):
                check_comparable([folds[first], folds[second]])


class TestTraining(unittest.TestCase):
    def case(self):
        case = test_training_state.TestTrainingState()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.args += ["--action-mode", "frontier", "--action-features", "--action-skip", "--measured-intensity", "--fleet-size", "2",
                      "--water-on-burning", "--drop-cap", "none", "--skip-forced", "--team", "separate"]
        return case

    def test_stop_continue_save_load_and_fly_from_the_report(self):
        case = self.case()
        case.check_resume(["--select", "--candidates", "1", "--eval-every", "1", "--rollout-workers", "2", "--blind-team",
                           "--selection-activations", "EMSR583", "--vine-states", "1", "--vine-actions", "2"])
        report = json.loads(case.report.read_text())
        self.assertEqual((report["team"], report["blind_team"]), ("separate", True))
        family = ppo.load_geographic_split("development", case.root / "family", synthetic=True)
        model, info = load_policy_artifact(case.weights, case.report, family)
        self.assertEqual(info["checkpoint_report_binding"], "verified")
        self.assertEqual(changed(torch.load(case.weights, weights_only=True), model), [])
        config = inference_config(report)
        flown = ppo.with_water_model(ppo.with_fleet(family[:1], 2), config["water_model"])[0]
        _, metrics = ppo.rollout_geographic(model, flown, deterministic=True, **{**FLIGHT, "drop_bonus_per_cell": 0.25})
        paths = {"net": case.weights}
        self.assertEqual(fleet_row((config, None, paths, flown, {}))["net"]["final_burned_ha"], metrics["final_burned_ha"])
        self.assertEqual(headline_row((report, None, paths, flown))["net"], metrics["final_burned_ha"])

        from pandion.workspace import policy_replay
        self.assertEqual(policy_replay(model, family[0])["outcomes"]["final_burned_ha"], metrics["final_burned_ha"])
        evaluation = case.root / "evaluation.json"
        with patch("sys.argv", ["geographic_ppo", "--synthetic", "--scenarios-dir", str(case.root / "family"), "--eval", "--checkpoint",
                                str(case.weights), "--training-report", str(case.report), "--eval-scenarios", "1", "--output",
                                str(evaluation)]), test_training_state.redirect_stdout(io.StringIO()):
            ppo.main()
        evaluation = json.loads(evaluation.read_text())
        self.assertEqual({key: evaluation[key] for key in ("team", "blind_team", "action_skip")},
                         {"team": "separate", "blind_team": True, "action_skip": True})

        for option in (["--fleet-size", "2"], ["--team", "separate"], ["--fleet-size", "2", "--blind-team", "--team", "separate"]):  # what it was trained with
            self.assertEqual(self.evaluate(case, *option)[0], 0, option)
        for option, value, trained_with in (("--fleet-size", "3", "2"), ("--fleet-size", "1", "2"), ("--team", "one", "separate")):
            code, message = self.evaluate(case, option, value)
            self.assertEqual(code, 2)
            self.assertIn(f"{option} {value} conflicts with the training report ({trained_with})", message)

        for wrong in ({"blind_team": False}, {"team": "one"}):
            case.report.write_text(json.dumps({**report, **wrong}))
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, "binding mismatch"):
                load_policy_artifact(case.weights, case.report, family)
        for wrong in ({"team": "separate"}, {"blind_team": True, "recurrent": False}, {}):
            with self.subTest(wrong), self.assertRaises(RuntimeError):  # a loader that forgets an option cannot fly the weights
                ppo.build_policy_model(flown, **MODEL, **wrong).load_state_dict(torch.load(case.weights, weights_only=True))

    def evaluate(self, case, *options):
        errors = io.StringIO()
        with patch("sys.argv", ["geographic_ppo", "--synthetic", "--scenarios-dir", str(case.root / "family"), "--eval", "--checkpoint", str(case.weights),
                                "--training-report", str(case.report), "--eval-scenarios", "1", "--input-mode", "cells", "--action-mode", "frontier",
                                *options]), \
                test_training_state.redirect_stdout(io.StringIO()), redirect_stderr(errors):
            try:
                ppo.main()
            except SystemExit as stop:
                return stop.code, errors.getvalue()
        return 0, ""

    def test_options_that_contradict_a_report_of_one_network_are_refused(self):
        case = self.case()
        case.args.remove("--team"), case.args.remove("separate")
        case.args[case.args.index("--updates") + 1] = "1"
        case.run_cli("--train")
        for option, message in ((["--team", "separate", "--fleet-size", "2"], "--team separate conflicts"),
                                (["--team", "separate", "--blind-team", "--fleet-size", "2"], "--team separate conflicts"),
                                (["--blind-team", "--feedforward", "--fleet-size", "2"], "--blind-team True conflicts")):
            with self.subTest(option):
                code, error = self.evaluate(case, *option)
                self.assertEqual(code, 2)
                self.assertIn(message, error)

    def test_batched_training_moves_both_networks(self):
        random.seed(0)
        torch.manual_seed(0)
        scenario = scenarios(horizon_s=900.0)
        start = ppo.build_policy_model(scenario[0], **MODEL, team="separate", blind_team=True)
        torch.manual_seed(0)
        model, _ = ppo.train_geographic_ppo(scenario, updates=1, episodes_per_update=2, rollout_envs=2, rollout_workers=0, team="separate",
                                            blind_team=True, skip_forced=True, image_checkpoint_chunk=3, **MODEL)
        for before, network in zip(start.networks, model.networks, strict=True):
            self.assertTrue(changed(bits(before), network))
            self.assertEqual(network.IMAGE_CHUNK, 3)


if __name__ == "__main__":
    unittest.main()
