"""A branch stops once its fire can reach no new cell (docs/TRAINING_PERFORMANCE.md), and nothing else changes."""

from importlib.util import find_spec
from random import Random
import unittest
from unittest.mock import patch

from pandion.environment import MOISTURE_KEYS, SCHEMA_VERSION as ENVIRONMENT_SCHEMA_VERSION
from pandion.geographic_family import build_synthetic_cems_fixture, generate_geographic_scenario
from pandion.geographic_training_env import GeographicTrainingEnv
from pandion.model import HAS_TORCH

if not find_spec("pyretechnics"):
    raise unittest.SkipTest("requires pyretechnics")

SIDE = 15
DAMP = dict(zip(MOISTURE_KEYS, (0.08, 0.09, 0.10, 0.08, 0.6, 0.9)))


def strip(width=1, burning=True, fleet=2, weather=False, horizon_s=2400.0, wind=(3.0, 0.0)):
    """A strip of grass, ``width`` cells wide, lit at one end: little water can stop it. With ``weather`` the wind
    changes twice, each time enough to change what a drop holds and when the fire arrives."""
    fixture = build_synthetic_cems_fixture("EMSR578", utm_zone=31, rows=25, cols=25)
    scenario = generate_geographic_scenario(fixture, index=0, split="development", window_rows=SIDE,
                                            window_cols=SIDE, horizon_s=horizon_s)
    lanes = range(7, 7 + width)
    scenario["fire"]["fuel_grid"] = [[102 if r in lanes else 0 for _ in range(SIDE)] for r in range(SIDE)]
    scenario["fire"]["burn_mask"] = [[r in lanes and c < 2 for c in range(SIDE)] for r in range(SIDE)]
    scenario["fire"]["moisture"] = dict(DAMP)
    scenario["fire"]["wind_to_m_s"] = list(wind)
    scenario.pop("environment", None)
    if weather:
        ends = (0.0, horizon_s / 3, 2 * horizon_s / 3, horizon_s)
        scenario["environment"] = {"schema_version": ENVIRONMENT_SCHEMA_VERSION, "weather_mode": "synthetic_intervals",
                                   "forcing": [{"start_s": start, "end_s": end, "available_at_s": start,
                                                "midflame_wind_to_m_s": [speed, 0.0], "moisture": dict(DAMP)}
                                               for start, end, speed in zip(ends, ends[1:], (2.0, 5.0, 3.0))]}
    scenario["aircraft"]["fleet_size"] = fleet
    scenario["water_model"] = {"burning_cells": burning, "max_stacked_drops": None}
    return scenario


STRIPS = ({}, {"burning": False}, {"fleet": 1}, {"weather": True}, {"width": 2}, {"width": 3, "weather": True},
          {"weather": True, "burning": False, "fleet": 1}, {"width": 2, "wind": (7.0, 0.0)})


def environment(scenario, asking):
    env = GeographicTrainingEnv(scenario, action_mode="frontier", drop_bonus_per_cell=0.0,
                                reward_reference="heuristic", share_observations=True)
    return env, env.reset(_branch_return_only=asking)


def any_order(env, observation, chance, water=0.5):
    """A valid action at random: a drop with probability ``water``, when there is one, and otherwise a wait or a
    refill."""
    valid = [i for i, ok in enumerate(env.action_mapper().compute_mask(observation)) if ok]
    drops = [i for i in valid if i >= 2]
    return chance.choice(drops if drops and chance.random() < water else [i for i in valid if i < 2] or drops)


def queued_arrivals(env):
    """Whether the fire still has arrivals queued before the horizon: all that was looked at before."""
    local = env._episode.gi_frame.f_locals
    return bool(local["queue"] and local["queue"][0][0] <= local["last_arrival_s"])


class SettledFireTests(unittest.TestCase):
    def test_asking_leaves_the_fire_as_it_was(self):
        """Everything the flight can show is compared with a flight that is never asked, up to the whole replay: what
        the question fails to put back, in these structures or in one added later, changes it or breaks the flight."""
        answers = set()
        for seed, options in enumerate(STRIPS):
            scenario = strip(**options)
            (asking, observation), (plain, other) = environment(scenario, True), environment(scenario, False)
            chance, done = Random(seed), False
            while not done:
                here, there = (env._episode.gi_frame.f_locals for env in (asking, plain))
                for name in ("arrival", "best", "burnout", "knocked_down", "queue", "drop_times", "burning_drop_times"):
                    self.assertEqual(here[name], there[name], name)
                self.assertEqual(observation, other)
                if queued_arrivals(asking):
                    answers.add(asking._branch_growth_pending[0])
                action = any_order(asking, observation, chance)
                observation, reward, done, _ = asking.step_discrete(action)
                other, expected, _, _ = plain.step_discrete(action)
                self.assertEqual(reward.hex(), expected.hex())
            self.assertEqual(asking.replay, plain.replay)
        self.assertEqual(answers, {True, False})  # asked and answered both ways

    def test_once_settled_no_orders_burn_a_new_cell(self):
        stopped_by_water = 0
        for options in STRIPS:
            scenario = strip(**options)
            for seed in range(12):
                water = (0.0, 0.1, 0.3, 0.9)[seed % 4]  # from fires left alone to fires drowned at once
                env, observation = environment(scenario, True)
                chance, done, settled, total = Random(seed), False, None, 0.0
                while not done:
                    if settled is None and (left := env._remaining_branch_reward()) is not None:
                        settled, area = left, env._area_ha
                        stopped_by_water += queued_arrivals(env)
                    observation, reward, done, _ = env.step_discrete(any_order(env, observation, chance, water))
                    if settled is not None:
                        total += reward
                        self.assertEqual(env._area_ha, area, (options, seed))
                if settled is not None:
                    self.assertEqual(env.replay["affected_area_ha"], area, (options, seed))
                    self.assertEqual(total, settled, (options, seed))
        self.assertGreater(stopped_by_water, 8)  # fires that the queued arrivals alone did not show as over


@unittest.skipUnless(HAS_TORCH and hasattr(__import__("os"), "fork"), "needs torch and os.fork")
class SettledBranchTests(unittest.TestCase):
    """Forked branches, which stop at a settled fire, against the branches without ``fork``, which never stop."""

    def check(self, scenario, **model_options):
        import torch
        from pandion import geographic_ppo as ppo, vine

        torch.manual_seed(1)
        model = ppo.build_policy_model(scenario, input_mode="cells", action_mode="frontier", action_features=True,
                                       **model_options).eval()
        flights = {}
        fewer = settled_returns = 0
        for seed in range(2):
            torch.manual_seed(seed)
            trail = []
            records, _ = ppo.rollout_geographic(model, scenario, input_mode="cells", skip_forced=True, trail=trail,
                                                drop_bonus_per_cell=0.0, reward_reference="heuristic")
            actions = [int(r["action"]) for r in records]

            def branch(**how):
                return vine.vine_episode(model, scenario, actions, list(range(0, len(actions), max(1, len(actions) // 5))), branch_actions=3,
                                         seed=seed, skip_forced=True, drop_bonus_per_cell=0.0,
                                         reward_reference="heuristic", input_mode="cells", **how)

            plain = branch()
            for name, never_cut in (("cut", False), ("whole", True)):
                with patch.object(vine, "_forked_return", wraps=vine._forked_return) as flown:
                    if never_cut:
                        with patch.object(GeographicTrainingEnv, "_remaining_branch_reward", return_value=None):
                            branches = branch(snapshot=True, trail=trail)
                    else:
                        branches = branch(snapshot=True, trail=trail)
                flights[name] = flown.call_count
                self.assertEqual([[x.hex() for x in b["returns"]] for b in branches],
                                 [[x.hex() for x in b["returns"]] for b in plain])
                self.assertEqual(branches, plain)
            fewer += flights["whole"] - flights["cut"]
            settled_returns += sum(len(set(b["actions"])) > 1 for b in plain)
        self.assertGreater(fewer, 0)  # some decisions were settled and not flown
        self.assertGreater(settled_returns, 0)

    def test_water_on_unburned_and_burning_cells_one_and_two_aircraft(self):
        for options in ({}, {"burning": False}, {"fleet": 1}, {"burning": False, "fleet": 1}):
            with self.subTest(**options):
                self.check(strip(horizon_s=1500.0, **options))

    def test_weather_that_changes(self):
        self.check(strip(horizon_s=1500.0, weather=True))
        self.check(strip(horizon_s=1500.0, width=2, weather=True))

    def test_one_network_per_aircraft(self):
        for options in ({}, {"weather": True}):
            with self.subTest(**options):
                self.check(strip(horizon_s=1500.0, **options), team="separate", target_state=True)


if __name__ == "__main__":
    unittest.main()
