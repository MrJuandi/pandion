"""Branched returns on a small game whose rewards are known, played again by hand."""
import os
import random
import unittest
from collections import Counter
from unittest.mock import MagicMock, patch

import numpy as np

from pandion.geographic_ppo import HAS_TORCH

if not HAS_TORCH:
    raise unittest.SkipTest("PyTorch not installed")

import torch

from pandion import geographic_ppo, vine

SNAPSHOTS = (False, True) if hasattr(os, "fork") else (False,)
FORCED = (0, 3, 6)  # steps of the game with a single valid action


class Game:
    """Eight steps. The reward depends on the step, the action and how often action 2 was taken before."""

    def __init__(self, reward):
        self.reward, self.step, self.taken = reward, 0, []

    def observation(self):
        return {"step": self.step, "taken": list(self.taken)}

    def step_discrete(self, action):
        assert self.step not in FORCED or action == 0
        reward = self.reward(self.step, action, self.taken.count(2))
        self.taken.append(action)
        self.step += 1
        return self.observation(), reward, self.step == 8, {}


class Mapper:
    def compute_mask(self, observation):
        return [True, False, False] if observation["step"] in FORCED else [True, True, True]

    def to_mask_torch(self, observation, device=None):
        return torch.tensor([self.compute_mask(observation)])


class Tensorizer:
    def to_torch(self, observation, device=None):
        return (torch.tensor([[observation["step"], len(observation["taken"])]]),)


class Memory:
    """Recurrent policy: its state is the list of steps it has been asked about, and its logits depend on it."""
    recurrent = True

    def __init__(self, logits):
        self.logits = logits

    def forward(self, inputs, state=None):
        state = (*(state or ()), int(inputs[0, 0]))
        return torch.tensor([self.logits(state)], dtype=torch.float32), None, state

    @staticmethod
    def _masked(logits, mask):
        return torch.where(mask, logits, torch.tensor(-1e9))


def rewards(step, action, twos):
    return (step + 1) * 1.7 + action * (step + 2) ** 2 - 0.3 * twos * step


def branch(model, actions, chosen, reward=rewards, **options):
    options = {"branch_actions": 6, "seed": 3, "skip_forced": True, "drop_bonus_per_cell": 0.0, **options}

    def new_env(*_):
        env = Game(reward)
        return env, env.observation(), Mapper(), Tensorizer()
    with patch.object(vine, "_new_env", new_env):
        return vine.vine_episode(model, {}, actions, chosen, **options)


class BranchTests(unittest.TestCase):
    def play(self, choose, prefix, action, skip_forced):
        """Sum of rewards from the branched action on, with the policy's own (certain) choices afterwards."""
        taken, asked, total, remaining, branched = [], (), 0.0, list(prefix), False
        for step in range(8):
            if step in FORCED and skip_forced:
                move = 0
            else:
                asked += (step,)
                if remaining:
                    move = remaining.pop(0)
                elif not branched:
                    move, branched = action, True
                else:
                    move = 0 if step in FORCED else choose(asked)
            if branched:
                total += rewards(step, move, taken.count(2))
            taken.append(move)
        return total

    def test_returns_are_the_rewards_from_the_branched_action_to_the_end(self):
        def choose(asked):  # depends on everything the policy has seen
            return sum((i + 1) * s for i, s in enumerate(asked)) % 3

        for skip_forced, prefix, chosen in ((True, [2, 1, 0, 2, 1], [0, 2, 4]), (False, [0, 2, 1, 0, 0, 2, 0, 1], [1, 5])):
            queried = [s for s in range(8) if s not in FORCED or not skip_forced]
            for snapshot in SNAPSHOTS:
                for decision in chosen:
                    def logits(state, open_step=queried[decision]):
                        if state[-1] == open_step:  # any action at the branched step, a certain one elsewhere
                            return [0.1 * len(state), 0.5, 0.2]
                        return [60.0 * (k == choose(state)) for k in range(3)]
                    with self.subTest(skip_forced=skip_forced, snapshot=snapshot, decision=decision):
                        result = branch(Memory(logits), prefix, [decision], skip_forced=skip_forced, snapshot=snapshot)[0]
                        self.assertEqual(result["decision"], decision)
                        self.assertGreater(len(set(result["actions"])), 1)
                        expected = [self.play(choose, prefix[:decision], a, skip_forced) for a in result["actions"]]
                        np.testing.assert_allclose(result["returns"], expected, atol=1e-9)
                        probabilities = np.exp([0.1 * (decision + 1), 0.5, 0.2])
                        np.testing.assert_allclose(np.exp(result["log_probs"]),
                                                   (probabilities / probabilities.sum())[result["actions"]], rtol=1e-5)

    def test_results_follow_the_order_of_the_request(self):
        model = Memory(lambda state: [0.0, 0.0, 0.0])
        for snapshot in SNAPSHOTS:
            got = branch(model, [0, 1, 2, 0, 1], [3, 0, 2], snapshot=snapshot)
            self.assertEqual([b["decision"] for b in got], [3, 0, 2])

    def test_actions_are_sampled_with_the_policy_probabilities(self):
        logits = [0.0, 1.0, -0.5]
        expected = np.exp(logits) / np.exp(logits).sum()
        for snapshot in SNAPSHOTS:
            result = branch(Memory(lambda state: logits), [0] * 5, [1], branch_actions=6000, snapshot=snapshot)[0]
            counts = Counter(result["actions"])
            np.testing.assert_allclose([counts[a] / 6000 for a in range(3)], expected, atol=0.03)

    def last_actions(self, seed, decision, snapshot=False):
        """Sampled actions and, for each, the later choices, read from the digits of the return."""
        result = branch(Memory(lambda state: [0.0, 1.0, -0.5]), [0] * 5, [decision], seed=seed, snapshot=snapshot,
                        reward=lambda step, action, _: 0.0 if step == [1, 2, 4, 5, 7][decision] else action * 10.0 ** (7 - step))[0]
        return result["actions"], [f"{round(r):08d}" for r in result["returns"]]

    def test_branches_of_a_decision_share_the_later_random_numbers(self):
        for snapshot in SNAPSHOTS:
            actions, later = self.last_actions(3, 1, snapshot)
            self.assertGreater(len(set(actions)), 1)
            self.assertEqual(len(set(later)), 1)

    def test_later_choices_follow_the_policy_and_are_independent_of_the_branched_ones(self):
        counts, same, equal_decisions = Counter(), 0, 0
        for seed in range(500):
            actions, later = self.last_actions(seed, 1)
            counts.update(later[0][i] for i in (4, 5, 7))  # the free steps after decision 1
            same += int(later[0][4]) == actions[0]
            equal_decisions += self.last_actions(seed, 2)[1][0][5] == later[0][4]
        expected = np.exp([0.0, 1.0, -0.5]) / np.exp([0.0, 1.0, -0.5]).sum()
        np.testing.assert_allclose([counts[str(a)] / 1500 for a in range(3)], expected, atol=0.05)
        chance = float((expected ** 2).sum())  # two independent draws agree this often
        self.assertAlmostEqual(same / 500, chance, delta=0.08)
        self.assertAlmostEqual(equal_decisions / 500, chance, delta=0.08)

    def test_branches_are_built_like_the_collected_episode(self):
        """Same environment and same inputs, whatever the options."""
        class Built(Exception):
            pass
        options = {"drop_bonus_per_cell": 0.4, "reward_reference": "heuristic", "input_mode": "image", "imagery_dir": "images",
                   "include_ros": "ros", "include_thermal": "thermal", "measured_intensity": "measured",
                   "learned_speed": "speed", "learned_hold": "hold", "learned_burn": "burn"}
        for team in ({}, {"blind_team": True, "aircraft_number": True}):
            model = MagicMock(action_mode="frontier", drop_distances=(0,), action_feature_dim=5, _pandion_inference={}, team_inputs=team)
            built = []
            for run in (lambda: geographic_ppo.rollout_geographic(model, {}, **options),
                        lambda: vine.vine_episode(model, {}, [0], [0], branch_actions=1, seed=0, skip_forced=True, **options)):
                with (patch("pandion.team_model.team_env") as team_env, patch.object(geographic_ppo, "team_env", team_env),
                      patch.object(geographic_ppo, "make_input_tensorizer", side_effect=Built) as tensorizer):
                    with self.assertRaises(Built):
                        run()
                env = team_env.return_value
                env.call_args.kwargs.pop("record_observations", None)
                built.append((team_env.call_args, env.call_args, tensorizer.call_args))
            self.assertEqual(built[0], built[1])
            self.assertEqual(built[0][0].args, (bool(team),))
            self.assertLessEqual(team.items(), built[0][2].kwargs.items())


class AllocationTests(unittest.TestCase):
    def test_shares_are_the_closest_whole_numbers_to_the_proportional_ones(self):
        rng = random.Random(0)
        for _ in range(50):
            weights = [rng.uniform(0.5, 3.0) for _ in range(5)]
            alloc = vine.allocate_vine_states([100] * 5, weights, 4, floor=0)
            exact = [20 * w / sum(weights) for w in weights]
            self.assertEqual(sum(alloc), 20)
            # Largest remainders minimise the total distance to the exact shares: no single move improves it.
            distance = sum(abs(a - e) for a, e in zip(alloc, exact))
            for i in range(5):
                for j in range(5):
                    moved = [a + (k == i) - (k == j) for k, a in enumerate(alloc)]
                    self.assertGreaterEqual(sum(abs(a - e) for a, e in zip(moved, exact)), distance - 1e-9)

    def test_every_episode_keeps_its_floor(self):
        self.assertEqual(vine.allocate_vine_states([9, 9, 9], [0.0, 0.0, 1.0], 3, floor=2), [2, 2, 5])


if __name__ == "__main__":
    unittest.main()
