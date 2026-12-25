"""PPO targets and update against brute-force sums and a numerical gradient of the loss written by hand."""
import math
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pandion.geographic_ppo import HAS_TORCH, RewardScaler, attach_vine_samples, ppo_update_geographic, returns_and_advantages

if not HAS_TORCH:
    raise unittest.SkipTest("PyTorch not installed")

import torch

REWARDS, VALUES = [1.0, -2.0, 0.5, 3.0], [0.3, -0.1, 0.2, -0.7]


class TargetTests(unittest.TestCase):
    def test_discounted_returns_are_the_sums_over_later_rewards(self):
        returns, advantage = returns_and_advantages(REWARDS, VALUES, 0.9, normalize=False)
        expected = [sum(0.9 ** (k - t) * REWARDS[k] for k in range(t, 4)) for t in range(4)]
        np.testing.assert_allclose(returns, expected, rtol=1e-6)
        np.testing.assert_allclose(advantage, np.subtract(expected, VALUES), rtol=1e-6)

    def test_gae_is_the_weighted_mean_of_the_n_step_advantages(self):
        gamma, lam = 0.9, 0.7

        def n_step(t, n):  # rewards of n steps and the value after them, zero past the end
            tail = VALUES[t + n] if t + n < 4 else 0.0
            return sum(gamma ** k * REWARDS[t + k] for k in range(min(n, 4 - t))) + gamma ** n * tail - VALUES[t]
        expected = [(1 - lam) * sum(lam ** (n - 1) * n_step(t, n) for n in range(1, 200)) for t in range(4)]
        returns, advantage = returns_and_advantages(REWARDS, VALUES, gamma, gae_lambda=lam, normalize=False)
        np.testing.assert_allclose(advantage, expected, rtol=1e-5)
        np.testing.assert_allclose(returns, np.add(expected, VALUES), rtol=1e-5)

    def test_normalising_changes_only_the_advantages(self):
        raw_returns, raw = returns_and_advantages(REWARDS, VALUES, 0.9, normalize=False)
        returns, advantage = returns_and_advantages(REWARDS, VALUES, 0.9)
        np.testing.assert_array_equal(returns, raw_returns)
        np.testing.assert_allclose(advantage, (raw - np.mean(raw.numpy())) / np.std(raw.numpy()), rtol=1e-5)

    def test_reward_scale_is_the_deviation_of_the_running_sums_of_each_episode(self):
        episodes, gamma, sums = ([1.0, 4.0, -2.0], [5.0, 0.5]), 0.9, []
        scaler = RewardScaler(gamma=gamma)
        for rewards in episodes:
            scaler.update(rewards)
            sums += [sum(gamma ** (t - k) * rewards[k] for k in range(t + 1)) for t in range(len(rewards))]
        self.assertAlmostEqual(scaler.scale, 1.0 / np.std(sums), places=6)


class Table(torch.nn.Module):
    """A policy and a value for each of a few states: the parameters are the logits and the values."""

    def __init__(self, table):
        super().__init__()
        self.table = torch.nn.Parameter(torch.tensor(table, dtype=torch.float64))

    def evaluate_log_probs(self, states, masks):
        rows = self.table[states]
        log_probs = torch.log_softmax(rows[:, :-1].masked_fill(~masks, -1e9), -1)
        return log_probs, -(log_probs.exp() * log_probs).sum(-1), rows[:, -1]

    def evaluate_actions(self, states, masks, actions):
        log_probs, entropy, values = self.evaluate_log_probs(states, masks)
        return log_probs.gather(1, actions[:, None])[:, 0], entropy, values


MASKS = np.array([[True, True, True], [True, True, False], [True, True, True], [False, True, True], [True, True, True]])
TABLE = np.array([[0.4, -0.3, 0.1, 0.5], [0.2, 0.6, 0.0, -0.4], [-0.5, 0.3, 0.7, 0.2], [0.0, 0.1, -0.2, 0.9], [0.3, 0.3, -0.6, 0.1]])


def log_softmax(table, state):
    logits = table[state, :3][MASKS[state]]
    out = np.full(3, np.nan)
    out[MASKS[state]] = logits - np.log(np.exp(logits).sum())
    return out


def loss_by_hand(table, episodes, *, normalize, clip=0.2, value_coef=0.5, entropy_coef=0.01):
    """The documented objective, one sample at a time."""
    steps = [r for ep in episodes for r in ep]
    branched = any("vine" in r for r in steps)
    if branched:
        samples = [(int(r["inputs"][0]), int(a), float(o), float(v)) for r in steps if "vine" in r
                   for a, o, v in zip(r["vine"]["action"], r["vine"]["log_prob"], r["vine"]["advantage"])]
    else:
        samples = [(int(r["inputs"][0]), int(r["action"]), float(r["log_prob"]), float(r["advantage"])) for r in steps]
    advantages = np.array([s[3] for s in samples])
    if normalize:
        advantages = (advantages - advantages.mean()) / advantages.std()
    policy = 0.0
    for (state, action, old, _), advantage in zip(samples, advantages):
        ratio = math.exp(log_softmax(table, state)[action] - old)
        policy -= min(ratio * advantage, min(max(ratio, 1 - clip), 1 + clip) * advantage) / len(samples)
    value = entropy = 0.0
    for r in steps:
        state = int(r["inputs"][0])
        log_probs = log_softmax(table, state)[MASKS[state]]
        value += (table[state, 3] - float(r["return"])) ** 2 / len(steps)
        entropy -= (np.exp(log_probs) * log_probs).sum() / len(steps)
    return policy + value_coef * value - entropy_coef * entropy


def gradient_by_hand(table, episodes, **options):
    out, h = np.zeros_like(table), 1e-6
    for i in np.ndindex(table.shape):
        up, down = table.copy(), table.copy()
        up[i] += h
        down[i] -= h
        out[i] = (loss_by_hand(up, episodes, **options) - loss_by_hand(down, episodes, **options)) / (2 * h)
    return out


def rollout(vine=False, scale=1.0):
    """Two episodes of three and two steps. Ratios fall below, inside and above the clip range, with advantages of both signs."""
    shifts, advantages, returns = [0.5, 0.05, -0.6, -0.4, 0.3], [1.5, -0.8, 0.9, -2.0, -0.4], [0.7, 0.1, -0.3, 1.4, 0.6]
    records = []
    for state, action in enumerate([0, 1, 2, 1, 0]):
        records.append({"inputs": (torch.tensor(state),), "mask": torch.tensor(MASKS[state]), "action": torch.tensor(action),
                        "log_prob": torch.tensor(log_softmax(TABLE, state)[action] + shifts[state], dtype=torch.float64),
                        "return": torch.tensor(returns[state] * scale, dtype=torch.float64),
                        "advantage": torch.tensor(advantages[state], dtype=torch.float64)})
    if vine:  # decisions 1 and 2 of the first episode only, neither of them the first
        for state, actions, shift, advantage in ((1, [0, 1, 1], [0.4, -0.4, 0.1], [2.0, -0.5, -1.5]),
                                                 (2, [2, 0, 1], [-0.5, 0.3, 0.0], [0.7, -1.1, -1.8])):
            records[state]["vine"] = {
                "action": torch.tensor(actions), "advantage": torch.tensor(advantage, dtype=torch.float64),
                "log_prob": torch.tensor([log_softmax(TABLE, state)[a] + s for a, s in zip(actions, shift)], dtype=torch.float64)}
    return [records[:3], records[3:]]


def update(episodes, table=TABLE, lr=1.0, **options):
    model = Table(table)
    loss = ppo_update_geographic(model, torch.optim.SGD(model.parameters(), lr=lr), episodes, **options)
    return model.table.detach().numpy().copy(), loss


class UpdateTests(unittest.TestCase):
    def test_one_step_follows_the_numerical_gradient_of_the_objective(self):
        for vine in (False, True):
            for normalize in (False, True):
                with self.subTest(vine=vine, normalize=normalize):
                    episodes, options = rollout(vine), {"value_coef": 0.3, "entropy_coef": 0.05}
                    gradient = gradient_by_hand(TABLE, episodes, normalize=normalize, **options)
                    gradient *= min(1.0, 0.5 / np.linalg.norm(gradient))
                    table, loss = update(episodes, normalize_advantages=normalize, **options)
                    np.testing.assert_allclose(TABLE - table, gradient, atol=1e-6)
                    self.assertAlmostEqual(loss, loss_by_hand(TABLE, episodes, normalize=normalize, **options), places=6)

    def test_the_gradient_is_cut_at_norm_one_half(self):
        episodes = rollout(scale=100.0)
        gradient = gradient_by_hand(TABLE, episodes, normalize=False)
        self.assertGreater(np.linalg.norm(gradient), 5.0)
        table, _ = update(episodes)
        np.testing.assert_allclose(TABLE - table, 0.5 * gradient / np.linalg.norm(gradient), atol=1e-5)

    def test_two_epochs_are_two_updates_in_a_row(self):
        for vine in (False, True):
            episodes = rollout(vine)
            once, _ = update(episodes, lr=0.1)
            twice, _ = update(episodes, table=once, lr=0.1)
            np.testing.assert_allclose(update(episodes, lr=0.1, epochs=2)[0], twice, atol=1e-12)

    def test_every_epoch_uses_each_episode_once_whatever_the_minibatches(self):
        records = [r for ep in rollout() for r in ep]
        for minibatches, steps in ((1, 1), (2, 2), (9, 5)):
            model = Table(TABLE)
            optimizer, seen = torch.optim.SGD(model.parameters(), lr=0.0), []
            evaluate = model.evaluate_actions

            def spy(states, masks, actions):
                seen.append(int(states[0]))
                return evaluate(states, masks, actions)
            with patch.object(model, "evaluate_actions", spy), patch.object(optimizer, "step", wraps=optimizer.step) as step:
                ppo_update_geographic(model, optimizer, [[r] for r in records], minibatches=minibatches)
            self.assertEqual(sorted(seen), [0, 1, 2, 3, 4])
            self.assertEqual(step.call_count, steps)

    def test_epochs_stop_above_one_and_a_half_times_the_target_kl(self):
        diagnostics = {}
        update(rollout(), lr=0.0, diagnostics=diagnostics)
        kl = diagnostics["approx_kl"]
        for factor, epochs in ((1.4, 3), (1.6, 1)):  # KL at 1.4 and 1.6 times the target
            update(rollout(), lr=0.0, epochs=3, target_kl=kl / factor, diagnostics=diagnostics)
            self.assertEqual(diagnostics["epochs_run"], epochs)


class AttachTests(unittest.TestCase):
    def test_samples_go_to_their_decision_with_the_advantage_over_the_other_branches(self):
        records = [{} for _ in range(4)]
        count = attach_vine_samples(records, [
            {"decision": 1, "actions": [3, 0, 3], "log_probs": [-0.1, -2.0, -0.1], "returns": [6.0, 0.0, 6.0]},
            {"decision": 3, "actions": [2, 5], "log_probs": [-1.0, -0.5], "returns": [-1.0, 4.0]}])
        self.assertEqual(count, 5)
        self.assertEqual([i for i, r in enumerate(records) if "vine" in r], [1, 3])
        self.assertEqual(records[1]["vine"]["action"].tolist(), [3, 0, 3])
        np.testing.assert_allclose(records[1]["vine"]["log_prob"], [-0.1, -2.0, -0.1])
        self.assertEqual(records[1]["vine"]["advantage"].tolist(), [3.0, -6.0, 3.0])
        np.testing.assert_allclose(records[3]["vine"]["log_prob"], [-1.0, -0.5])
        self.assertEqual(records[3]["vine"]["advantage"].tolist(), [-5.0, 5.0])


class ForcedGame:
    """Six steps worth 1, 10, 100... each; steps 0, 1, 3 and 5 have a single valid action."""

    def __init__(self, *_, **__):
        self.step = 0

    def reset(self, seed=None):
        return {"time_s": 60.0 * self.step}

    def action_mapper(self):
        return self

    def compute_mask(self, observation):
        return [True, observation["time_s"] in (120.0, 240.0)]

    def to_mask_torch(self, observation, device=None):
        return torch.tensor([self.compute_mask(observation)])

    def step_discrete(self, action):
        self.step += 1
        return self.reset(), 10.0 ** (self.step - 1), self.step == 6, {}

    replay = {"outcomes": defaultdict(float), "aircraft_metrics": defaultdict(float), "affected_area_ha": 0.0}


class ForcedStepTests(unittest.TestCase):
    def test_rewards_of_forced_steps_go_to_the_decision_before_them_or_to_the_first(self):
        import pandion.geographic_ppo as ppo
        one = torch.tensor([1])
        model = SimpleNamespace(get_action=lambda *_, **__: (one, one * -0.5, one * 0.0, one * 0.0))
        tensorizer = SimpleNamespace(to_torch=lambda observation, device=None: (torch.zeros(1, 1),))
        with patch.object(ppo, "team_env", return_value=ForcedGame), patch.object(ppo, "make_input_tensorizer", return_value=tensorizer):
            records, metrics = ppo.rollout_geographic(model, {}, skip_forced=True, gamma=0.5, reward_scale=2.0, normalize_advantages=False)
        self.assertEqual([r["time_s"] for r in records], [120.0, 240.0])
        self.assertEqual([r["reward"] for r in records], [1111.0, 110000.0])
        self.assertEqual([float(r["return"]) for r in records], [2 * (1111.0 + 0.5 * 110000.0), 220000.0])
        self.assertEqual(metrics["total_reward"], 111111.0)


class ImageCacheTests(unittest.TestCase):
    def test_each_turn_of_a_scenario_gets_its_own_turned_image(self):
        import pandion.geographic_ppo as ppo
        image = np.random.default_rng(0).integers(0, 256, (6, 6, 3), dtype=np.uint8)
        scenario = {"activation_id": "EMSR000", "grid": {"rows": 3, "cols": 3, "cell_size_m": 100.0}, "fire": {"horizon_s": 600.0}}
        with (tempfile.TemporaryDirectory() as folder, patch.dict(ppo._IMAGE_CACHE, clear=True),
              patch("pandion.imagery_acquire.load_activation_image", return_value=image)):
            for transform, expected in ((0, image), (4, image[:, ::-1]), (2, image[::-1, ::-1])):
                turned = {**scenario, "augmentation": {"transform": transform}}
                got = ppo.make_input_tensorizer(turned, input_mode="image", imagery_dir=Path(folder)).base_image
                self.assertTrue(np.array_equal(got, expected), transform)


if __name__ == "__main__":
    unittest.main()
