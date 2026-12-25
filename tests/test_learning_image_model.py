"""The network computed again from its saved weights, layer by layer, in NumPy.

The published weights only mean something with the exact order of channels, pooled values and head inputs they were trained
with, and a swap of two parts of the same size would load without an error."""
import unittest

import numpy as np

from pandion.model import HAS_TORCH

if not HAS_TORCH:
    raise unittest.SkipTest("PyTorch not installed")

import torch

from pandion.image_model import ImageActorCritic

ROWS, COLS, PX, CELLS, VECTOR, FEATURES, WIDTH = 3, 4, 2, 7, 5, 6, 8
KEEP = 9  # targets of the frontier mode


def leaky(x):
    return np.where(x > 0, x, 0.01 * x)


def linear(w, name, x):
    return x @ w[f"{name}.weight"].T + w[f"{name}.bias"]


def conv(w, name, x, stride=1):
    kernel, bias = w[f"{name}.weight"], w[f"{name}.bias"]
    k = kernel.shape[-1]
    if stride == 1 and k == 3:
        x = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    rows, cols = (x.shape[1] - k) // stride + 1, (x.shape[2] - k) // stride + 1
    return np.array([[[(kernel[o] * x[:, stride * r:stride * r + k, stride * c:stride * c + k]).sum() + bias[o] for c in range(cols)]
                      for r in range(rows)] for o in range(kernel.shape[0])])


def lstm(w, x, h, c):
    gates = x @ w["lstm.weight_ih"].T + w["lstm.bias_ih"] + h @ w["lstm.weight_hh"].T + w["lstm.bias_hh"]
    enter, forget, new, out = np.split(gates, 4)
    c = c / (1 + np.exp(-forget)) + np.tanh(new) / (1 + np.exp(-enter))
    return np.tanh(c) / (1 + np.exp(-out)), c


def by_hand(model, episode):
    """Logits and values of an episode [T, ...], one step and one action at a time."""
    w = {k: v.numpy().astype(np.float64) for k, v in model.state_dict().items()}
    h, c, logits, values = np.zeros(model.lstm_hidden_dim), np.zeros(model.lstm_hidden_dim), [], []
    for rgb, cells, vector, actions in zip(*(np.asarray(x) for x in episode)):
        x = rgb / 255.0
        for layer in (0, 2):
            x = leaky(conv(w, f"rgb_encoder.{layer}", x))
        x = leaky(conv(w, "rgb_encoder.4", x, stride=PX))
        condition = leaky(linear(w, "vector_mlp.2", leaky(linear(w, "vector_mlp.0", vector))))
        x = leaky(conv(w, "stem", np.concatenate([x, cells])))
        for i in range(len(model.blocks)):
            scale, shift = np.split(linear(w, f"blocks.{i}.film", condition), 2)
            y = conv(w, f"blocks.{i}.conv2", leaky(conv(w, f"blocks.{i}.conv1", x)))
            x = leaky(x + y * (1 + scale[:, None, None]) + shift[:, None, None])
        latent = leaky(linear(w, "fusion.0", np.concatenate([x.mean((1, 2)), x.max((1, 2)), condition])))
        h, c = lstm(w, latent, h, c)
        step = list(linear(w, "global_actor_head", h))
        if model.action_mode == "parametric":
            for mask in cells[-4:]:
                area = mask.sum()
                pooled, raw = ((mask * maps).sum((1, 2)) / max(area, 1) for maps in (x, cells))
                slot = np.concatenate([pooled, h, [float(area > 0)], raw, [area / 100]])
                step += list(linear(w, "slot_actor_head.2", leaky(linear(w, "slot_actor_head.0", slot))))
        for i, (cell, *features) in enumerate(actions):
            term = 0.0
            if features[0]:
                inputs = np.concatenate([x[:, int(cell) // COLS, int(cell) % COLS], features, h])
                term = linear(w, "target_actor_head.2", leaky(linear(w, "target_actor_head.0", inputs)))[0] + linear(w, "target_skip", np.array(features))[0]
            if model.action_mode == "parametric":
                step[2 + i] += term
            else:
                step.append(term)
        logits.append(step)
        values.append(linear(w, "critic_head", h)[0])
    return np.array(logits), np.array(values)


class ByHandTests(unittest.TestCase):
    def build(self, mode, steps=3):
        torch.manual_seed(0)
        model = ImageActorCritic(cell_channels=CELLS, vector_dim=VECTOR, px_per_cell=PX, grid_rows=ROWS, grid_cols=COLS, action_mode=mode,
                                 width=WIDTH, num_blocks=2, hidden_dim=10, lstm_hidden_dim=12, slot_raw_features=mode == "parametric",
                                 action_feature_dim=FEATURES, action_skip=True, frontier_ceiling=KEEP).eval()
        rng = np.random.default_rng(0)
        with torch.no_grad():
            for parameter in model.parameters():  # layers that start at zero would hide what they read
                parameter.copy_(torch.from_numpy(rng.normal(0, 0.25, tuple(parameter.shape)).astype(np.float32)))
        cells = rng.normal(size=(steps, CELLS, ROWS, COLS)).astype(np.float32)
        cells[:, -4:] = 0
        cells[:, -4, 0, 1:4] = cells[:, -3, 2, 1] = 1  # two fronts, of three cells and one
        targets = model.action_dim - 2
        actions = np.concatenate([rng.integers(0, ROWS * COLS, (steps, targets, 1)), rng.normal(size=(steps, targets, FEATURES))], -1).astype(np.float32)
        valid = rng.random((steps, targets)) < 0.6
        actions[..., 1] = valid
        rgb = rng.integers(0, 256, (steps, 3, ROWS * PX, COLS * PX), dtype=np.uint8)
        inputs = (rgb, cells, rng.normal(size=(steps, VECTOR)).astype(np.float32), actions)
        mask = torch.from_numpy(np.concatenate([np.ones((steps, 2), bool), valid], 1))
        return model, tuple(map(torch.from_numpy, inputs)), mask

    def test_an_episode_gives_the_same_logits_and_values(self):
        for mode in ("frontier", "parametric"):
            with self.subTest(mode), torch.no_grad():
                model, inputs, mask = self.build(mode)
                logits, values = by_hand(model, inputs)
                state = None
                for t in range(len(logits)):
                    got, value, state = model(*(x[t:t + 1] for x in inputs), state=state)
                    np.testing.assert_allclose(got[0], logits[t], atol=1e-4)
                    self.assertAlmostEqual(float(value), values[t], places=4)
                # The training pass sees the episode at once and only the valid actions.
                logits[~mask.numpy()] = -np.inf
                probabilities = np.exp(logits - logits.max(1, keepdims=True))
                probabilities /= probabilities.sum(1, keepdims=True)
                log_probs, entropy, all_values = model.evaluate_log_probs(*inputs, mask)
                np.testing.assert_allclose(log_probs.exp(), probabilities, atol=1e-4)
                np.testing.assert_allclose(entropy, [-(p[p > 0] * np.log(p[p > 0])).sum() for p in probabilities], atol=1e-3)
                np.testing.assert_allclose(all_values, values, atol=1e-4)

    def test_forbidden_actions_are_never_taken_however_high_they_score(self):
        model, inputs, _ = self.build("frontier", steps=1)
        with torch.no_grad():
            model.global_actor_head.bias.copy_(torch.tensor([-30.0, 40.0]))
            mask = torch.zeros(1, model.action_dim, dtype=torch.bool)
            mask[0, 0] = True
            for deterministic in (True, False):
                action, log_prob, *_ = model.get_action(*inputs, mask, deterministic=deterministic)
                self.assertEqual((int(action), float(log_prob)), (0, 0.0))


if __name__ == "__main__":
    unittest.main()
