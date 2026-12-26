"""The learned maps with small random weights, computed again one cell and one edge at a time."""
from math import exp, hypot
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pandion.environment import MOISTURE_KEYS
from pandion.learned_burn import NUM_CHANNELS, burn_channels, burn_outputs, arrival_curves, load_net, reached_before
from pandion.learned_hold import FEATURES, risk_before_and_after
from pandion.learned_spread import cached_head_speed, learned_head_speed
from pandion.model import HAS_TORCH
from tests.test_learning_inputs import BRIGHT, COLS, MOISTURE, ROWS, height, scene


def silu(x):
    return x * (1 + np.tanh(x / 2)) / 2


def layers(weights, x):
    """Three dense layers with SiLU between them."""
    for w, b in weights[:2]:
        x = silu(w @ x + b)
    w, b = weights[2]
    return float((w @ x + b)[0])


def random_layers(rng, inputs, width=5):
    return [(rng.normal(size=(n, m)) * 0.5, rng.normal(size=n) * 0.5) for n, m in ((width, inputs), (width, width), (1, width))]


class Folder(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder, self.rng = Path(temporary.name), np.random.default_rng(0)


class HoldTests(Folder):
    def test_risk_with_the_drops_there_and_with_one_more(self):
        n = len(FEATURES)
        weights, mu, sd = random_layers(self.rng, n), self.rng.normal(size=n), self.rng.uniform(0.5, 2.0, n)
        np.savez(self.folder / "hold.npz", mu=mu, sd=sd, **{f"{i}/{k}": v for i, layer in enumerate(weights) for k, v in zip("wb", layer)})
        rows = self.rng.normal(size=(4, n)).astype(np.float32)
        rows[:, FEATURES.index("drops")] = [0, 1 / 3, 2 / 3, 1]

        def risk(row, drops):
            row = row.astype(float)
            row[FEATURES.index("drops")] = drops / 3
            return 1 / (1 + exp(-layers(weights, (row - mu) / sd)))
        before, after = risk_before_and_after(rows, self.folder / "hold.npz")
        np.testing.assert_allclose(before, [risk(row, d) for row, d in zip(rows, (0, 1, 2, 3))], rtol=1e-4)
        np.testing.assert_allclose(after, [risk(row, d) for row, d in zip(rows, (1, 2, 3, 3))], rtol=1e-4)
        self.assertGreater(np.abs(before - after)[:3].min(), 1e-4)


class BurnTests(Folder):
    def test_channels_of_the_observed_grid(self):
        x = burn_channels(scene(), 3600.0)
        self.assertEqual({tuple(c) for c in np.argwhere(x[0])}, set(BRIGHT) | {(1, 1)})
        self.assertEqual({tuple(c) for c in np.argwhere(x[1])}, set(BRIGHT))
        expected = {(2, 2, 3): 90 / 255, (3, 2, 3): 360 / 3600, (3, 1, 1): 720 / 3600, (4, 2, 4): 2 / 3, (4, 3, 2): 1 / 3, (5, 2, 4): 140 / 300,
                    (6, 2, 4): 0.4, (7, 2, 4): 0.3, (15, 0, 0): 0.3, (16, 0, 0): -0.4, (23, 0, 0): 0.75, (24, 0, 6): 0, (24, 0, 5): 1,
                    (8, 0, 6): 1, (9, 0, 0): 1, (10, 2, 4): 1, (11, 3, 3): 1, (13, 1, 1): 1,
                    **{(17 + k, 0, 0): MOISTURE[key] for k, key in enumerate(MOISTURE_KEYS)}}
        for index, value in expected.items():
            self.assertAlmostEqual(float(x[index]), value, places=5, msg=str(index))
        np.testing.assert_array_equal(x[8:15].sum(0), 1)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_the_network_gives_the_chance_of_burning(self):
        shapes = {"inp.weight": (32, NUM_CHANNELS, 3, 3), "inp.bias": (32,), "out.weight": (3, 32, 1, 1), "out.bias": (3,)}
        for i in range(7):
            for j in (0, 2):
                shapes[f"blocks.{i}.{j}.weight"], shapes[f"blocks.{i}.{j}.bias"] = (32, 32, 3, 3), (32,)
        net = {name: (self.rng.normal(size=shape) * 0.08).astype(np.float32) for name, shape in shapes.items()}
        mu, sd = self.rng.normal(size=NUM_CHANNELS).astype(np.float32), self.rng.uniform(0.5, 2.0, NUM_CHANNELS).astype(np.float32)
        path = self.folder / "burn.npz"
        np.savez(path, mu=mu, sd=sd, minutes=np.array([5, 10, 1e9], np.float32), **{f"net/{k}": v for k, v in net.items()})

        def conv(name, x, step=1):
            out = np.zeros((32, ROWS, COLS))
            for r in range(ROWS):
                for c in range(COLS):
                    for i in range(3):
                        for j in range(3):
                            a, b = r + (i - 1) * step, c + (j - 1) * step
                            if 0 <= a < ROWS and 0 <= b < COLS:
                                out[:, r, c] += net[f"{name}.weight"][:, :, i, j] @ x[:, a, b]
            return out + net[f"{name}.bias"][:, None, None]
        channels = burn_channels(scene(), 3600.0)
        h = silu(conv("inp", (channels - mu[:, None, None]) / sd[:, None, None]))
        for i, step in enumerate((1, 2, 4, 8, 4, 2, 1)):
            h = silu(h + conv(f"blocks.{i}.2", silu(conv(f"blocks.{i}.0", h, step)), step))
        logits = np.einsum("kc,crw->krw", net["out.weight"][:, :, 0, 0], h) + net["out.bias"][:, None, None]
        expected = 1 / (1 + np.exp(-logits))
        expected[:, channels[0] > 0], expected[:, 0, 6] = 1.0, 0.0
        for k in (1, 2):  # reached within more minutes is never less likely
            expected[k] = np.maximum(expected[k], expected[k - 1])
        load_net.cache_clear()
        self.addCleanup(load_net.cache_clear)
        probs, minutes = burn_outputs(scene(), 3600.0, path)
        self.assertGreater(float(np.ptp(expected[0][channels[0] == 0])), 0.01)
        np.testing.assert_allclose(probs, expected, atol=1e-4)
        self.assertEqual(minutes[:2].tolist(), [5.0, 10.0])

    def test_chance_before_a_time_is_read_between_the_outputs(self):
        probs = np.zeros((3, 2, 4))
        probs[:, 1, 0], probs[:, 0, 1] = (0.2, 0.6, 0.9), 1.0
        for minutes, value in ((0.0, 0.0), (2.0, 0.1), (4.0, 0.2), (7.0, 0.4), (10.0, 0.6), (50.0, 0.6)):
            self.assertAlmostEqual(reached_before(arrival_curves(probs, np.array([4.0, 10.0, 1e9])), 1, 0, minutes), value)


class SpreadTests(Folder):
    CODES = (0, 102, 122, 145, 183)

    def weights(self, name="spread.npz", networks=2):
        index = np.zeros(300, int)
        index[list(self.CODES)] = range(5)
        nets = [(self.rng.normal(size=(5, 3)), random_layers(self.rng, 3 + 3 + 11 + 6)) for _ in range(networks)]
        np.savez(self.folder / name, **{f"{i}/{k}": v for i, (emb, dense) in enumerate(nets) for k, v in (
            ("idx", index), ("emb", emb), *((f"{letter}{j}", value) for j, layer in enumerate(dense) for letter, value in zip("wb", layer)))})
        return self.folder / name, nets

    def test_speed_is_the_fastest_edge_leaving_each_cell(self):
        path, nets = self.weights()
        observation = scene()
        observation["fuel_model"][2][1] = "0"  # bare ground inside the map closes corners and gets no fire
        fuel = [[int(v) for v in row] for row in observation["fuel_model"]]
        moisture = [(MOISTURE[k] - 0.3) * 3 for k in MOISTURE_KEYS]

        def slope(r, c):
            west, east, south, north = max(c - 1, 0), min(c + 1, COLS - 1), max(r - 1, 0), min(r + 1, ROWS - 1)
            return (height(r, east) - height(r, west)) / ((east - west) * 100), (height(north, c) - height(south, c)) / ((north - south) * 100)

        def edge(r, c, dr, dc):
            length = hypot(dr, dc)
            ahead = np.array([dc, dr]) / length  # east, north
            left = np.array([-ahead[1], ahead[0]])
            wind = np.array([3.0, -4.0])
            along, side = wind @ ahead, 1.0 if wind @ left >= 0 else -1.0
            features = [along / 3, abs(wind @ left) / 3, 5 / 3]
            for place in ((r, c), (r + dr, c + dc)):
                features += [slope(*place) @ ahead * 3, slope(*place) @ left * side * 3]
            diagonal = dr != 0 and dc != 0
            is_open = not diagonal or (fuel[r + dr][c] > 0 and fuel[r][c + dc] > 0)
            features += [diagonal, is_open, along ** 2 / 9 if along > 0 else 0, 0]
            codes = [self.CODES.index(fuel[r][c]), self.CODES.index(fuel[r + dr][c + dc])]
            logs = [layers(dense, np.concatenate([emb[codes[0]], emb[codes[1]], features, moisture])) for emb, dense in nets]
            return exp(sum(logs) / 2)
        expected = np.zeros((ROWS, COLS))
        for r in range(ROWS):
            for c in range(COLS):
                expected[r, c] = max((edge(r, c, dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr or dc)
                                      and 0 <= r + dr < ROWS and 0 <= c + dc < COLS and fuel[r][c] and fuel[r + dr][c + dc]), default=0.0)
        self.assertGreater(len(set(expected.ravel().round(4))), 10)
        np.testing.assert_allclose(learned_head_speed(observation, path), expected, rtol=1e-4)

    def test_the_cache_tells_apart_everything_the_speed_depends_on(self):
        path, _ = self.weights()
        other, _ = self.weights("other.npz")
        base = scene()
        steeper = [[2 * v for v in row] for row in base["elevation_m"]]
        fuel = [["102"] * COLS for _ in range(ROWS)]
        cases = ((base, path), (scene(midflame_wind_to_m_s=[1.0, 0.0]), path), (scene(fuel_moisture={**MOISTURE, "dead_1h": 0.2}), path),
                 (scene(elevation_m=steeper), path), (scene(fuel_model=fuel), path), (base, other))
        speeds = [cached_head_speed(observation, weights) for observation, weights in cases]
        for (observation, weights), speed in zip(cases, speeds):
            np.testing.assert_allclose(speed, learned_head_speed(observation, weights), rtol=1e-6)
        self.assertEqual(len({speed.tobytes() for speed in speeds}), len(cases))


if __name__ == "__main__":
    unittest.main()
