"""Tests for D4 geometric augmentation of geographic scenarios (D-65)."""

import unittest

import numpy as np

from pandion.augmentation import (
    NUM_TRANSFORMS,
    augment_image,
    augment_scenario,
    transform_cell,
    transform_grid,
    transform_point,
    transform_vector,
    turn_observation,
)
from pandion.geographic_family import build_synthetic_cems_fixture, canonical_hash, generate_geographic_scenario
from pandion.geographic_integrated import geographic_episode, run_geographic_integrated
from pandion.policies import choose_order


def scenario():
    fixture = build_synthetic_cems_fixture("EMSR578", utm_zone=31, rows=30, cols=30)
    return generate_geographic_scenario(fixture, index=0, split="development",
                                        window_rows=20, window_cols=20, horizon_s=1200.0)


def arrivals(replay):
    return np.array([[np.nan if v is None else v for v in row] for row in replay["arrival_time_s"]], float)


def difference(a, b, where=""):
    """First place where two observations differ; positions to 0.1 m, brightness to one level."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return f"{where}: {sorted(a.keys() ^ b.keys())}"
        return next((found for key in a if (found := difference(a[key], b[key], f"{where}/{key}"))), "")
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return f"{where}: {len(a)} and {len(b)} items"
        return next((found for i, (x, y) in enumerate(zip(a, b)) if (found := difference(x, y, f"{where}/{i}"))), "")
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return "" if abs(a - b) < (1.01 if where.endswith("thermal_byte") else 0.1) else f"{where}: {a} and {b}"
    return "" if a == b else f"{where}: {a} and {b}"


class AugmentationTests(unittest.TestCase):
    def test_quarter_turn_is_counter_clockwise_and_group_closes(self):
        grid = np.zeros((5, 5), int)
        grid[2, 4] = 1  # east edge (row 0 = south)
        self.assertEqual(tuple(np.argwhere(transform_grid(grid, 1))[0]), (4, 2))  # north edge
        self.assertEqual(transform_vector((1.0, 0.0), 1), (0.0, 1.0))
        values = np.arange(25).reshape(5, 5)
        for t in range(NUM_TRANSFORMS):
            seen = {transform_grid(values, t).tobytes() for t in range(NUM_TRANSFORMS)}
        self.assertEqual(len(seen), NUM_TRANSFORMS)  # eight distinct symmetries

    def test_points_and_grids_transform_consistently(self):
        values = np.arange(16).reshape(4, 4)
        for t in range(NUM_TRANSFORMS):
            moved = transform_grid(values, t)
            for r in range(4):
                for c in range(4):
                    # Simulator convention: cell (r, c) at (c, r) * size, points map by rounding.
                    x, y = transform_point(c * 100.0, r * 100.0, t, 300, 300)
                    self.assertEqual(moved[int(round(y / 100)), int(round(x / 100))], values[r, c])

    def test_simulated_fire_is_equivariant(self):
        base = scenario()
        reference = run_geographic_integrated(base, "no_intervention")
        for t in range(NUM_TRANSFORMS):
            replay = run_geographic_integrated(augment_scenario(base, t), "no_intervention")
            self.assertEqual(replay["outcomes"]["final_burned_ha"], reference["outcomes"]["final_burned_ha"])
            expected = transform_grid(arrivals(reference), t)
            got = arrivals(replay)
            np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
            self.assertLess(np.nanmax(np.abs(got - expected)), 0.05)

    def test_what_the_scenario_leaves_out_turns_too(self):
        """The simulator fills in the wind, the start and the refill place; ``initial_burn_mask`` is another name of ``burn_mask``."""
        base = scenario()
        base["fire"]["initial_burn_mask"] = base["fire"].pop("burn_mask")
        del base["fire"]["wind_to_m_s"]
        base["fire"].update(horizon_s=3600.0, fuel_grid=[[102 + 43 * (col > row) for col in range(20)] for row in range(20)])
        for left_out in (("initial_position_utm",), ("water_scooping_utm",), ("water_waypoints",)):  # one more each time
            for key in left_out:
                base["aircraft"].pop(key, None)
            seen = next(geographic_episode(base, "heuristic"))[0]
            burned = arrivals(run_geographic_integrated(base, "no_intervention"))
            self.assertGreater(np.isfinite(burned).sum(), (burned == 0).sum())
            for t in range(1, NUM_TRANSFORMS):
                with self.subTest(left_out=left_out, turn=t):
                    copy = augment_scenario(base, t)
                    self.assertEqual(difference(next(geographic_episode(copy, "heuristic"))[0], turn_observation(seen, t)), "")
                    np.testing.assert_allclose(arrivals(run_geographic_integrated(copy, "no_intervention")), transform_grid(burned, t), atol=0.05)

    def test_empty_heights_and_a_refill_point_without_coordinates_turn(self):
        """The simulator takes the first as flat ground and the second as the corner of the map."""
        base = scenario()
        base["fire"]["elevation_m"] = None
        base["aircraft"].pop("water_scooping_utm", None)
        base["aircraft"]["water_waypoints"] = [{"id": "lake"}]
        seen = next(geographic_episode(base, "heuristic"))[0]
        for t in range(1, NUM_TRANSFORMS):
            with self.subTest(turn=t):
                self.assertEqual(difference(next(geographic_episode(augment_scenario(base, t), "heuristic"))[0], turn_observation(seen, t)), "")

    def test_turned_observation_is_the_one_of_the_turned_scenario(self):
        """Along a whole flight of two aircraft that also drop on burning cells."""
        base = scenario()
        base["aircraft"]["fleet_size"] = 2
        base["water_model"] = {"burning_cells": True, "max_stacked_drops": None}
        base["fire"]["elevation_m"] = [[300.0 + 7.0 * r + 2.0 * c + r * c % 5 for c in range(20)] for r in range(20)]
        width, height = 1900.0, 1900.0  # between the centres of the first and last cells
        for t in range(NUM_TRANSFORMS):
            flight, turned = geographic_episode(base, "test"), geographic_episode(augment_scenario(base, t), "test")
            seen, expected, decisions = next(flight)[0], next(turned)[0], 0
            try:
                while True:
                    self.assertEqual("", difference(turn_observation(seen, t), expected))
                    order = choose_order("blind_hold_aware_heuristic", seen)
                    moved = dict(order)
                    if order["type"] == "DROP":
                        moved["target_m"] = [float(round(v)) for v in transform_point(*order["target_m"], t, width, height)]
                    decisions += 1
                    try:
                        seen = flight.send(order)[0]
                    except StopIteration as end:
                        area = end.value["affected_area_ha"]
                        with self.assertRaises(StopIteration) as other:
                            turned.send(moved)
                        self.assertEqual(area, other.exception.value["affected_area_ha"])
                        break
                    expected = turned.send(moved)[0]
            finally:
                flight.close(), turned.close()
            self.assertGreater(decisions, 5)
            self.assertTrue(seen["known_burning_drops"] or seen["known_treated_cells"])

    def test_delayed_pictures_cover_the_turned_cells(self):
        base = scenario()
        corner = [[r, c] for r in range(12) for c in range(14)]
        base["observation_schedule"] = [
            {"source_id": "corner", "observed_at_s": 0.0, "available_at_s": 60.0, "coverage_cells": corner},
            {"source_id": "all", "observed_at_s": 300.0, "available_at_s": 600.0, "coverage": "all"}]
        for t in range(NUM_TRANSFORMS):
            flight, turned = (geographic_episode(s, "test", observation_mode="scheduled") for s in (base, augment_scenario(base, t)))
            seen, expected = next(flight)[0], next(turned)[0]
            for _ in range(12):
                there = [[cell and cell["source_id"] for cell in row] for row in seen["fire"]["cells"]]
                self.assertEqual(transform_grid(np.array(there, object), t).tolist(),
                                 [[cell and cell["source_id"] for cell in row] for row in expected["fire"]["cells"]])
                seen, expected = flight.send({"type": "HOLD"})[0], turned.send({"type": "HOLD"})[0]
            flight.close(), turned.close()
            self.assertGreater(sum(cell is not None for row in there for cell in row), 0)

    def test_cells_turn_with_the_grid(self):
        values = np.arange(12).reshape(3, 4)
        for t in (0, 2, 4, 6):  # the grid is not square
            for r in range(3):
                for c in range(4):
                    self.assertEqual(values[r, c], transform_grid(values, t)[transform_cell(r, c, t, 3, 4)])

    def test_augmented_scenario_is_marked_and_identity_is_unchanged(self):
        base = scenario()
        self.assertIs(augment_scenario(base, 0), base)
        moved = augment_scenario(base, 5)
        self.assertEqual(moved["augmentation"], {"transform": 5})
        self.assertIn("augmentation", moved["provenance"])
        self.assertEqual(moved["provenance"]["augmentation"]["source_scenario_hash"], base["scenario_hash"])
        self.assertEqual(moved["scenario_hash"],
                         canonical_hash({k: v for k, v in moved.items() if k != "scenario_hash"}))
        self.assertNotEqual(moved["aircraft"]["initial_position_utm"], base["aircraft"]["initial_position_utm"])
        self.assertEqual(sum(map(sum, moved["fire"]["burn_mask"])), sum(map(sum, base["fire"]["burn_mask"])))

    def test_aircraft_and_water_stay_on_their_transformed_cells(self):
        base = scenario()
        size = float(base["grid"]["cell_size_m"])
        x0, y0 = float(base["grid"]["origin_utm_easting_m"]), float(base["grid"]["origin_utm_northing_m"])
        rows, cols = int(base["grid"]["rows"]), int(base["grid"]["cols"])

        def cell(point):
            return int(round((point[1] - y0) / size)), int(round((point[0] - x0) / size))

        for t in range(NUM_TRANSFORMS):
            moved = augment_scenario(base, t)
            for key in ("initial_position_utm", "water_scooping_utm"):
                if key not in base["aircraft"]:
                    continue
                r, c = cell(base["aircraft"][key])
                if not (0 <= r < rows and 0 <= c < cols):
                    continue  # outside the window: no cell to compare
                marker = np.zeros((rows, cols), int)
                marker[r, c] = 1
                expected = tuple(np.argwhere(transform_grid(marker, t))[0])
                self.assertEqual(cell(moved["aircraft"][key]), expected, (key, t))

    def test_image_follows_the_grid(self):
        image = np.zeros((8, 8, 3), np.uint8)
        image[0:2, 6:8] = 255  # south-east cell at 2 px per cell
        moved = augment_image(image, 1)  # quarter turn: south-east -> north-east
        self.assertTrue((moved[6:8, 6:8] == 255).all())
        self.assertEqual(int(moved.sum()), int(image.sum()))


if __name__ == "__main__":
    unittest.main()
