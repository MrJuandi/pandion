"""A turned scenario must be the same world seen from another side: every field that has a place or a direction turns."""
from copy import deepcopy
from math import cos, radians, sin
import unittest

import numpy as np

from pandion.augmentation import NUM_TRANSFORMS, augment_scenario

SIZE, X0, Y0, N = 100.0, 500000.0, 4600000.0, 4


def scenario():
    rng = np.random.default_rng(0)

    def segment(wind, degrees_from):
        return {"start_s": 0.0, "midflame_wind_to_m_s": list(wind), "station_weather": {"wind_from_deg": degrees_from, "air_temperature_c": 30.0}}
    return {"scenario_id": "s", "scenario_hash": "h",
            "grid": {"rows": N, "cols": N, "cell_size_m": SIZE, "origin_utm_easting_m": X0, "origin_utm_northing_m": Y0},
            "fire": {"wind_to_m_s": [3.0, 1.0], "elevation_m": rng.uniform(0, 500, (N, N)).tolist(),
                     **{key: rng.integers(0, 50, (N, N)).tolist() for key in ("fuel_grid", "water_mask", "burn_mask")}},
            "environment": {"forcing": [segment((3.0, 1.0), 251.565051), segment((0.0, -2.0), 0.0)]},
            "aircraft": {"initial_position_utm": [X0 + 300, Y0 + 100], "water_scooping_utm": [X0 - 700, Y0 + 900],
                         "fleet_initial_positions_utm": [[X0 + 300, Y0 + 100], [X0, Y0 + 200]],
                         "water_waypoints": [{"utm_easting_m": X0 - 700, "utm_northing_m": Y0 + 900, "lon_deg": 1.0, "lat_deg": 2.0}]}}


# Where a point (x, y) of the unit square centred on the grid goes, written out for the eight symmetries.
MOVES = [lambda x, y: (x, y), lambda x, y: (-y, x), lambda x, y: (-x, -y), lambda x, y: (y, -x),
         lambda x, y: (-x, y), lambda x, y: (-y, -x), lambda x, y: (x, -y), lambda x, y: (y, x)]


class TurnedScenarioTests(unittest.TestCase):
    def test_every_place_and_direction_moves_together(self):
        base, middle = scenario(), (N - 1) * SIZE / 2
        original = deepcopy(base)
        for t in range(NUM_TRANSFORMS):
            turned, move = augment_scenario(base, t), MOVES[t]

            def place(point):
                x, y = move(point[0] - X0 - middle, point[1] - Y0 - middle)
                return [x + X0 + middle, y + Y0 + middle]
            for key in ("elevation_m", "fuel_grid", "water_mask", "burn_mask"):
                expected = np.zeros((N, N))
                for r in range(N):
                    for c in range(N):
                        x, y = place([X0 + c * SIZE, Y0 + r * SIZE])
                        expected[round((y - Y0) / SIZE), round((x - X0) / SIZE)] = base["fire"][key][r][c]
                self.assertTrue(np.array_equal(turned["fire"][key], expected), (key, t))
            self.assertEqual(tuple(turned["fire"]["wind_to_m_s"]), move(3.0, 1.0))
            for before, after in zip(base["environment"]["forcing"], turned["environment"]["forcing"]):
                self.assertEqual(tuple(after["midflame_wind_to_m_s"]), move(*before["midflame_wind_to_m_s"]))
                speed, degrees_from = np.hypot(*after["midflame_wind_to_m_s"]), radians(after["station_weather"]["wind_from_deg"])
                # The station and the model wind describe the same wind: it blows to the side opposite its origin.
                np.testing.assert_allclose([-speed * sin(degrees_from), -speed * cos(degrees_from)], after["midflame_wind_to_m_s"], atol=1e-5)
            aircraft, moved = base["aircraft"], turned["aircraft"]
            for key in ("initial_position_utm", "water_scooping_utm"):
                self.assertEqual(moved[key], place(aircraft[key]), (key, t))
            self.assertEqual(moved["fleet_initial_positions_utm"], [place(p) for p in aircraft["fleet_initial_positions_utm"]])
            waypoint = moved["water_waypoints"][0]
            self.assertEqual([waypoint["utm_easting_m"], waypoint["utm_northing_m"]], moved["water_scooping_utm"])
        self.assertEqual(base, original)


if __name__ == "__main__":
    unittest.main()
