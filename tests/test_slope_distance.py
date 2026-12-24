"""Slope-distance and visible burning-drop regressions."""

from datetime import datetime, timezone
from math import hypot, sqrt
import unittest
from unittest.mock import patch

try:
    from pyretechnics import fuel_models, surface_fire
except ImportError as exc:
    raise unittest.SkipTest("install requirements-standard.txt") from exc

from pandion import pilot_simulation
from pandion.fire_standard import run_fire_standard
from pandion.geographic_integrated import run_geographic_integrated

CELL_SIZE = 10.0
HORIZON = 1800.0
MOISTURE = dict(pilot_simulation.DEFAULT_MOISTURE)


def plane(slope, engine):
    elevation = [[CELL_SIZE * slope * c for c in range(3)] for _ in range(3)]
    fuel = [[102] * 3 for _ in range(3)]
    mask = [[r == c == 1 for c in range(3)] for r in range(3)]
    grid = {"rows": 3, "cols": 3, "cell_size_m": CELL_SIZE, "cell_area_ha": CELL_SIZE**2 / 10_000}
    if engine == "standard":
        return {
            "schema_version": "standard-fuel-0.1", "scenario_id": "plane", "seed": 1,
            "provenance": "synthetic", "crs": "LOCAL_METERS", **grid, "horizon_s": HORIZON,
            "elevation_m": elevation, "fuel_model": fuel, "ignitions": [[1, 1]],
            "fuel_moisture_fraction": MOISTURE, "midflame_wind_to_m_s": [0.0, 0.0],
        }
    if engine == "pilot":
        return {"scenario_id": "plane", "grid": grid, "fuel_model": fuel, "initial_burn_mask": mask, "elevation_m": elevation}
    scenario = {
        "scenario_id": "plane", "grid": grid,
        "fire": {"fuel_grid": fuel, "burn_mask": mask, "elevation_m": elevation, "horizon_s": HORIZON,
                 "moisture": MOISTURE, "wind_to_m_s": [0.0, 0.0]},
    }
    if engine == "geographic_forcing":
        scenario["environment"] = {
            "schema_version": "nightjar-environment-0.1", "weather_mode": "synthetic_intervals",
            "forcing": [{"start_s": a, "end_s": b, "available_at_s": a, "midflame_wind_to_m_s": [0.0, 0.0], "moisture": MOISTURE}
                        for a, b in ((0.0, 5.0), (5.0, HORIZON))],
        }
    return scenario


def replay(scenario, engine):
    if engine == "standard":
        return run_fire_standard(scenario)
    if engine == "pilot":
        with patch.object(pilot_simulation, "datetime") as clock, patch.object(pilot_simulation.time, "perf_counter", return_value=0.0):
            clock.now.return_value = datetime(2026, 1, 1, tzinfo=timezone.utc)
            return pilot_simulation.simulate_pilot_spread(scenario, HORIZON, (0.0, 0.0), MOISTURE, scenario["elevation_m"])
    return run_geographic_integrated(scenario, "no_intervention")


def max_behavior(slope):
    model = fuel_models.moisturize(fuel_models.get_fuel_model(102), tuple(MOISTURE.values()))
    base = surface_fire.calc_surface_fire_behavior_no_wind_no_slope(model)
    return surface_fire.calc_surface_fire_behavior_max(base, 0.0, 0.0, slope, 270.0)


class SlopeDistanceTests(unittest.TestCase):
    engines = ("standard", "pilot", "geographic", "geographic_forcing")

    def test_horizontal_grid_speed_matches_projected_library_rate(self):
        for engine in self.engines:
            for slope in (0.0, 0.3, 0.6):
                scenario = plane(slope, engine)
                scenario.setdefault("fire", {})["spread_distance"] = "along_slope"
                arrivals = replay(scenario, engine)["arrival_time_s"]
                head = max_behavior(slope)
                for dr, dc in ((0, 1), (0, -1), (1, 0), (1, 1), (1, -1)):
                    with self.subTest(engine=engine, slope=slope, direction=(dr, dc)):
                        distance = hypot(dr, dc)
                        edge_slope = slope * dc / distance
                        factor = sqrt(1 + edge_slope**2)
                        direction = (dc / distance / factor, dr / distance / factor, edge_slope / factor)
                        rate = surface_fire.calc_surface_fire_behavior_in_direction(head, direction)["spread_rate"]
                        expected_s = CELL_SIZE * distance / (rate / 60 / factor)
                        self.assertAlmostEqual(arrivals[1 + dr][1 + dc], expected_s, delta=0.005 if engine == "pilot" else 0.000002)

    def test_flat_replays_match_apart_from_option_and_input_digest(self):
        for engine in self.engines:
            with self.subTest(engine=engine):
                scenario = plane(0.0, engine)
                default = replay(scenario, engine)
                scenario.setdefault("fire", {})["spread_distance"] = "along_slope"
                projected = replay(scenario, engine)
                metadata = projected["parameters"] if engine == "pilot" else projected
                self.assertEqual(metadata.pop("spread_distance"), "along_slope")
                if engine in ("standard", "pilot"):
                    self.assertNotEqual(projected.pop("scenario_sha256"), default.pop("scenario_sha256"))
                self.assertEqual(projected, default)

    def test_invalid_spread_distance_is_rejected(self):
        for engine in self.engines:
            for invalid in ("ground", None):
                with self.subTest(engine=engine, invalid=invalid):
                    scenario = plane(0.3, engine)
                    scenario.setdefault("fire", {})["spread_distance"] = invalid
                    with self.assertRaisesRegex(ValueError, "fire.spread_distance"):
                        replay(scenario, engine)

    def test_burnout_uses_projected_head_rate_and_keeps_residence_time(self):
        slope = 0.6
        scenario = plane(slope, "geographic")
        # A two-cell uphill front; the initial flame outlives its single open edge.
        scenario["grid"].update(rows=1, cols=2)
        scenario["fire"].update(fuel_grid=[[102, 102]], burn_mask=[[True, False]], elevation_m=[[0.0, CELL_SIZE * slope]])
        default = replay(scenario, "geographic")
        scenario["fire"]["spread_distance"] = "along_slope"
        projected = replay(scenario, "geographic")
        head_time = CELL_SIZE * 60 / max_behavior(slope)["max_spread_rate"]
        self.assertAlmostEqual(
            projected["burnout_time_s"][0][0] - default["burnout_time_s"][0][0], head_time * (sqrt(1 + slope**2) - 1), delta=0.00001
        )

    def test_water_delay_and_thermal_intensity_are_unchanged(self):
        scenario = plane(0.6, "geographic")
        scenario["grid"].update(rows=1, cols=2)
        scenario["fire"].update(fuel_grid=[[102, 102]], burn_mask=[[True, False]], elevation_m=[[0.0, 6.0]],
                                wind_to_m_s=[8.0, 0.0])
        scenario["aircraft"] = {"initial_position_utm": [CELL_SIZE, 0.0]}
        delays, brightness = [], []
        for mode in ("horizontal", "along_slope"):
            scenario["fire"]["spread_distance"] = mode
            dry = replay(scenario, "geographic")
            wet = run_geographic_integrated(scenario, "no_intervention", _actions=[{"type": "DROP", "target_m": [CELL_SIZE, 0.0]}])
            self.assertEqual(wet["drops"][0]["treated_cells"], [[0, 1]])
            delays.append(wet["arrival_time_s"][0][1] - dry["arrival_time_s"][0][1])
            brightness.append(dry["decisions"][0]["observation"]["fire"]["cells"][0][0]["thermal_byte"])
        self.assertGreater(delays[0], 0.0)
        self.assertAlmostEqual(*delays, delta=0.000002)
        self.assertEqual(*brightness)


class HeldBurningDropTests(unittest.TestCase):
    def test_drop_on_visibly_burning_cell_with_held_edges_is_recorded(self):
        scenario = plane(0.0, "geographic")
        scenario["grid"].update(rows=1, cols=2)
        scenario["fire"].update(fuel_grid=[[102, 102]], burn_mask=[[True, False]], elevation_m=[[0.0, 0.0]])
        scenario["aircraft"] = {
            "water_scooping_utm": [0.0, 0.0], "initial_position_utm": [CELL_SIZE, 0.0], "refill_service_time_s": 900.0,
        }
        scenario["water_model"] = {"burning_cells": True}
        orders = [{"type": "DROP", "target_m": [CELL_SIZE, 0.0]}, {"type": "RETURN_TO_REFILL"},
                  {"type": "DROP", "target_m": [0.0, 0.0]}]
        default = run_geographic_integrated(scenario, "no_intervention", _actions=orders, _stop_after_steps=3)
        scenario["water_model"]["record_held_burning_drops"] = True
        enabled = run_geographic_integrated(scenario, "no_intervention", _actions=orders, _stop_after_steps=3)
        before = enabled["decisions"][2]["observation"]["fire"]["cells"][0][0]
        after = enabled["pending_observation"]
        self.assertEqual((before["fire_state"], before["visible_state"]), ("burned", "burning"))
        self.assertEqual(after["fire"]["cells"][0][0]["visible_state"], "burning")
        self.assertEqual(after["known_burning_drops"], [[0, 0]])
        self.assertEqual(default["pending_observation"]["known_burning_drops"], [])
        self.assertEqual(enabled["arrival_time_s"], [[0.0, None]])
        self.assertEqual(enabled["drops"], default["drops"])

    def test_record_held_burning_drops_requires_boolean(self):
        scenario = plane(0.0, "geographic")
        scenario["water_model"] = {"record_held_burning_drops": "false"}
        with self.assertRaisesRegex(ValueError, "water_model.record_held_burning_drops"):
            replay(scenario, "geographic")
