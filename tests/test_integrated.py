import copy
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
import unittest

from pandion.fire_rothermel import run_fire_rothermel
from pandion.integrated import run_integrated
from pandion.integrated_benchmark import compare_policies
from pandion.aircraft import CAPACITY_L
from pandion.fire import NEIGHBORS
from pandion.rothermel import FM1_MOISTURE_EXTINCTION, fm1_directional_rate


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "synthetic_integrated.json"


class IntegratedEpisodeTests(unittest.TestCase):
    def setUp(self):
        self.scenario = json.loads(EXAMPLE.read_text())

    def test_no_intervention_reproduces_fire_solver(self):
        replay = run_integrated(self.scenario, "no_intervention")
        fire = run_fire_rothermel(self.scenario["fire"])
        within_horizon = [[value if value is not None and value <= self.scenario["fire"]["horizon_s"] else None
                           for value in row] for row in fire["arrival_time_s"]]
        self.assertEqual(replay["arrival_time_s"], within_horizon)
        self.assertEqual(replay["affected_area_ha"], fire["affected_area_ha"])
        self.assertEqual(replay["drops"], [])
        # Full replay from before the diagonal fix.
        self.assertEqual(sha256(json.dumps(replay, sort_keys=True).encode()).hexdigest(),
                         "6a45b720a12c2819120f9276f92889f4a3553a5a3636cab3800a00c4372dc95a")

    def test_water_closes_a_queued_diagonal_but_leaves_the_detour(self):
        self.scenario["fire"].update(
            rows=2, cols=2, cell_size_m=50, horizon_s=6000,
            fuel_model=[["FM1", "FM1"], ["FM1", "FM1"]],
            elevation_m=[[0, 0], [0, 0]], ignitions=[[0, 0]],
            dead_fuel_moisture_fraction=[[0.06, 0.06], [0.06, 0.06]],
            midflame_wind_to_m_s=[0, 0],
        )
        self.scenario["aircraft"].update(horizon_s=6000, decision_interval_s=6000)
        self.scenario["aircraft"]["aircraft"]["initial_position_m"] = [50.0, 0.0]
        self.scenario["water_effect"]["radius_m"] = 0.0
        self.scenario["observation_schedule"] = []
        dry = run_integrated(self.scenario, "no_intervention")
        wet = run_integrated(self.scenario, "no_intervention", _actions=[{"type": "DROP", "target_m": [50.0, 0.0]}])
        self.assertEqual(wet["water_barrier_cells"], [[0, 1]])
        self.assertEqual(dry["arrival_time_s"][1][1], 3022.900078)
        self.assertEqual(wet["arrival_time_s"][1][1], 4275.026287)

    def test_reached_cells_have_legal_predecessors_at_arrival(self):
        fire = self.scenario["fire"]
        rows, cols, cell = fire["rows"], fire["cols"], fire["cell_size_m"]
        elevation, moisture = fire["elevation_m"], fire["dead_fuel_moisture_fraction"]
        wind = fire["midflame_wind_to_m_s"]

        def rate(r, c, dr, dc):
            west, east = max(c - 1, 0), min(c + 1, cols - 1)
            south, north = max(r - 1, 0), min(r + 1, rows - 1)
            gx = (elevation[r][east] - elevation[r][west]) / ((east - west) * cell)
            gy = (elevation[north][c] - elevation[south][c]) / ((north - south) * cell)
            return fm1_directional_rate(moisture[r][c], wind, (gx, gy), (dc, dr))

        for policy, seed in [("heuristic", None)] + [("random_valid", seed) for seed in range(10)]:
            with self.subTest(policy=policy, seed=seed):
                replay = run_integrated(self.scenario, policy, policy_seed=seed)
                arrivals = replay["arrival_time_s"]
                blocked_at = {tuple(p): d["time_s"] for d in replay["drops"] for p in d["newly_blocked_cells"]}

                def open_at(r, c, time):
                    # Fire is advanced before drops at equal times. Replay times are rounded.
                    return (fire["fuel_model"][r][c] == "FM1" and moisture[r][c] < FM1_MOISTURE_EXTINCTION
                            and blocked_at.get((r, c), float("inf")) >= time - 2e-6)

                unsupported = []
                for r, line in enumerate(arrivals):
                    for c, end in enumerate(line):
                        if end is None or [r, c] in fire["ignitions"]:
                            continue
                        for dr, dc in NEIGHBORS:
                            sr, sc = r - dr, c - dc
                            if not (0 <= sr < rows and 0 <= sc < cols):
                                continue
                            start = arrivals[sr][sc]
                            if start is None or start >= end or not open_at(r, c, end):
                                continue
                            if dr and dc and not (open_at(sr, c, end) and open_at(r, sc, end)):
                                continue
                            distance = hypot(dr, dc) * cell
                            travel = distance / 2 * (1 / rate(sr, sc, dr, dc) + 1 / rate(r, c, dr, dc))
                            if abs(start + travel - end) < 2e-6:
                                break
                        else:
                            unsupported.append((r, c, end))
                self.assertEqual(unsupported, [])

    def test_water_blocks_only_future_unburned_cells(self):
        baseline = run_integrated(self.scenario, "no_intervention")
        intervention = run_integrated(self.scenario, "heuristic")
        self.assertGreater(len(intervention["drops"]), 0)
        self.assertLess(intervention["affected_area_ha"], baseline["affected_area_ha"])
        self.assertEqual(intervention["arrival_time_s"][5][5], 0)
        self.assertEqual(intervention["aircraft_metrics"]["water_dropped_l"], len(intervention["drops"]) * CAPACITY_L)
        self.assertEqual(intervention["aircraft_metrics"]["rejected_orders"], 0)
        for drop in intervention["drops"]:
            for r, c in drop["newly_blocked_cells"]:
                self.assertIsNone(intervention["arrival_time_s"][r][c])
        self.assertEqual(intervention, run_integrated(copy.deepcopy(self.scenario), "heuristic"))

    def test_delayed_report_prevents_early_drop(self):
        self.scenario["observation_schedule"] = [{
            "source_id": "delayed", "observed_at_s": 0, "available_at_s": 120,
            "coverage_cells": [[r, c] for r in range(11) for c in range(11)],
        }]
        replay = run_integrated(self.scenario, "heuristic")
        self.assertEqual([decision["order"]["type"] for decision in replay["decisions"][:2]], ["HOLD", "HOLD"])
        self.assertTrue(all(cell is None for row in replay["decisions"][0]["observation"]["fire"]["cells"] for cell in row))

    def test_invalid_effect_and_changed_seed_rejected(self):
        self.scenario["water_effect"]["radius_m"] = -1
        with self.assertRaises(ValueError):
            run_integrated(self.scenario, "heuristic")
        self.scenario["water_effect"]["radius_m"] = 55
        self.scenario["aircraft"]["seed"] = 43
        with self.assertRaises(ValueError):
            run_integrated(self.scenario, "heuristic")

    def test_comparison_uses_identical_scenario_and_fixed_random_seeds(self):
        result = compare_policies(self.scenario, (1, 2, 3))
        self.assertEqual([run["policy_seed"] for run in result["random_valid"]["runs"]], [1, 2, 3])
        self.assertEqual(result, compare_policies(copy.deepcopy(self.scenario), (1, 2, 3)))
        self.assertEqual(result["no_intervention"]["drops"], 0)

    def test_documented_synthetic_comparison(self):
        result = compare_policies(self.scenario)
        self.assertEqual(result["no_intervention"]["affected_area_ha"], 2.0)
        self.assertEqual(result["heuristic"]["affected_area_ha"], 0.25)
        self.assertEqual(result["random_valid"]["mean_affected_area_ha"], 1.05)


if __name__ == "__main__":
    unittest.main()
