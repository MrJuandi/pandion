"""Exploratory surface-fire propagation and satellite spatial diagnostics for EMSR578 AOI01.

This module simulates Rothermel surface fire spread over the georeferenced EMSR578 AOI01
scenario using Pyretechnics and Scott & Burgan 40 fuel models, propagating via shortest-arrival
Dijkstra from the initial perimeter, and evaluating spatial overlap against Copernicus MONIT01.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from heapq import heappop, heappush
from importlib.metadata import version
import json
from math import atan2, degrees, hypot, isfinite
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from pyretechnics import fuel_models, surface_fire

from .fire_standard import spread_distance_mode
from .pilot_emsr578 import evaluate_spatial_overlap, extract_observed_mask
from .pilot_terrain import load_terrain, scenario_sha256
from .emsr578 import PRODUCTS
from .policy_artifact import protect_cli_inputs

# 8-neighbor grid connectivity: (drow, dcol) where row increases northward, col eastward
NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))

# Exploratory constants, not measured moisture or an established drought percentile.
DEFAULT_MOISTURE = {
    "dead_1h": 0.04,
    "dead_10h": 0.05,
    "dead_100h": 0.07,
    "dead_herbaceous": 0.04,
    "live_herbaceous": 0.30,
    "live_woody": 0.60,
}

# Exploratory fixed midflame wind, not reconstructed incident meteorology.
DEFAULT_WIND_TO_M_S = (0.8, 1.8)

# Total elapsed seconds between DEL (2022-06-17 10:06 UTC) and MONIT01 (2022-06-18 10:47 UTC)
DEFAULT_HORIZON_S = 88860.0

SIMULATION_SCHEMA_VERSION = "nightjar-pilot-simulation-0.1"


def simulate_pilot_spread(
    scenario: dict[str, Any],
    horizon_s: float = DEFAULT_HORIZON_S,
    wind_to_m_s: Sequence[float] = DEFAULT_WIND_TO_M_S,
    moisture: dict[str, float] | None = None,
    elevation_m: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Simulate surface-fire spread over an EMSR578 pilot scenario.

    Parameters:
    - scenario: dict matching schema 'nightjar-emsr578-pilot-0.1'.
    - horizon_s: simulation horizon in seconds (default 88,860 s = 24.68 h).
    - wind_to_m_s: midflame wind vector [east, north] in m/s.
    - moisture: dict of 6 moisture fractions.
    - elevation_m: 2D elevation grid (defaults to constant 350.0m if None).
    """
    if horizon_s <= 0 or not isfinite(horizon_s):
        raise ValueError("horizon_s must be a positive finite number")
    if len(wind_to_m_s) != 2 or any(not isfinite(v) for v in wind_to_m_s):
        raise ValueError("wind_to_m_s must be a 2-element sequence of finite numbers")

    rows = scenario["grid"]["rows"]
    cols = scenario["grid"]["cols"]
    cell_size_m = float(scenario["grid"]["cell_size_m"])
    cell_area_ha = float(scenario["grid"]["cell_area_ha"])
    fuel = scenario["fuel_model"]
    init_mask = scenario["initial_burn_mask"]
    along_slope = spread_distance_mode(scenario.get("fire", scenario)) == "along_slope"

    if moisture is None:
        moisture = deepcopy(DEFAULT_MOISTURE)
    moisture_fields = ("dead_1h", "dead_10h", "dead_100h", "dead_herbaceous", "live_herbaceous", "live_woody")
    if set(moisture) != set(moisture_fields):
        raise ValueError(f"moisture must define {moisture_fields}")
    moisture_values = tuple(float(moisture[k]) for k in moisture_fields)

    # Elevation & gradient calculation
    if elevation_m is None:
        elevation = [[350.0 for _ in range(cols)] for _ in range(rows)]
    else:
        elevation = [[float(v) for v in row] for row in elevation_m]
        if len(elevation) != rows or any(len(r) != cols for r in elevation):
            raise ValueError(f"elevation_m must have shape ({rows}, {cols})")
        if any(not isfinite(v) for row in elevation for v in row):
            raise ValueError("elevation_m must contain only finite elevations")

    t_start = time.perf_counter()

    gradients = []
    for r in range(rows):
        row = []
        for c in range(cols):
            west, east = max(c - 1, 0), min(c + 1, cols - 1)
            south, north = max(r - 1, 0), min(r + 1, rows - 1)
            gx = (elevation[r][east] - elevation[r][west]) / ((east - west) * cell_size_m) if east > west else 0.0
            gy = (elevation[north][c] - elevation[south][c]) / ((north - south) * cell_size_m) if north > south else 0.0
            row.append((gx, gy))
        gradients.append(row)

    wind = (float(wind_to_m_s[0]), float(wind_to_m_s[1]))
    upwind = degrees(atan2(-wind[0], -wind[1])) % 360 if wind != (0.0, 0.0) else 0.0
    wind_speed_m_min = hypot(*wind) * 60.0

    # Cache base moisturized fuel behavior for each unique model code
    unique_codes = {int(code) for row in fuel for code in row if code != 0}
    base_cache: dict[int, Any] = {}
    for code in unique_codes:
        model = fuel_models.moisturize(fuel_models.get_fuel_model(code), moisture_values)
        if model["burnable"]:
            base_cache[code] = surface_fire.calc_surface_fire_behavior_no_wind_no_slope(model)

    # Compute cell behavior
    behavior = []
    for r in range(rows):
        row = []
        for c in range(cols):
            code = fuel[r][c]
            if code == 0 or code not in base_cache:
                row.append(None)
            else:
                base = base_cache[code]
                gx, gy = gradients[r][c]
                slope_tan = hypot(gx, gy)
                aspect = degrees(atan2(-gx, -gy)) % 360 if slope_tan > 0 else 0.0
                row.append(surface_fire.calc_surface_fire_behavior_max(base, wind_speed_m_min, upwind, slope_tan, aspect))
        behavior.append(row)

    def rate(r: int, c: int, dr: int, dc: int) -> float:
        gx, gy = gradients[r][c]
        norm = hypot(dc, dr, gx * dc + gy * dr)
        direction = (dc / norm, dr / norm, (gx * dc + gy * dr) / norm)
        rate_m_s = surface_fire.calc_surface_fire_behavior_in_direction(behavior[r][c], direction)["spread_rate"] / 60.0
        if along_slope and direction[2]:
            rate_m_s *= hypot(direction[0], direction[1])
        return rate_m_s

    # Initialize arrival grid with initial burned perimeter
    arrival = [[float("inf") for _ in range(cols)] for _ in range(rows)]
    queue: list[tuple[float, int, int]] = []

    for r in range(rows):
        for c in range(cols):
            if init_mask[r][c]:
                arrival[r][c] = 0.0
                if behavior[r][c] is not None:
                    heappush(queue, (0.0, r, c))

    # Priority queue propagation (Dijkstra shortest arrival)
    while queue:
        t_arr, r, c = heappop(queue)
        if t_arr != arrival[r][c] or t_arr > horizon_s:
            continue
        for dr, dc in NEIGHBORS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or behavior[nr][nc] is None:
                continue
            # Block diagonal traversal between two nonburnables
            if dr and dc and (behavior[r + dr][c] is None or behavior[r][c + dc] is None):
                continue
            sr = rate(r, c, dr, dc)
            tr = rate(nr, nc, dr, dc)
            if sr <= 0.0 or tr <= 0.0:
                continue
            length = hypot(dc, dr) * cell_size_m
            candidate = t_arr + length / (2.0 * sr) + length / (2.0 * tr)
            if candidate < arrival[nr][nc]:
                arrival[nr][nc] = candidate
                heappush(queue, (candidate, nr, nc))

    wall_time_s = time.perf_counter() - t_start

    simulated_mask = [[(v <= horizon_s) for v in row] for row in arrival]
    simulated_cells = sum(sum(row) for row in simulated_mask)
    simulated_area_ha = simulated_cells * cell_area_ha
    spatial_reference = scenario.get("spatial_reference", {})
    bounds = spatial_reference.get("bounds_utm31n", {})
    grid = {
        "rows": rows,
        "cols": cols,
        "cell_size_m": cell_size_m,
        "cell_area_ha": cell_area_ha,
    }
    if "min_x" in bounds and "min_y" in bounds:
        grid.update(origin_utm_easting_m=bounds["min_x"], origin_utm_northing_m=bounds["min_y"])

    result = {
        "schema_version": SIMULATION_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "seed": None,
        "scenario_sha256": scenario_sha256(scenario),
        "units": {"time": "s", "length": "m", "area": "ha", "wind": "m/s", "moisture": "fraction"},
        "observation_timestamps": scenario.get("observation_timestamps"),
        "scenario_id": scenario.get("scenario_id", "unknown"),
        "scenario_crs": spatial_reference.get("crs", "EPSG:25831"),
        "grid": grid,
        "engine": {
            "name": "pyretechnics",
            "version": version("pyretechnics"),
            "model_family": "Scott & Burgan 40",
            "propagation": "8-neighbor shortest arrival Dijkstra",
        },
        "parameters": {
            "horizon_s": horizon_s,
            "horizon_h": round(horizon_s / 3600.0, 2),
            "midflame_wind_to_m_s": list(wind),
            "wind_speed_m_s": round(hypot(*wind), 2),
            "wind_direction_upwind_deg": round(upwind, 1),
            "fuel_moisture_fraction": moisture,
            "environment_status": "exploratory constant wind and moisture; not incident reconstruction",
            "terrain_status": "supplied elevation grid" if elevation_m is not None else "synthetic flat 350 m",
        },
        "initial_fire_cells": int(sum(sum(row) for row in init_mask)),
        "initial_fire_ha": round(int(sum(sum(row) for row in init_mask)) * cell_area_ha, 2),
        "simulated_fire_cells": simulated_cells,
        "simulated_fire_ha": round(simulated_area_ha, 2),
        "net_growth_ha": round(simulated_area_ha - int(sum(sum(row) for row in init_mask)) * cell_area_ha, 2),
        "computation_time_s": round(wall_time_s, 4),
        "arrival_time_s": [[round(v, 2) if isfinite(v) else None for v in row] for row in arrival],
        "simulated_burn_mask": simulated_mask,
    }
    if along_slope:
        result["parameters"]["spread_distance"] = "along_slope"
    return result


def evaluate_simulation_vs_satellite(
    simulation: dict[str, Any],
    comparison_zip: Path,
    scenario: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate simulated burn mask against a Copernicus vector ZIP product (e.g. monit01.zip)."""
    sim_mask = np.array(simulation["simulated_burn_mask"], dtype=bool)
    grid = simulation["grid"]
    rows = grid["rows"]
    cols = grid["cols"]
    cell_size = grid["cell_size_m"]
    cell_area_ha = grid["cell_area_ha"]

    if scenario is not None:
        if any(scenario["grid"][key] != grid[key] for key in ("rows", "cols", "cell_size_m")):
            raise ValueError("comparison scenario grid dimensions or cell size do not match simulation")
        if simulation.get("scenario_sha256") is not None and simulation["scenario_sha256"] != scenario_sha256(scenario):
            raise ValueError("simulation scenario_sha256 does not match comparison scenario")
        bounds = scenario["spatial_reference"]["bounds_utm31n"]
        timestamps = scenario.get("observation_timestamps")
    else:
        if "origin_utm_easting_m" not in grid or "origin_utm_northing_m" not in grid:
            raise ValueError("simulation has no grid origin; supply the original scenario with --scenario")
        bounds = {"min_x": grid["origin_utm_easting_m"], "min_y": grid["origin_utm_northing_m"]}
        timestamps = simulation.get("observation_timestamps")

    obs_mask = extract_observed_mask(comparison_zip, bounds, rows, cols, cell_size)
    metrics = evaluate_spatial_overlap(sim_mask, obs_mask, cell_area_ha)
    metrics.update({
        "schema_version": "nightjar-pilot-comparison-0.1",
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "seed": None,
        "scenario_crs": simulation.get("scenario_crs", scenario.get("spatial_reference", {}).get("crs") if scenario else None),
        "scenario_sha256": simulation.get("scenario_sha256"),
    })

    # Cumulative overlap can be dominated by area already burned at t0.
    if scenario is not None:
        initial = np.array(scenario["initial_burn_mask"], dtype=bool)
        if initial.shape != sim_mask.shape:
            raise ValueError("initial burn mask shape does not match simulation")
        metrics["growth_only"] = evaluate_spatial_overlap(sim_mask & ~initial, obs_mask & ~initial, cell_area_ha)
        metrics["initial_only_baseline"] = evaluate_spatial_overlap(initial, obs_mask, cell_area_ha)

    digest = sha256(comparison_zip.read_bytes()).hexdigest()
    acquired_at = next((stamp for _, _, stamp, expected in PRODUCTS if digest == expected), None)
    start_at = (timestamps or {}).get("t0_initial_utc")
    elapsed = None
    if acquired_at and start_at:
        end = datetime.fromisoformat(acquired_at.replace("Z", "+00:00"))
        start = datetime.fromisoformat(start_at.replace("Z", "+00:00"))
        if start.tzinfo is None:
            raise ValueError("initial observation timestamp must include a UTC offset")
        elapsed = (end - start).total_seconds()
    horizon = simulation.get("parameters", {}).get("horizon_s")
    metrics["comparison_source_sha256"] = digest
    metrics["timing"] = {
        "comparison_image_acquired_at_utc": acquired_at,
        "elapsed_observation_s": elapsed,
        "simulation_horizon_s": horizon,
        "status": "unknown" if elapsed is None or horizon is None else (
            "matching_elapsed_time" if abs(elapsed - horizon) < 1e-6 else "mismatched_elapsed_time"
        ),
    }
    metrics["evidence_status"] = "exploratory spatial diagnostic; physical validation gate remains open"

    metrics["simulation_parameters"] = simulation.get("parameters", {})
    metrics["simulation_engine"] = simulation.get("engine", {})
    metrics["comparison_product"] = str(comparison_zip)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: run
    parser_run = subparsers.add_parser("run", help="Run physical spread simulation on scenario manifest")
    parser_run.add_argument("--scenario", type=Path, required=True)
    parser_run.add_argument("--horizon-s", type=float, default=DEFAULT_HORIZON_S)
    parser_run.add_argument("--wind-east", type=float, default=DEFAULT_WIND_TO_M_S[0])
    parser_run.add_argument("--wind-north", type=float, default=DEFAULT_WIND_TO_M_S[1])
    parser_run.add_argument("--terrain", type=Path, help="Scenario-bound terrain artifact; all elevations must be valid")
    parser_run.add_argument("--output", type=Path)

    # Subcommand: evaluate
    parser_eval = subparsers.add_parser("evaluate", help="Evaluate simulation against satellite observed perimeter")
    parser_eval.add_argument("--simulation", type=Path, required=True)
    parser_eval.add_argument("--comparison-zip", type=Path, default=Path("data/raw/emsr578/monit01.zip"))
    parser_eval.add_argument("--scenario", type=Path, help="Original scenario, required for simulations without a grid origin")
    parser_eval.add_argument("--output", type=Path)

    args = parser.parse_args()

    if args.command == "run":
        protect_cli_inputs(parser_run, args.output, args.scenario, args.terrain)
        scen = json.loads(args.scenario.read_text())
        terrain = load_terrain(args.terrain, scen) if args.terrain else None
        if terrain and not all(all(row) for row in terrain["valid_mask"]):
            raise ValueError("terrain has missing elevations; no gap filling is implemented")
        sim_res = simulate_pilot_spread(
            scenario=scen,
            horizon_s=args.horizon_s,
            wind_to_m_s=(args.wind_east, args.wind_north),
            elevation_m=terrain["elevation_m"] if terrain else None,
        )
        if terrain:
            sim_res["terrain"] = {
                "artifact_sha256": sha256(args.terrain.read_bytes()).hexdigest(),
                "source": terrain["source"], "coverage": terrain["coverage"],
            }
        content = json.dumps(sim_res, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(content)
            print(f"Simulation saved to {args.output} ({sim_res['simulated_fire_ha']} ha in {sim_res['computation_time_s']}s)")
        else:
            print(f"Simulated {sim_res['simulated_fire_ha']} ha ({sim_res['simulated_fire_cells']} cells) in {sim_res['computation_time_s']}s")

    elif args.command == "evaluate":
        protect_cli_inputs(parser_eval, args.output, args.simulation, args.scenario, args.comparison_zip)
        sim_data = json.loads(args.simulation.read_text())
        scen_data = json.loads(args.scenario.read_text()) if args.scenario else None
        eval_res = evaluate_simulation_vs_satellite(sim_data, args.comparison_zip, scen_data)
        content = json.dumps(eval_res, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(content)
            print(f"Evaluation saved to {args.output}")
        print(f"Spatial Overlap Metrics vs {args.comparison_zip.name}:")
        print(f"  IoU (Jaccard): {eval_res['iou']}")
        print(f"  Dice:          {eval_res['dice']}")
        print(f"  Simulated:     {eval_res['predicted_area_ha']} ha")
        print(f"  Observed:      {eval_res['observed_area_ha']} ha")
        print(f"  Commission:    {eval_res['commission_rate']:.4f}")
        print(f"  Omission:      {eval_res['omission_rate']:.4f}")


if __name__ == "__main__":
    main()
