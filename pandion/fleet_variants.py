"""Vary fleet starts, cruise speed, refill time or availability on the same fires.

The simulator wets at most one target cell per drop regardless of tank capacity.
Tank capacity can change evaporation delay, but these variants leave it fixed.
"""
from __future__ import annotations

from copy import deepcopy

from .geographic_family import canonical_hash

_SPEED_MULTIPLIERS = {"slow": 0.75, "fast": 1.25}
_LOSS_TIMES = {"lose_second_at_start": 0, "lose_second_10min": 600, "lose_second_30min": 1800}
FLEET_VARIANTS = ("both_from_base", "both_from_water", *_SPEED_MULTIPLIERS, "slow_refill", *_LOSS_TIMES)


def _origin_utm(grid: dict) -> list[float]:
    return [float(grid.get("origin_utm_easting_m", 0.0)), float(grid.get("origin_utm_northing_m", 0.0))]


def base_utm(scenario: dict, aircraft: dict) -> list[float]:
    """Where the first aircraft starts, as the simulator reads it."""
    if "initial_position_utm" in aircraft:
        return deepcopy(aircraft["initial_position_utm"])
    grid = scenario["grid"]
    x, y = _origin_utm(grid)
    cell_size = float(grid["cell_size_m"])
    return [x + int(grid["cols"]) * cell_size * 0.8, y + int(grid["rows"]) * cell_size * 0.8]


def water_utm(scenario: dict, aircraft: dict) -> list[float]:
    """Where the aircraft refill, as the simulator reads it."""
    if "water_scooping_utm" in aircraft:
        return deepcopy(aircraft["water_scooping_utm"])
    x, y = _origin_utm(scenario["grid"])
    if aircraft.get("water_waypoints"):
        waypoint = aircraft["water_waypoints"][0]
        return [float(waypoint.get("utm_easting_m", x)), float(waypoint.get("utm_northing_m", y))]
    return [x, y]


def with_variant(scenarios: list[dict], name: str) -> list[dict]:
    """Return rehashed copies with one named two-aircraft fleet change."""
    if name not in FLEET_VARIANTS:
        raise ValueError(f"Unknown fleet variant: {name}")
    result = []
    for scenario in scenarios:
        if scenario.get("aircraft", {}).get("fleet_size") != 2:
            raise ValueError(f"Fleet variant {name} requires aircraft.fleet_size of 2")
        copy = deepcopy(scenario)
        aircraft = copy["aircraft"]
        if name == "both_from_base":
            extra_starts = aircraft.get("fleet_initial_positions_utm") or []
            aircraft["fleet_initial_positions_utm"] = [base_utm(copy, aircraft), *extra_starts[1:]]
        elif name == "both_from_water":
            water = water_utm(copy, aircraft)
            aircraft["initial_position_utm"] = water
            extra_starts = aircraft.get("fleet_initial_positions_utm") or []
            if extra_starts and extra_starts[0] != water:
                aircraft["fleet_initial_positions_utm"] = [list(water), *extra_starts[1:]]
        elif name in _LOSS_TIMES:
            loss = _LOSS_TIMES[name]
            horizon = float(copy.get("fire", copy).get("horizon_s", copy.get("horizon_s", 3600.0)))
            if horizon <= loss:
                raise ValueError(f"Fleet variant {name} requires a horizon longer than {loss} s")
            aircraft["fleet_available_until_s"] = [None, loss]
        else:
            from .geographic_integrated import DEFAULT_CRUISE_SPEED_M_S, DEFAULT_REFILL_SERVICE_S

            if name == "slow_refill":
                key = "refill_service_time_s"
                aircraft[key] = float(aircraft.get(key, DEFAULT_REFILL_SERVICE_S)) * 2
            else:
                key = "cruise_speed_m_s"
                aircraft[key] = float(aircraft.get(key, DEFAULT_CRUISE_SPEED_M_S)) * _SPEED_MULTIPLIERS[name]
        copy.setdefault("provenance", {})["fleet_variant"] = {"name": name, "original_scenario_hash": scenario.get("scenario_hash")}
        copy.pop("scenario_hash", None)
        copy["scenario_hash"] = canonical_hash(copy)
        result.append(copy)
    return result
