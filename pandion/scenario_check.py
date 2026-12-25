"""Refuse a geographic scenario with missing, misshapen or out of range fields before its first event."""

from __future__ import annotations

from math import isfinite
from numbers import Integral, Real
from typing import Any, NoReturn

from pyretechnics import fuel_models

from .environment import MOISTURE_KEYS, validate_forcing
from .fire_standard import spread_distance_mode

OBSERVATION_MODES = ("realtime", "scheduled")
FUEL_CODES = frozenset((0, *fuel_models.list_fuel_model_numbers()))  # 0 is Pandion's bare cell; the table has the other nonburnable codes


def _is_integer(value: Any) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    try:
        return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)
    except OverflowError:
        return False


def _is_point(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 2 and all(map(_is_number, value))


def _has_shape(grid: Any, rows: int, cols: int) -> bool:
    return (isinstance(grid, (list, tuple)) and len(grid) == rows
            and all(isinstance(row, (list, tuple)) and len(row) == cols for row in grid))


def _types(grid: list) -> set[type]:
    return {kind for row in grid for kind in set(map(type, row))}


def _all_numbers(grid: list) -> bool:
    """``_is_number`` for a whole grid, by types first because training checks one per episode."""
    try:
        return (all(issubclass(kind, Real) and kind is not bool for kind in _types(grid))
                and all(all(map(isfinite, row)) for row in grid))
    except OverflowError:
        return False


def check_scenario(scenario: dict[str, Any], observation_mode: str | None = None) -> list[dict]:
    """Raise a ValueError that names the scenario and the field, or return its weather intervals ([] if constant).

    Called once per episode, so that rules, networks and training refuse the same scenarios. The fields and their
    defaults are those of docs/SCENARIO_FORMAT.md; fields that the simulator does not read are not checked.
    """
    if not isinstance(scenario, dict):
        raise ValueError("a scenario must be an object")

    label = scenario.get("scenario_id", "geographic-scenario")

    def refuse(field: str, problem: str) -> NoReturn:
        raise ValueError(f"{label}: {field} {problem}")

    def section(name: str) -> dict:
        value = scenario.get(name, {})
        return value if isinstance(value, dict) else refuse(name, "must be an object")

    def positive(place: dict, name: str, field: str) -> None:
        if name in place and not (_is_number(place[name]) and place[name] > 0):
            refuse(field, "must be a positive number")

    if (observation_mode or scenario.get("observation_mode", "realtime")) not in OBSERVATION_MODES:
        refuse("observation_mode", "must be " + " or ".join(OBSERVATION_MODES))
    if scenario.get("seed") is not None and not _is_integer(scenario["seed"]):
        refuse("seed", "must be an integer")
    section("provenance")

    grid = section("grid")
    for name in ("rows", "cols"):
        if not _is_integer(grid.get(name)) or grid[name] < 1:
            refuse(f"grid.{name}", "must be a positive integer")
    if "cell_size_m" not in grid:
        refuse("grid.cell_size_m", "is missing")
    positive(grid, "cell_size_m", "grid.cell_size_m")
    for name in ("origin_utm_easting_m", "origin_utm_northing_m"):
        if not _is_number(grid.get(name, 0.0)):
            refuse(f"grid.{name}", "must be a finite number")
    rows, cols = grid["rows"], grid["cols"]

    # Older files keep the fields of the fire at the top level.
    fire, prefix = (section("fire"), "fire.") if "fire" in scenario else (scenario, "")
    mask_name = "burn_mask" if "burn_mask" in fire else "initial_burn_mask"
    for name in ("fuel_grid", mask_name, "elevation_m"):
        if name == "elevation_m" and fire.get(name) is None:
            continue
        if name not in fire:
            refuse(prefix + ("fuel_grid" if name == "fuel_grid" else "burn_mask"), "is missing")
        if not _has_shape(fire[name], rows, cols):
            refuse(prefix + name, f"must be a grid of {rows} rows and {cols} columns")
    fuel, elevation = fire["fuel_grid"], fire.get("elevation_m")
    if any(not issubclass(kind, Integral) or kind is bool for kind in _types(fuel)):
        refuse(prefix + "fuel_grid", "must contain integer fuel codes")
    unknown = set().union(*fuel) - FUEL_CODES
    if unknown:
        refuse(prefix + "fuel_grid", f"has fuel codes that do not exist: {', '.join(map(str, sorted(unknown)[:5]))}")
    if _types(fire[mask_name]) != {bool}:
        refuse(prefix + mask_name, "must contain only true or false")
    if elevation is not None and not _all_numbers(elevation):
        refuse(prefix + "elevation_m", "must contain finite metres; gaps are not substituted")
    horizon = fire.get("horizon_s", scenario.get("horizon_s", 3600.0))
    if not (_is_number(horizon) and horizon > 0):
        refuse(prefix + "horizon_s", "must be a positive number")
    if not _is_point(fire.get("wind_to_m_s", (0, 0))):
        refuse(prefix + "wind_to_m_s", "must be two finite numbers")
    if "moisture" in fire:
        moisture = fire["moisture"]
        for key in MOISTURE_KEYS:
            if not isinstance(moisture, dict) or not _is_number(moisture.get(key)) or moisture[key] < 0:
                refuse(f"{prefix}moisture.{key}", "must be a nonnegative number")
    try:
        spread_distance_mode(fire)
        forcing = validate_forcing(scenario.get("environment"), float(horizon))
    except KeyError as error:
        refuse("environment", f"lacks {error.args[0]}")
    except (AttributeError, TypeError):
        refuse("environment", "has a field of the wrong type")
    except ValueError as error:
        raise ValueError(f"{label}: {error}") from error

    water = section("water_model")
    for name in ("burning_cells", "record_held_burning_drops"):
        if not isinstance(water.get(name, False), bool):
            refuse(f"water_model.{name}", "must be true or false")
    cap = water.get("max_stacked_drops", 1)
    if cap is not None and (not _is_integer(cap) or cap < 1):
        refuse("water_model.max_stacked_drops", "must be a positive integer or null")
    failure = water.get("drop_failure")
    if failure is not None and not (isinstance(failure, dict) and _is_number(failure.get("rate")) and 0 <= failure["rate"] <= 1
                                    and _is_integer(failure.get("seed"))):
        refuse("water_model.drop_failure", "needs a rate between 0 and 1 and an integer seed")

    aircraft = section("aircraft")
    positive(aircraft, "cruise_speed_m_s", "aircraft.cruise_speed_m_s")
    if "tank_capacity_l" in aircraft and not (_is_integer(aircraft["tank_capacity_l"]) and aircraft["tank_capacity_l"] > 0):
        refuse("aircraft.tank_capacity_l", "must be a positive integer")
    refill = aircraft.get("refill_service_time_s", 1)
    if not _is_number(refill) or refill < 0:
        refuse("aircraft.refill_service_time_s", "must be a nonnegative number")
    if cap is None and refill == 0:
        # An instantaneous refill at the target could repeat a drop forever.
        refuse("aircraft.refill_service_time_s", "must be positive with unlimited drops")
    for name in ("initial_position_utm", "water_scooping_utm"):
        if name in aircraft and not _is_point(aircraft[name]):
            refuse(f"aircraft.{name}", "must be two finite numbers")
    waypoints = aircraft.get("water_waypoints")
    if "water_scooping_utm" not in aircraft and waypoints and not (
            isinstance(waypoints, list) and isinstance(waypoints[0], dict)
            and all(_is_number(waypoints[0].get(name, 0)) for name in ("utm_easting_m", "utm_northing_m"))):
        refuse("aircraft.water_waypoints", "must be a list of positions with finite coordinates")
    size = aircraft.get("fleet_size", 1)
    if not _is_integer(size) or size < 1:
        refuse("aircraft.fleet_size", "must be a positive integer")
    starts = aircraft.get("fleet_initial_positions_utm")
    if starts is not None and not (isinstance(starts, (list, tuple)) and all(map(_is_point, starts))):
        refuse("aircraft.fleet_initial_positions_utm", "must be a list of positions of two finite numbers")
    if "fleet_available_until_s" in aircraft:
        until = aircraft["fleet_available_until_s"]
        if not isinstance(until, list) or len(until) != size:
            refuse("aircraft.fleet_available_until_s", "must be a list with one entry per aircraft")
        if any(time is not None and (not _is_number(time) or time < 0) for time in until):
            refuse("aircraft.fleet_available_until_s", "must contain null or nonnegative numbers")
        if None not in until:
            refuse("aircraft.fleet_available_until_s", "must leave at least one aircraft available (null)")

    # Both modes read the times of the schedule; pandion.observation checks their order and the cells when it takes each report.
    schedule = scenario.get("observation_schedule", [])
    if not isinstance(schedule, list):
        refuse("observation_schedule", "must be a list")
    for index, report in enumerate(schedule):
        field = f"observation_schedule[{index}]"
        if not isinstance(report, dict) or not _is_number(report.get("observed_at_s")) or not all(
                _is_number(report[name]) for name in ("available_at_s", "delivered_at_s") if name in report):
            refuse(field, "must be an object with observed_at_s and finite times")
        cells = report.get("coverage_cells")
        if cells is not None and not (isinstance(cells, list) and all(_is_point(cell) for cell in cells)):
            refuse(f"{field}.coverage_cells", "must be a list of [row, col]")
    return forcing
