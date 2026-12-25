"""Small random scenarios, one per seed, and a second, simpler model of the fire to check the simulator against."""

from bisect import bisect_left, bisect_right
from copy import deepcopy
from functools import cache
from itertools import product
from math import atan2, degrees, dist, hypot, inf, sin
from random import Random
from types import SimpleNamespace

MOISTURE = ("dead_1h", "dead_10h", "dead_100h", "dead_herbaceous", "live_herbaceous", "live_woody")
NEIGHBOURS = tuple(step for step in product((-1, 0, 1), repeat=2) if any(step))
NONBURNABLE = (0, 91, 92, 93, 98, 99)
FUELS = (102, 102, 102, 104, 104, 122, 122, 145, 145, 121, 142, 165, 183)
RULES = ("random_valid", "heuristic", "blind_hold_aware_heuristic", "containment_heuristic", "hold_aware_heuristic",
         "finish_dimmest_heuristic", "finish_urgent_heuristic", "finish_limited_heuristic")
CAPACITY_L = 6137
HOLD = {"type": "HOLD"}
REFILL = {"type": "RETURN_TO_REFILL"}


def cells_of(grid):
    return product(range(len(grid)), range(len(grid[0])))


def scenario_for(seed):
    """The scenario of this seed: 8 to 16 cells a side, every weather, fleet and water option in some seeds."""
    rng = Random(seed)
    rows, cols = rng.randint(8, 16), rng.randint(8, 16)
    size = rng.choice((75, 100, 100, 125))
    horizon = rng.choice((3600, rng.randint(900, 3600) + 0.125))
    origin = (500000, 4400000)
    main_fuel, bare = rng.choice(FUELS), rng.choice((0, 0.05, 0.2))
    fuel = [[rng.choice(NONBURNABLE) if rng.random() < bare else main_fuel if rng.random() < 0.5 else rng.choice(FUELS)
             for _ in range(cols)] for _ in range(rows)]
    burned = [[False] * cols for _ in range(rows)]
    for _ in range(rng.randint(1, 3)):
        r, c, side = rng.randrange(rows - 2), rng.randrange(cols - 2), rng.choice((1, 1, 1, 3))
        fuel[r][c] = 102
        for dr, dc in product(range(side), repeat=2):
            burned[r + dr][c + dc] = True
    gx, gy, wave = rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(0, 40)
    heights = [[300 + size * (gx * c + gy * r) + wave * sin(r + 2 * c) + rng.uniform(-5, 5) for c in range(cols)] for r in range(rows)]

    def weather():
        dead = rng.uniform(0.02, 0.1)
        moisture = dict(zip(MOISTURE, (dead, dead + 0.02, dead + 0.04, dead, rng.uniform(0.3, 0.9), rng.uniform(0.6, 0.9))))
        return {"midflame_wind_to_m_s": [0, 0] if rng.random() < 0.1 else [rng.uniform(-5, 5), rng.uniform(-5, 5)], "moisture": moisture}

    constant = weather()
    fleet_size = rng.choice((1, 2, 2, 2))
    available = [None] * fleet_size
    if fleet_size == 2 and rng.random() < 0.5:
        available[rng.randrange(2)] = rng.choice((0, horizon * rng.uniform(0.1, 0.9)))
    scenario = {
        "scenario_id": f"invariants-{seed}", "seed": seed,
        "grid": {"rows": rows, "cols": cols, "cell_size_m": size, "origin_utm_easting_m": origin[0], "origin_utm_northing_m": origin[1]},
        "fire": {"fuel_grid": fuel, "burn_mask": burned, "elevation_m": heights, "horizon_s": horizon,
                 "water_mask": [[code == 98 for code in row] for row in fuel],
                 "wind_to_m_s": constant["midflame_wind_to_m_s"], "moisture": constant["moisture"]},
        "aircraft": {
            "fleet_size": fleet_size, "fleet_available_until_s": available,
            "initial_position_utm": [origin[0] + rng.uniform(0, cols) * size, origin[1] + rng.uniform(0, rows) * size],
            "fleet_initial_positions_utm": [[origin[0] + rng.uniform(-9, cols) * size, origin[1] + rng.uniform(0, rows) * size]],
            "water_scooping_utm": [origin[0] - rng.choice((1, 10, 50)) * size, origin[1] + rng.randrange(rows) * size],
            "cruise_speed_m_s": rng.uniform(40, 90), "refill_service_time_s": rng.uniform(30, 200),
        },
        "water_model": {},
        "observation_schedule": [
            {"observed_at_s": 0, "available_at_s": 37, "coverage_cells": [[r, c] for r, c in cells_of(fuel) if (r + c) % 3]},
            {"observed_at_s": horizon * 0.2, "available_at_s": horizon * 0.5, "coverage": "all"},
            {"observed_at_s": horizon * 0.3, "available_at_s": horizon * 0.35, "coverage": "all"},
        ],
    }
    if rng.random() < 0.75:
        ends = sorted(rng.uniform(0.1, 0.9) * horizon for _ in range(rng.randint(1, 3))) + [horizon]
        scenario["environment"] = {"schema_version": "nightjar-environment-0.1", "weather_mode": "synthetic_intervals", "forcing": [
            {"start_s": start, "end_s": end, "available_at_s": start, **weather()} for start, end in zip([0, *ends], ends)]}
    if rng.random() < 0.3:
        scenario["fire"]["spread_distance"] = "along_slope"
    water = scenario["water_model"]
    if rng.random() < 0.75:
        water["max_stacked_drops"] = rng.choice((1, 2, 5, None, None))
    if rng.random() < 0.6:
        water["burning_cells"] = True
        if rng.random() < 0.3:
            water["candidates"] = "burning_only"
        if rng.random() < 0.5:
            water["record_held_burning_drops"] = True
    if rng.random() < 0.3:
        water["drop_failure"] = {"rate": rng.choice((0.1, 0.5)), "seed": seed}
    return scenario


def wild_order(observation, rng):
    """An order the simulator accepts but no rule would give: any cell, burned, bare or outside the grid, and useless refills."""
    aircraft = observation["aircraft"]
    luck = rng.random()
    if luck < 0.1:
        return HOLD
    if aircraft["water_l"] < aircraft["capacity_l"] or luck < 0.15:
        return REFILL
    cells, size = observation["fire"]["cells"], observation["cell_size_m"]
    r, c = rng.randrange(-1, len(cells) + 1), rng.randrange(-1, len(cells[0]) + 1)
    reached = [(r, c) for r, c in cells_of(cells) if (cells[r][c] or {}).get("fire_detected")]
    if reached and luck < 0.9:
        r, c = rng.choice(reached)
        r, c = r + rng.choice((-1, 0, 0, 1)), c + rng.choice((-1, 0, 0, 1))
    return {"type": "DROP", "target_m": [(c + rng.uniform(-0.4, 0.4)) * size, (r + rng.uniform(-0.4, 0.4)) * size]}


def physics(scenario):
    """Spread between neighbours by a route of its own: distance covered since time 0, inverted, instead of stepping intervals."""
    from pyretechnics import fuel_models, surface_fire

    fire, size = scenario["fire"], scenario["grid"]["cell_size_m"]
    fuel, height, horizon = fire["fuel_grid"], fire["elevation_m"], fire["horizon_s"]
    intervals = scenario.get("environment", {}).get("forcing") or [
        {"end_s": horizon, "midflame_wind_to_m_s": fire["wind_to_m_s"], "moisture": fire["moisture"]}]
    boundaries = [0] + [interval["end_s"] for interval in intervals]
    points = set(cells_of(fuel))
    burnable = {(r, c) for r, c in points if fuel[r][c] not in NONBURNABLE}

    def opposite_bearing(east, north):
        return (180 + degrees(atan2(east, north))) % 360

    @cache
    def base_model(code, i):
        moisture = tuple(intervals[i]["moisture"][key] for key in MOISTURE)
        return surface_fire.calc_surface_fire_behavior_no_wind_no_slope(fuel_models.moisturize(fuel_models.get_fuel_model(code), moisture))

    @cache
    def slopes(r, c):
        def along(dr, dc):
            low, high = ((r + s * dr, c + s * dc) if (r + s * dr, c + s * dc) in points else (r, c) for s in (-1, 1))
            return (height[high[0]][high[1]] - height[low[0]][low[1]]) / (size * dist(low, high)) if high != low else 0
        return along(0, 1), along(1, 0)

    @cache
    def head(r, c, i):
        wind, slope = intervals[i]["midflame_wind_to_m_s"], slopes(r, c)
        return surface_fire.calc_surface_fire_behavior_max(
            base_model(fuel[r][c], i), 60 * hypot(*wind), opposite_bearing(*wind) if any(wind) else 0,
            hypot(*slope), opposite_bearing(*slope) if any(slope) else 0)

    @cache
    def leaving(p, step, i):
        """Speed over the map (m/s) and fireline intensity (kW/m) from cell p towards a neighbour."""
        dr, dc = step
        gx, gy = slopes(*p)
        flat, rise = hypot(dc, dr), dc * gx + dr * gy
        ground = hypot(flat, rise)
        result = surface_fire.calc_surface_fire_behavior_in_direction(head(*p, i), (dc / ground, dr / ground, rise / ground))
        speed = max(0.001, result["spread_rate"] / 60)
        # The published setting measures the path on the map although the rate is over the ground (D-128, D-129).
        return speed * flat / ground if fire.get("spread_distance") == "along_slope" else speed, result["fireline_intensity"]

    @cache
    def covered(p, step):
        q = p[0] + step[0], p[1] + step[1]
        speeds = [2 / (1 / leaving(p, step, i)[0] + 1 / leaving(q, step, i)[0]) for i in range(len(intervals))]
        total = [0.0]
        for start, end, speed in zip(boundaries, boundaries[1:], speeds):
            total.append(total[-1] + (end - start) * speed)
        return speeds, total

    def crossing(p, step, departure):
        """Arrival at the neighbour of p of a front that reached p at ``departure``; inf after the horizon."""
        speeds, total = covered(p, step)
        i = max(0, bisect_left(boundaries, departure) - 1)
        goal = total[i] + (departure - boundaries[i]) * speeds[i] + size * hypot(*step)
        j = bisect_left(total, goal) - 1
        return boundaries[j] + (goal - total[j]) / speeds[j] if j < len(speeds) else inf

    def intensity(p, step, reached_at):
        return leaving(p, step, min(bisect_right(boundaries, reached_at) - 1, len(intervals) - 1))[1]

    def corners(p, step):
        """The cells a front from p must find burnable, and dry enough: the neighbour and, on a diagonal, the two beside it."""
        return {(p[0] + step[0], p[1] + step[1]), (p[0] + step[0], p[1]), (p[0], p[1] + step[1])} - {p}

    def linked(p, step):
        return p in burnable and corners(p, step) <= burnable

    return SimpleNamespace(burnable=burnable, crossing=crossing, intensity=intensity, corners=corners, linked=linked, size=size, horizon=horizon)


def dry_arrivals(scenario, model):
    """First arrivals without water, taking the earliest pending cell of the whole grid each time."""
    burned = scenario["fire"]["burn_mask"]
    pending = {(r, c): 0.0 if burned[r][c] else inf for r, c in model.burnable}
    settled = {(r, c): 0.0 for r, c in cells_of(burned) if burned[r][c]}
    while pending:
        p = min(pending, key=pending.get)
        at = pending.pop(p)
        if at > model.horizon:
            break
        settled[p] = at
        for step in NEIGHBOURS:
            q = p[0] + step[0], p[1] + step[1]
            if q in pending and model.linked(p, step):
                pending[q] = min(pending[q], model.crossing(p, step, at))
    return settled


def turned(scenario, turns, mirror):
    """The scenario mirrored east to west if asked and turned 90 degrees ``turns`` times, with the maps for points and grids."""
    result = deepcopy(scenario)
    grid, fire, aircraft = result["grid"], result["fire"], result["aircraft"]
    size, origin = grid["cell_size_m"], (grid["origin_utm_easting_m"], grid["origin_utm_northing_m"])
    rows, cols = grid["rows"], grid["cols"]
    if turns % 2:
        grid.update(rows=cols, cols=rows)

    def point(xy, unit=size):
        x, y = xy
        width, depth = (cols - 1) * unit, (rows - 1) * unit
        x = width - x if mirror else x
        for _ in range(turns):
            x, y, width, depth = depth - y, x, depth, width
        return [x, y]

    def raster(matrix):
        matrix = [row[::-1] for row in matrix] if mirror else matrix
        for _ in range(turns):
            matrix = [list(column)[::-1] for column in zip(*matrix)]
        return matrix

    def utm(xy):
        return [a + o for a, o in zip(point([a - o for a, o in zip(xy, origin)]), origin)]

    for field in ("fuel_grid", "elevation_m", "burn_mask", "water_mask"):
        fire[field] = raster(fire[field])
    fire["wind_to_m_s"] = point(fire["wind_to_m_s"], 0)
    for interval in result.get("environment", {}).get("forcing", []):
        interval["midflame_wind_to_m_s"] = point(interval["midflame_wind_to_m_s"], 0)
    for field in ("initial_position_utm", "water_scooping_utm"):
        aircraft[field] = utm(aircraft[field])
    aircraft["fleet_initial_positions_utm"] = [utm(start) for start in aircraft["fleet_initial_positions_utm"]]
    return result, point, raster
