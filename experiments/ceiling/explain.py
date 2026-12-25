"""What do the best plans do differently? python -m experiments.ceiling.explain --help

Repeats each plan of search.py, removes the changes that do not help and records every remaining decision with the
characteristics of the chosen cell, the cell of the rule and the other burning candidates.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import hypot, isfinite
from multiprocessing import get_context
from pathlib import Path

from pandion.policies import _observed_burning, _observed_unburned_fuel
from pandion.policy_artifact import atomic_write, protect_cli_inputs

from .search import RESERVED, RULES, Cell, Plan, fly, fly_rule, load_scenarios

NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))


def features(observation: dict, cell: Cell) -> dict:
    """Describe a target using the observation at the moment of choice."""
    row, col = cell
    cells, fuel = observation["fire"]["cells"], observation["fuel_model"]
    size = float(observation["cell_size_m"])
    target = cells[row][col]
    burning = _observed_burning(target)
    east, north = observation["midflame_wind_to_m_s"]
    speed = hypot(east, north) or 1.0
    free = [(dr, dc) for dr, dc in NEIGHBOURS if _observed_unburned_fuel(cells, fuel, row + dr, col + dc)]
    alight = [(r, c) for r, line in enumerate(cells) for c, seen in enumerate(line) if _observed_burning(seen)]
    centre_row, centre_col = (sum(axis) / len(alight) for axis in zip(*alight)) if alight else cell
    x, y = observation["aircraft"]["position_m"]
    drop_field = "known_burning_drops" if burning else "known_treated_cells"
    drops = Counter(map(tuple, observation.get(drop_field, [])))
    elevation = observation["elevation_m"]
    return {
        "burning": float(burning),
        "minutes alight": (observation["time_s"] - (target.get("arrival_time_s") or 0)) / 60 if burning else None,
        "brightness": (target.get("thermal_byte") or 0) if burning else None,
        "free neighbours": len(free),
        "downwind of its best free side": max(((dc * east + dr * north) / (speed * hypot(dr, dc)) for dr, dc in free), default=-1.0),
        "position along the wind (cells)": ((col - centre_col) * east + (row - centre_row) * north) / speed,
        "distance across the wind (cells)": abs((col - centre_col) * -north + (row - centre_row) * east) / speed,
        "flight to it (km)": hypot(x - col * size, y - row * size) / 1000,
        "drops already there": drops[cell],
        "uphill": max(((elevation[row + dr][col + dc] - elevation[row][col]) / (size * hypot(dr, dc)) for dr, dc in free), default=0.0),
        "burning cells within 2": sum(abs(r - row) <= 2 and abs(c - col) <= 2 for r, c in alight) - burning,
    }


def decision(observation: dict, cells: list[Cell], burning: list[Cell], order: dict, usual: dict) -> dict:
    """Compare the planned and rule orders in the same observation."""
    size = float(observation["cell_size_m"])

    def target_cell(command: dict) -> Cell | None:
        if command["type"] != "DROP":
            return None
        x, y = command["target_m"]
        return round(y / size), round(x / size)

    chosen, rule = target_cell(order), target_cell(usual)
    return {
        "time": observation["time_s"],
        "changed": chosen != rule,
        "wait": chosen is None,
        "chosen": features(observation, chosen) if chosen is not None else None,
        "rule": features(observation, rule) if rule is not None else None,
        "options": len(cells),
        "others": [features(observation, cell) for cell in burning if cell != rule] if chosen != rule else [],
    }


def read_rows(path: Path) -> dict[str, dict]:
    """Read the rows of a search or of explain.py, without reserved fires or repeated scenarios."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a JSON list of scenario rows")
    by_id = {}
    for row in rows:
        if not isinstance(row, dict) or not all(isinstance(row.get(key), str) and row[key] for key in ("scenario_id", "activation_id")):
            raise ValueError(f"{path}: each row needs a scenario_id and activation_id")
        sid = row["scenario_id"]
        if any(fire in sid.upper() or row["activation_id"].upper().startswith(fire) for fire in RESERVED):
            raise ValueError(f"{path}: reserved fire in row {sid} ({row['activation_id']})")
        if sid in by_id:
            raise ValueError(f"{path}: duplicate scenario {sid}")
        by_id[sid] = row
    return by_id


def decode_plan(row: dict) -> Plan:
    """The plan of a row, with the keys and cells that JSON turned into text and lists."""
    plan = {}
    if not isinstance(row.get("plan"), dict):
        raise ValueError(f"{row['scenario_id']}: expected a plan object")
    for index, cell in row["plan"].items():
        if not (index.isascii() and index.isdecimal() and str(int(index)) == index):
            raise ValueError(f"{row['scenario_id']}: invalid decision index {index!r}")
        if cell is not None and (not isinstance(cell, (list, tuple)) or len(cell) != 2 or any(type(v) is not int for v in cell)):
            raise ValueError(f"{row['scenario_id']}: expected [row, column] or null at decision {index}")
        plan[int(index)] = tuple(cell) if cell is not None else None
    return plan


def simplify(scenario: dict, plan: Plan, rule: str, area: float) -> Plan:
    """Remove overrides until each deletion would exceed the original area."""
    while True:
        count = len(plan)
        for index in sorted(plan, reverse=True):
            trial = {key: cell for key, cell in plan.items() if key != index}
            if fly(scenario, trial, rule)[0] <= area:
                plan = trial
        if len(plan) == count:
            return plan


def explain(job: tuple[dict, dict]) -> dict | None:
    """Verify every recorded area and explain flights that beat the finishing rule."""
    scenario, row = job
    rule = RULES["urgent"][0]
    plan = decode_plan(row)
    for field in ("best", *RULES):
        recorded = row.get(field)
        if type(recorded) not in (int, float) or not isfinite(recorded) or recorded < 0:
            raise ValueError(f"{row['scenario_id']}: invalid {field} area {recorded!r}")
        area = fly(scenario, plan, rule)[0] if field == "best" else fly_rule(scenario, field)
        if area != recorded:
            raise ValueError(f"{row['scenario_id']}: {field} replay burned {area} ha, recorded {recorded} ha")
    if row["best"] >= row["urgent"]:
        return None

    plan = simplify(scenario, plan, rule, row["best"])
    singles = {str(index): fly(scenario, {index: cell}, rule)[0] for index, cell in plan.items()}
    log = []

    def record(observation, cells, burning, order, usual):
        log.append(decision(observation, cells, burning, order, usual))

    area, _ = fly(scenario, plan, rule, record=record)
    return {**row, "plan": {str(index): cell for index, cell in plan.items()}, "alone": singles, "pruned_area": area, "log": log}


def match_scenarios(scenarios: list[dict], rows: dict[str, dict]) -> list[tuple[dict, dict]]:
    """Pair each row with its scenario; every row must have one, of the same activation."""
    by_id = {scenario["scenario_id"]: scenario for scenario in scenarios}
    unknown = sorted(rows.keys() - by_id.keys())
    if unknown:
        raise ValueError(f"unknown scenarios in search results: {', '.join(unknown)}")
    for sid, row in rows.items():
        if by_id[sid]["activation_id"] != row["activation_id"]:
            raise ValueError(f"{sid}: recorded activation {row['activation_id']} differs from the family's {by_id[sid]['activation_id']}")
    return [(by_id[sid], row) for sid, row in rows.items()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", type=Path, required=True, help="folder of the scenario family used for the search")
    parser.add_argument("--input", type=Path, required=True, help="search results JSON")
    parser.add_argument("--fleet", type=int, default=2, help="same fleet size used for the search")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protect_cli_inputs(parser, args.output, args.input)
    if args.fleet < 1 or args.workers < 1:
        parser.error("--fleet and --workers must be at least one")
    output = args.output.resolve()
    if output == args.input.resolve() or output == args.family.resolve() or output.is_relative_to(args.family.resolve()):
        parser.error("--output must be outside the scenario family and different from --input")
    try:
        rows = read_rows(args.input)
        scenarios = load_scenarios(args.family, args.fleet, lambda s: s["scenario_id"] in rows) if rows else []
        jobs = match_scenarios(scenarios, rows)
        if args.workers == 1 or not jobs:
            results = list(map(explain, jobs))
        else:
            with get_context("spawn").Pool(args.workers) as pool:
                results = pool.map(explain, jobs, chunksize=1)
        explained = [row for row in results if row is not None]
        atomic_write(args.output, json.dumps(explained, indent=1, allow_nan=False) + "\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for row in explained:
        deltas = {key: area - row["urgent"] for key, area in row["alone"].items()}
        print(f"{row['scenario_id']}: {row['urgent']} -> {row['pruned_area']} ha, {len(row['plan'])} changes, alone: {deltas}")


if __name__ == "__main__":
    main()
