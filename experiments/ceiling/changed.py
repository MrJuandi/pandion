"""Do the best plans need the exact future? python -m experiments.ceiling.changed --help

Flies the plans of search.py, without the changes that do not help, in hours a little different from the one they were searched
in, and the finishing rule in the same hours. A measurement of the plans, not a controller.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from math import cos, radians, sin
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from pandion.policy_artifact import atomic_write, protect_cli_inputs

from .explain import decode_plan, match_scenarios, read_rows, simplify
from .search import RULES, fly, load_scenarios

# Wind speed, degrees the wind turns to the left, and moisture of the dead fuel, as factors of the original.
CHANGES = {"wind_x0.9": (0.9, 0, 1), "wind_x1.1": (1.1, 0, 1), "wind_10_left": (1, 10, 1), "wind_10_right": (1, -10, 1),
           "dry_x0.9": (1, 0, 0.9), "dry_x1.1": (1, 0, 1.1)}


def change(scenario: dict, name: str) -> dict:
    """A copy of the scenario with one change of CHANGES during the whole hour."""
    return changed_hour(scenario, *CHANGES[name])


def changed_hour(scenario: dict, speed: float, left: float, dead: float) -> dict:
    """A copy with the wind ``speed`` times as strong and turned ``left`` degrees, and the dead fuel ``dead`` times as moist."""
    result = deepcopy(scenario)
    fire, forcing = result["fire"], (result.get("environment") or {}).get("forcing") or []
    for record, key in [(fire, "wind_to_m_s"), *((interval, "midflame_wind_to_m_s") for interval in forcing)]:
        if key in record:
            east, north = record[key]
            record[key] = [speed * (east * cos(radians(left)) - north * sin(radians(left))),
                           speed * (east * sin(radians(left)) + north * cos(radians(left)))]
        if "moisture" in record:
            record["moisture"] = {k: v * dead if k.startswith("dead_") else v for k, v in record["moisture"].items()}
        station = record.get("station_weather") or {}
        if left and station.get("wind_from_deg") is not None:
            station["wind_from_deg"] = (station["wind_from_deg"] - left) % 360
    result.pop("scenario_hash", None)
    return result


def compare(job: tuple[dict, dict]) -> dict:
    """Areas of the rule and of the plan in the original hour and in each changed one."""
    scenario, row = job
    rule = RULES["urgent"][0]
    plan = simplify(scenario, decode_plan(row), rule, row["best"])
    hours = {"original": scenario, **{name: change(scenario, name) for name in CHANGES}}
    areas = {name: [fly(hour, {}, rule)[0], fly(hour, plan, rule)[0]] for name, hour in hours.items()}
    if areas["original"][0] != row["urgent"] or areas["original"][1] > row["best"]:
        raise ValueError(f"{row['scenario_id']}: the original hour does not repeat the recorded areas")
    return {"scenario_id": row["scenario_id"], "activation_id": row["activation_id"], "changes": len(plan), "areas": areas}


def summarize(rows: list[dict], draws: int = 10000) -> dict:
    """Hectares that the plans gain over the rule in each hour, and the share of the original gain kept in the changed ones."""
    names = ["original", *CHANGES]
    areas = sorted({row["activation_id"] for row in rows})
    gains = np.array([[row["areas"][name][0] - row["areas"][name][1] for name in names] for row in rows], float)
    where = np.array([areas.index(row["activation_id"]) for row in rows])
    sums = np.array([gains[where == i].sum(0) for i in range(len(areas))])
    picks = np.random.default_rng(0).integers(0, len(areas), (draws, len(areas)))
    drawn = sums[picks].sum(1)

    def share(total):
        return total[..., 1:].mean(-1) / total[..., 0]
    return {"scenarios": len(rows), "areas": len(areas), "gain_ha": dict(zip(names, gains.mean(0).round(3).tolist())),
            "share_kept": round(float(share(sums.sum(0))), 3), "interval": np.percentile(share(drawn), [2.5, 97.5]).round(3).tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", type=Path, required=True, help="folder of the scenario family used for the search")
    parser.add_argument("--input", type=Path, required=True, help="search results JSON")
    parser.add_argument("--fleet", type=int, default=2, help="same fleet size used for the search")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protect_cli_inputs(parser, args.output, args.input)
    if args.output.resolve().is_relative_to(args.family.resolve()):
        parser.error("--output must be outside the scenario family")
    try:
        rows = {sid: row for sid, row in read_rows(args.input).items() if row["best"] < row["urgent"]}
        if not rows:
            parser.error("no plan of the input beats the finishing rule")
        jobs = match_scenarios(load_scenarios(args.family, args.fleet, lambda s: s["scenario_id"] in rows), rows)
        with get_context("spawn").Pool(args.workers) as pool:
            flown = pool.map(compare, jobs, chunksize=1)
        result = {**summarize(flown), "rows": flown}
        atomic_write(args.output, json.dumps(result, indent=1, allow_nan=False) + "\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=1))


if __name__ == "__main__":
    main()
