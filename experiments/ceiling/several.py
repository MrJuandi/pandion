"""What can fixed orders gain without the exact weather? python -m experiments.ceiling.several --help

The search of search.py, but a change is kept if the MEAN of several possible hours does not get worse: the recorded one and others with
wind and dead fuel moisture drawn at random. The plan then flies the six hours of changed.py, which the search did not see, beside the
finishing rule and beside a plan searched only in the recorded hour with the same number of tries.
It is still a measurement and not a controller: the plan knows the terrain and the fires, and comes from flying the hour many times.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import random

import numpy as np

from pandion.policy_artifact import atomic_write, protect_cli_inputs

from .changed import CHANGES, change, changed_hour
from .search import RULES, Plan, fly, load_scenarios

RULE = RULES["urgent"][0]
DRAWN_HOURS = 4  # besides the recorded one


def drawn_hours(scenario: dict) -> list[dict]:
    """Possible hours: wind up to 10 % and 10 degrees different, dead fuel moisture up to 10 % different."""
    rng = random.Random(f"{scenario['scenario_id']}:hours")
    return [changed_hour(scenario, rng.uniform(0.9, 1.1), rng.uniform(-10, 10), rng.uniform(0.9, 1.1)) for _ in range(DRAWN_HOURS)]


def search_hours(hours: list[dict], tries: int, seed: str) -> Plan:
    """The plan with the smallest mean area found in ``hours``, without the changes that do not help. The first hour offers the cells."""
    rng = random.Random(seed)

    def burn(plan: Plan) -> tuple[float, list]:
        flown = [fly(hour, plan, RULE) for hour in hours]
        return sum(area for area, _ in flown) / len(flown), flown[0][1]

    plan: Plan = {}
    best, options = burn(plan)
    for _ in range(tries):
        if not options:
            break
        trial = dict(plan)
        index = rng.randrange(len(options))
        if index in trial and rng.random() < 0.3:
            del trial[index]
        else:
            cells, burning = options[index]
            trial[index] = None if rng.random() < 0.05 else rng.choice(burning if burning and rng.random() < 0.8 else cells)
        area, seen = burn(trial)
        if area <= best:
            best, options, plan = area, seen, trial
    while True:
        count = len(plan)
        for index in sorted(plan, reverse=True):
            fewer = {key: cell for key, cell in plan.items() if key != index}
            if burn(fewer)[0] <= best:
                plan = fewer
        if len(plan) == count:
            return plan


def compare(job: tuple[dict, int]) -> dict:
    scenario, tries = job
    name = scenario["scenario_id"]
    plans = {"rule": {}, "one hour": search_hours([scenario], tries, name),
             "several hours": search_hours([scenario, *drawn_hours(scenario)], tries, name)}
    hours = {"recorded": scenario, **{change_name: change(scenario, change_name) for change_name in CHANGES}}
    return {"scenario_id": name, "activation_id": scenario["activation_id"], "changes": {key: len(plan) for key, plan in plans.items()},
            "plans": {key: {str(index): cell for index, cell in sorted(plan.items())} for key, plan in plans.items()},
            "areas": {key: {who: fly(hour, plan, RULE)[0] for who, plan in plans.items()} for key, hour in hours.items()}}


def summarize(rows: list[dict], draws: int = 10000) -> dict:
    """Mean differences in the recorded hour and in the unseen ones; intervals resample whole incidents."""
    groups = np.array([row["activation_id"].split("_")[0] for row in rows])
    names = sorted(set(groups))
    pick = np.random.default_rng(0).integers(0, len(names), (draws, len(names)))

    def difference(hours: list[str], who: str, reference: str) -> dict:
        values = np.array([np.mean([row["areas"][hour][who] - row["areas"][hour][reference] for hour in hours]) for row in rows])
        sums = np.array([[values[groups == name].sum(), (groups == name).sum()] for name in names])[pick].sum(1)
        return {"mean": round(float(values.mean()), 2), "interval": np.percentile(sums[:, 0] / sums[:, 1], [2.5, 97.5]).round(2).tolist()}

    result: dict = {"scenarios": len(rows), "incidents": len(names)}
    for label, hours in (("recorded hour", ["recorded"]), ("unseen hours", list(CHANGES))):
        result[label] = {"rule_ha": round(float(np.mean([row["areas"][hour]["rule"] for row in rows for hour in hours])), 2),
                         **{f"{who} - {reference}": difference(hours, who, reference) for who, reference in
                            (("one hour", "rule"), ("several hours", "rule"), ("several hours", "one hour"))}}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", type=Path, required=True, help="folder of the scenario family")
    parser.add_argument("--scenarios", type=Path, required=True, help="JSON list of scenario ids")
    parser.add_argument("--tries", type=int, default=500)
    parser.add_argument("--fleet", type=int, default=2)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protect_cli_inputs(parser, args.output, args.scenarios)
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    wanted = json.loads(args.scenarios.read_text(encoding="utf-8"))
    by_id = {s["scenario_id"]: s for s in load_scenarios(args.family, args.fleet, lambda s: s["scenario_id"] in wanted)}
    if missing := sorted(set(wanted) - set(by_id)):
        parser.error(f"unknown or reserved scenarios: {missing[:5]}")
    rows: list[dict] = []
    with get_context("spawn").Pool(args.workers) as pool:
        for row in pool.imap_unordered(compare, [(by_id[name], args.tries) for name in wanted]):
            rows.append(row)
            atomic_write(args.output, json.dumps({**summarize(rows), "rows": rows}, indent=1))
            print(len(rows), "/", len(wanted), row["scenario_id"], row["areas"]["recorded"], flush=True)
    print(json.dumps(summarize(rows), indent=1))


if __name__ == "__main__":
    main()
