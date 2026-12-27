"""How low can the burned area go? python -m experiments.ceiling.search --help

A measurement, not a controller. For each scenario it repeats the whole hour many times, wind included, changes one order
at a time and keeps the change if less burns. Nobody could fly the result: it needs to know the future. What it gives is
an area that is known to be reachable. The true minimum is lower or the same, and a controller can also do better than it.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from multiprocessing import get_context
from pathlib import Path
import random
import time

RULES = {"urgent": ("finish_urgent_heuristic", "all"), "direct": ("blind_hold_aware_heuristic", "burning_only")}
RESERVED = ("EMSR592", "EMSR600")
Cell = tuple[int, int]
Plan = dict[int, Cell | None]
DecisionRecorder = Callable[[dict, list[Cell], list[Cell], dict, dict], None]


def fly(scenario: dict, plan: Plan, rule: str, *, record: DecisionRecorder | None = None) -> tuple[float, list]:
    """Fly the rule, except at the decisions of the plan. Returns the area and, for each decision, the available cells and those
    among them that burn.

    A decision is a moment with water on board and at least one cell available; None in the plan means to wait a minute.
    `record` receives each decision: the observation, both lists of cells, the order given and the order of the rule.
    """
    from pandion.geographic_integrated import geographic_episode
    from pandion.policies import _observed_burning, candidate_cells, choose_order

    options: list = []
    episode = geographic_episode(scenario, rule, record_observations=False)
    observation = next(episode)[0]
    try:
        while True:
            cells = [tuple(cell) for cell in candidate_cells(observation)] if observation["aircraft"]["water_l"] > 0 else []
            candidates = [list(cell) for cell in cells] or None
            order = None
            if cells:
                planned = plan.get(len(options), "rule")
                seen = observation["fire"]["cells"]
                burning = [cell for cell in cells if _observed_burning(seen[cell[0]][cell[1]])]
                options.append((cells, burning))
                if planned is None:
                    order = {"type": "HOLD"}
                elif planned in cells:
                    size = float(observation["cell_size_m"])
                    order = {"type": "DROP", "target_m": [planned[1] * size, planned[0] * size]}
            if record is not None and cells:
                usual = choose_order(rule, observation, candidates=candidates)
                order = order or usual
                record(observation, cells, burning, order, usual)
            observation = episode.send(order or choose_order(rule, observation, candidates=candidates))[0]
    except StopIteration as finished:
        return finished.value["affected_area_ha"], options


def fly_rule(scenario: dict, name: str) -> float:
    """The area that a rule of RULES burns, with the targets that rule may choose."""
    rule, candidates = RULES[name]
    return fly({**scenario, "water_model": {**scenario["water_model"], "candidates": candidates}}, {}, rule)[0]


def load_scenarios(family: Path, fleet: int, select: Callable[[dict], bool]) -> list[dict]:
    """The chosen development and validation scenarios with the water model of D-107, never a reserved fire."""
    from pandion.geographic_split import load_geographic_split, with_fleet, with_water_model

    scenarios = [s for split in ("development", "validation") for s in load_geographic_split(split, family)
                 if select(s) and not s["activation_id"].startswith(RESERVED)]
    return with_water_model(with_fleet(scenarios, fleet), {"burning_cells": True, "max_stacked_drops": None})


def search(job: tuple) -> dict:
    scenario, tries, seed = job
    start, rng = time.perf_counter(), random.Random(f"{scenario['scenario_id']}:{seed}")
    flown = {name: fly_rule(scenario, name) for name in RULES}
    rule, curve = RULES["urgent"][0], []
    best, options = fly(scenario, {}, rule)
    plan: dict = {}
    initial = sum(map(sum, scenario["fire"]["burn_mask"])) * scenario["grid"]["cell_size_m"] ** 2 / 1e4
    for n in range(tries):
        if best <= initial or not options:
            break
        trial = dict(plan)
        index = rng.randrange(len(options))
        if index in trial and rng.random() < 0.3:
            del trial[index]
        else:
            cells, burning = options[index]
            trial[index] = None if rng.random() < 0.05 else rng.choice(burning if burning and rng.random() < 0.8 else cells)
        area, seen = fly(scenario, trial, rule)
        if area <= best:  # equal areas are accepted too, to be able to leave a plateau
            if area < best:
                curve.append([n + 1, area])
            best, options, plan = area, seen, trial
    return {"scenario_id": scenario["scenario_id"], "activation_id": scenario["activation_id"], "initial": initial, **flown, "best": best,
            "decisions": len(options), "curve": curve, "plan": {str(k): v for k, v in sorted(plan.items())},
            "seconds": round(time.perf_counter() - start, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", type=Path, required=True, help="folder of the scenario family")
    parser.add_argument("--activations", nargs="+", required=True)
    parser.add_argument("--growing", type=Path, help="JSON list of scenario ids; the others are skipped")
    parser.add_argument("--tries", type=int, default=300)
    parser.add_argument("--fleet", type=int, default=2, help="aircraft that fly, all from the usual start")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from pandion.policy_artifact import atomic_write, protect_cli_inputs

    protect_cli_inputs(parser, args.output, args.growing)
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    if any(name.startswith(RESERVED) for name in args.activations):
        parser.error("the reserved fires are not flown")
    wanted = set(json.loads(args.growing.read_text())) if args.growing else None
    scenarios = load_scenarios(args.family, args.fleet, lambda s: s["activation_id"].startswith(tuple(args.activations))
                               and (wanted is None or s["scenario_id"] in wanted))
    scenarios = sorted(scenarios, key=lambda s: s["scenario_id"])[::args.every]
    rows = []
    with get_context("spawn").Pool(args.workers) as pool:
        for row in pool.imap_unordered(search, [(s, args.tries, args.seed) for s in scenarios]):
            rows.append(row)
            atomic_write(args.output, json.dumps(sorted(rows, key=lambda r: r["scenario_id"]), indent=1))
            print(len(rows), "/", len(scenarios), row["scenario_id"], f"direct {row['direct']} urgent {row['urgent']} best {row['best']} "
                  f"in {row['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
