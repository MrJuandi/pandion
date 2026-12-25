"""How low can the burned area go? python -m experiments.ceiling.search --help

A measurement, not a controller. For each scenario it repeats the whole hour many times, wind included, changes one order
at a time and keeps the change if less burns. Nobody could fly the result: it needs to know the future. What it gives is
an area that is possible, so the distance to it is the most that a better controller could be shown to gain. The true
minimum can be lower still.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import random
import time

RULES = {"urgent": ("finish_urgent_heuristic", "all"), "direct": ("blind_hold_aware_heuristic", "burning_only")}
RESERVED = ("EMSR592", "EMSR600")


def fly(scenario: dict, plan: dict[int, tuple[int, int] | None], rule: str) -> tuple[float, list[tuple[list, list]]]:
    """Fly the rule, except at the decisions of the plan. Returns the area and, for each decision, the available cells and those
    among them that burn.

    A decision is a moment with water on board and at least one cell available; None in the plan means to wait a minute.
    """
    from pandion.geographic_integrated import geographic_episode
    from pandion.policies import _observed_burning, candidate_cells, choose_order

    options: list = []
    episode = geographic_episode(scenario, rule, record_observations=False)
    observation = next(episode)[0]
    try:
        while True:
            cells = [tuple(cell) for cell in candidate_cells(observation)] if observation["aircraft"]["water_l"] > 0 else []
            order = None
            if cells:
                planned = plan.get(len(options), "rule")
                seen = observation["fire"]["cells"]
                options.append((cells, [cell for cell in cells if _observed_burning(seen[cell[0]][cell[1]])]))
                if planned is None:
                    order = {"type": "HOLD"}
                elif planned in cells:
                    size = float(observation["cell_size_m"])
                    order = {"type": "DROP", "target_m": [planned[1] * size, planned[0] * size]}
            observation = episode.send(order or choose_order(rule, observation, candidates=[list(cell) for cell in cells] or None))[0]
    except StopIteration as finished:
        return finished.value["affected_area_ha"], options


def search(job: tuple) -> dict:
    scenario, tries, seed = job
    start, rng = time.perf_counter(), random.Random(f"{scenario['scenario_id']}:{seed}")
    flown = {name: fly({**scenario, "water_model": {**scenario["water_model"], "candidates": candidates}}, {}, rule)[0]
             for name, (rule, candidates) in RULES.items()}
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
    from pandion.geographic_ppo import load_geographic_split, with_fleet, with_water_model
    from pandion.policy_artifact import protect_cli_inputs

    protect_cli_inputs(parser, args.output, args.growing)
    if any(name.startswith(RESERVED) for name in args.activations):
        parser.error("the reserved fires are not flown")
    wanted = set(json.loads(args.growing.read_text())) if args.growing else None
    scenarios = [s for split in ("development", "validation") for s in load_geographic_split(split, args.family)
                 if s["activation_id"].startswith(tuple(args.activations)) and (wanted is None or s["scenario_id"] in wanted)]
    scenarios = with_water_model(with_fleet(scenarios, args.fleet), {"burning_cells": True, "max_stacked_drops": None})
    scenarios = sorted(scenarios, key=lambda s: s["scenario_id"])[::args.every]
    rows = []
    with get_context("spawn").Pool(args.workers) as pool:
        for row in pool.imap_unordered(search, [(s, args.tries, args.seed) for s in scenarios]):
            rows.append(row)
            args.output.write_text(json.dumps(sorted(rows, key=lambda r: r["scenario_id"]), indent=1), encoding="utf-8")
            print(len(rows), "/", len(scenarios), row["scenario_id"], f"direct {row['direct']} urgent {row['urgent']} best {row['best']} "
                  f"in {row['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
