"""How low can the burned area go? python -m experiments.ceiling.search --help

A measurement, not a controller. For each scenario it repeats the whole hour many times, wind included, changes one order
at a time and keeps the change if less burns. Nobody could fly the result: it needs to know the future. What it gives is
an area that is known to be reachable. The true minimum is lower or the same, and a controller can also do better than it.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from fcntl import LOCK_EX, LOCK_NB, flock
import json
from multiprocessing import get_context
from pathlib import Path
import random
import time
from typing import BinaryIO

RULES = {"urgent": ("finish_urgent_heuristic", "all"), "direct": ("blind_hold_aware_heuristic", "burning_only")}
RESERVED = ("EMSR592", "EMSR600")
Cell = tuple[int, int]
Plan = dict[int, Cell | None]
DecisionRecorder = Callable[[dict, list[Cell], list[Cell], dict, dict], None]


def order_for(cell: Cell | None, size: float) -> dict:
    """The order of a plan's entry: drop on the cell, or wait if None."""
    return {"type": "HOLD"} if cell is None else {"type": "DROP", "target_m": [cell[1] * size, cell[0] * size]}


def fly(scenario: dict, plan: Plan, rule: str, *, record: DecisionRecorder | None = None,
        flown: list | None = None) -> tuple[float, list]:
    """Fly the rule, except at the decisions of the plan. Returns the area and, for each decision, the available cells and those
    among them that burn.

    A decision is a moment with water on board and at least one cell available; None in the plan means to wait a minute.
    `record` receives each decision: the observation, both lists of cells, the order given and the order of the rule.
    `flown` collects, for each decision, the order given and the order of the rule.
    """
    from pandion.geographic_integrated import geographic_episode
    from pandion.policies import _observed_burning, candidate_cells, choose_order

    options: list = []
    # Without `record` no observation leaves this function, so its unreached cells can share one read-only record: it is
    # made anew for each observation, and faster to build and to search.
    episode = geographic_episode(scenario, rule, record_observations=False, _share_unreached=record is None)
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
                if planned is None or planned in cells:
                    order = order_for(planned, float(observation["cell_size_m"]))
            if cells and (record is not None or flown is not None):
                usual = choose_order(rule, observation, candidates=candidates)
                order = order or usual
                if flown is not None:
                    flown.append((order, usual))
                if record is not None:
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
    orders: list = []  # of the flight of `plan`
    best, options = fly(scenario, {}, rule, flown=orders)
    plan: dict = {}
    size = float(scenario["grid"]["cell_size_m"])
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
        if index < len(orders):
            given, usual = orders[index]
            if (order_for(trial[index], size) if index in trial else usual) == given:
                plan = trial  # the same orders, so the same flight: it need not be flown again to be accepted
                continue
        trial_orders: list = []
        area, seen = fly(scenario, trial, rule, flown=trial_orders)
        if area <= best:  # equal areas are accepted too, to be able to leave a plateau
            if area < best:
                curve.append([n + 1, area])
            best, options, plan, orders = area, seen, trial, trial_orders
    return {"scenario_id": scenario["scenario_id"], "activation_id": scenario["activation_id"], "initial": initial, **flown, "best": best,
            "decisions": len(options), "curve": curve, "plan": {str(k): v for k, v in sorted(plan.items())},
            "seconds": round(time.perf_counter() - start, 1)}


def checkpoint_rows(journal: BinaryIO, output: Path, settings: dict, cases: dict[str, str]) -> dict:
    """Read complete records and discard an unfinished last write."""
    header = journal.readline()
    if not header.endswith(b"\n"):
        if output.exists():
            raise ValueError(f"{output} already exists without a complete resume header; choose a new output")
        journal.seek(0)
        journal.truncate()
        journal.write(json.dumps(settings).encode() + b"\n")
        journal.flush()
        return {}
    saved = json.loads(header)
    if not isinstance(saved, dict):
        raise ValueError("invalid resume header")
    if changed := [key for key, value in settings.items() if saved.get(key) != value]:
        raise ValueError(f"saved search differs in {', '.join(changed)}; choose a new output")
    rows = {}
    while True:
        start = journal.tell()
        line = journal.readline()
        if not line:
            return rows
        if not line.endswith(b"\n"):
            journal.truncate(start)
            return rows
        row = json.loads(line)
        name = row["scenario_id"]
        if name in rows or name not in cases or row["activation_id"] != cases[name]:
            raise ValueError(f"unexpected or duplicate scenario in checkpoint: {name}")
        rows[name] = row


def run_search(args: argparse.Namespace, parser: argparse.ArgumentParser, scenarios: list[dict], journal_path: Path) -> None:
    from pandion.policy_artifact import atomic_write, execution_provenance, file_hash

    provenance = execution_provenance()
    settings = {"tries": args.tries, "seed": args.seed, "fleet": args.fleet,
                "cases": [[s["scenario_id"], s["scenario_hash"]] for s in scenarios],
                "code": [file_hash(__file__), provenance["source_sha256"]],
                "runtime": [provenance["python"], provenance["packages"]]}
    cases = {s["scenario_id"]: s["activation_id"] for s in scenarios}
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    with journal_path.open("a+b") as journal:
        try:
            flock(journal, LOCK_EX | LOCK_NB)
            journal.seek(0)
            rows = checkpoint_rows(journal, args.output, settings, cases)
        except BlockingIOError:
            parser.error(f"{journal_path}: a search is already writing this checkpoint")
        except (ValueError, KeyError, TypeError) as exc:
            parser.error(f"{journal_path}: cannot resume: {exc}")

        def publish() -> None:
            atomic_write(args.output, json.dumps([rows[key] for key in sorted(rows)], indent=1))

        if rows:
            publish()  # a stop could have fallen between saving a row and publishing it
        jobs = [(s, args.tries, args.seed) for s in scenarios if s["scenario_id"] not in rows]
        if not jobs:
            return
        with get_context("spawn").Pool(args.workers) as pool:
            for row in pool.imap_unordered(search, jobs):
                journal.write(json.dumps(row).encode() + b"\n")
                journal.flush()
                rows[row["scenario_id"]] = row
                publish()
                print(len(rows), "/", len(scenarios), row["scenario_id"], f"direct {row['direct']} urgent {row['urgent']} "
                      f"best {row['best']} in {row['seconds']} s", flush=True)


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
    parser.add_argument("--output", type=Path, required=True, help="JSON results; rerun with the same path to resume")
    args = parser.parse_args()
    from pandion.policy_artifact import protect_cli_inputs

    output = args.output.resolve()
    journal = output.with_name(output.name + ".resume.jsonl")
    protect_cli_inputs(parser, output, args.growing, args.family / "manifest.json", journal)
    protect_cli_inputs(parser, journal, args.growing, args.family / "manifest.json")
    if output.exists() and not journal.is_file():
        parser.error(f"{output} already exists without a resume checkpoint; choose a new output")
    if any(name.startswith(RESERVED) for name in args.activations):
        parser.error("the reserved fires are not flown")
    wanted = set(json.loads(args.growing.read_text())) if args.growing else None
    scenarios = load_scenarios(args.family, args.fleet, lambda s: s["activation_id"].startswith(tuple(args.activations))
                               and (wanted is None or s["scenario_id"] in wanted))
    scenarios = sorted(scenarios, key=lambda s: s["scenario_id"])[::args.every]
    run_search(args, parser, scenarios, journal)


if __name__ == "__main__":
    main()
