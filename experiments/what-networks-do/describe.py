"""Have the networks learned the written rule, or something else? python -m experiments.what-networks-do.describe --help

Each D-107 network flies alone, as always. At every drop the script writes down which cell the other two networks, the finishing
rule and direct attack would have chosen in the same situation, and what the chosen cell is like among the ones available. The
other networks watch every turn, so their memory is the one they would have after the same history.
"""
import argparse
from collections import Counter
import json
from math import hypot
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from experiments.teams.crossplay import _MODELS, NAMES, load, recorded
from pandion.geographic_ppo import make_input_tensorizer
from pandion.geographic_training_env import GeographicTrainingEnv
from pandion.policies import _observed_burning, candidate_cells, choose_order
from pandion.policy_artifact import atomic_write, protect_cli_inputs

RULES = {"finishing rule": "finish_urgent_heuristic", "direct attack": "blind_hold_aware_heuristic"}
TRAITS = ("minutes alight", "brightness", "drops already there", "burning cells within 2", "position along the wind", "flight to it")


def traits(observation: dict, options: list[tuple]) -> np.ndarray:
    """One row per cell, in the order of TRAITS."""
    cells, size = observation["fire"]["cells"], float(observation["cell_size_m"])
    alight = {(r, c) for r, row in enumerate(cells) for c, cell in enumerate(row) if _observed_burning(cell)}
    east, north = observation["midflame_wind_to_m_s"]
    drops, (x, y) = Counter(map(tuple, observation.get("known_burning_drops", []))), observation["aircraft"]["position_m"]
    return np.array([[(observation["time_s"] - (cells[r][c].get("arrival_time_s") or 0.0)) / 60, cells[r][c].get("thermal_byte") or 0, drops[r, c],
                      sum((r + dr, c + dc) in alight for dr in range(-2, 3) for dc in range(-2, 3)) - 1,
                      (c * east + r * north) / (hypot(east, north) or 1.0), hypot(x - c * size, y - r * size)] for r, c in options], float)


def rank(values: np.ndarray, chosen: int) -> list[float]:
    """Share of the other cells below the chosen one, trait by trait: 0.5 is what choosing at random gives."""
    others = np.delete(values, chosen, axis=0)
    return ((others < values[chosen]).mean(0) + 0.5 * (others == values[chosen]).mean(0)).round(4).tolist()


def fly(scenario: dict, pilot: str, shared: dict) -> dict:
    env = GeographicTrainingEnv(scenario, drop_bonus_per_cell=0.0, action_mode="frontier")
    observation, done, memory, drops, waits = env.reset(seed=scenario.get("seed")), False, {}, [], []
    mapper, size = env.action_mapper(), float(scenario["grid"]["cell_size_m"])
    tensorizer = make_input_tensorizer(scenario, focus_slots=True, frontier=True, action_features=True, **shared)

    def target(order: dict) -> tuple | None:
        return tuple(int(round(v / size)) for v in reversed(order["target_m"])) if order["type"] == "DROP" else None

    while not done:
        valid = mapper.compute_mask(observation)
        if sum(valid) == 1:
            observation, _, done, _ = env.step_discrete(valid.index(True))
            continue
        inputs, mask, chosen = tensorizer.to_torch(observation), mapper.to_mask_torch(observation), {}
        for name in NAMES:
            logits, _, memory[name] = _MODELS[name].forward(*inputs, state=memory.get(name))
            action = int(_MODELS[name]._masked(logits, mask).argmax())
            chosen[name] = target(mapper.to_order(action, observation=observation))
            if name == pilot:
                order = action
        cells = [tuple(cell) for cell in candidate_cells(observation)] if observation["aircraft"]["water_l"] > 0 else []
        burning = [(r, c) for r, c in cells if _observed_burning(observation["fire"]["cells"][r][c])]
        mine = chosen[pilot]
        if burning and mine is None:  # the finishing rule never waits here
            waits.append({"minute": round(observation["time_s"] / 60, 2), "options": len(burning), **{f"as {name}": chosen[name] is None for name in NAMES if name != pilot}})
        if mine is not None:
            row = {"minute": round(observation["time_s"] / 60, 2), "burning": mine in burning, "options": len(burning),
                   **{f"as {name}": chosen[name] == mine for name in NAMES if name != pilot}}
            if len(burning) > 1:
                options = [list(cell) for cell in burning]
                rules = {name: target(choose_order(policy, observation, candidates=options)) for name, policy in RULES.items()}
                values = traits(observation, burning)
                row.update({f"as {name}": cell == mine for name, cell in rules.items()}, rules_agree=len(set(rules.values())) == 1,
                           rule_rank=rank(values, burning.index(rules["finishing rule"])))
                if mine in burning:
                    row["rank"] = rank(values, burning.index(mine))
            drops.append(row)
        observation, _, done, _ = env.step_discrete(order)
    return {"ha": env.replay["affected_area_ha"], "waits": waits, "drops": drops}


def task(item: tuple) -> dict:
    scenario, *options = item
    shared = load(scenario, *options)
    with torch.no_grad():
        return {"scenario_id": scenario["scenario_id"], "activation_id": scenario["activation_id"], **{name: fly(scenario, name, shared) for name in NAMES}}


def summarize(rows: list[dict]) -> None:
    drops = [{**drop, "n": n, "pilot": name, "area": row["activation_id"]} for row in rows for name in NAMES for n, drop in enumerate(row[name]["drops"])]
    waits = [wait for row in rows for name in NAMES for wait in row[name]["waits"]]
    also = np.mean([wait[key] for wait in waits for key in wait if key.startswith("as ")]) if waits else 0.0
    print(f"{len(rows)} scenarios, {len(drops)} drops, {100 * np.mean([d['burning'] for d in drops]):.1f} % on burning cells; "
          f"{len(waits)} waits with a burning cell available, {100 * also:.0f} % of them shared by another network")

    def line(label: str, part: list[dict]) -> None:
        part = [d for d in part if d["options"] > 1]
        if not part:
            return
        others = np.mean([d[key] for d in part for key in d if key in {f"as {name}" for name in NAMES}])
        print(f"  {label:27s} {len(part):6d} drops, {np.mean([d['options'] for d in part]):5.1f} burning cells to choose from | same cell as: another network "
              f"{100 * others:3.0f} %, finishing rule {100 * np.mean([d['as finishing rule'] for d in part]):3.0f} %, direct attack "
              f"{100 * np.mean([d['as direct attack'] for d in part]):3.0f} %, at random {100 * np.mean([1 / d['options'] for d in part]):3.0f} %")
    line("all", drops)
    for label, lo, hi in (("drops 1 to 4", 0, 4), ("drops 5 to 12", 4, 12), ("later drops", 12, 999)):
        line(label, [d for d in drops if lo <= d["n"] < hi])
    for label, lo, hi in (("2 to 4 cells", 2, 4), ("5 to 15 cells", 5, 15), ("over 15 cells", 16, 9999)):
        line(label, [d for d in drops if lo <= d["options"] <= hi])
    tried = TRAITS.index("drops already there")  # the rule takes the cell with most drops, so it stands above the middle if any has one
    line("some cell already has drops", [d for d in drops if d["options"] > 1 and d["rule_rank"][tried] > 0.5])
    line("no cell has drops yet", [d for d in drops if d["options"] > 1 and d["rule_rank"][tried] == 0.5])
    line("where the two rules differ", [d for d in drops if d.get("rules_agree") is False])
    print("\n  Place of the chosen cell among the burning ones (0 lowest, 1 highest, 0.5 at random), when there are more than four")
    part = [d for d in drops if d["options"] > 4]
    for k, trait in enumerate(TRAITS):
        apart = [d for d in part if not d["as finishing rule"] and "rank" in d]
        print(f"  {trait:26s} networks {np.mean([d['rank'][k] for d in part if 'rank' in d]):.2f}, finishing rule {np.mean([d['rule_rank'][k] for d in part]):.2f}; "
              f"when they differ: networks {np.mean([d['rank'][k] for d in apart]):.2f}, rule {np.mean([d['rule_rank'][k] for d in apart]):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="folder with the D-107 weights, scenarios and imagery")
    parser.add_argument("--scenarios", type=Path, help="JSON list of scenario ids; not needed to read a finished file again")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protect_cli_inputs(parser, args.output, args.scenarios)
    if args.scenarios:
        if args.output.exists():
            parser.error(f"{args.output} already exists; leave out --scenarios to read it again")
        flown, *options = recorded(args.runs, json.loads(args.scenarios.read_text(encoding="utf-8")))
        with get_context("spawn").Pool(args.workers) as pool:
            atomic_write(args.output, json.dumps(pool.map(task, [(scenario, *options) for scenario in flown], chunksize=1)))
    summarize(json.loads(args.output.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
