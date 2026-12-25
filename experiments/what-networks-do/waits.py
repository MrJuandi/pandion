"""Do the networks lose area by waiting? python -m experiments.what-networks-do.waits --help

Waiting is one action and dropping is split among many cells, so the most likely single action can be waiting even when dropping is
more likely. The D-107 networks fly here with the same weights and three ways of choosing: `published` takes the most likely action,
`majority` waits only if waiting is more likely than everything else together, and `never` does not wait with water on board and a
burning cell to attack.
"""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import torch

from experiments.teams.crossplay import _MODELS, NAMES, load, recorded
from pandion.geographic_ppo import make_input_tensorizer
from pandion.geographic_training_env import GeographicTrainingEnv
from pandion.policies import _observed_burning, candidate_cells

WAYS = ("published", "majority", "never")
WAIT = 0  # first action of the frontier mapper


def choose(logits: torch.Tensor, mask: torch.Tensor, way: str, can_attack: bool) -> int:
    """Index of the action flown. ``logits`` and ``mask`` are one-dimensional."""
    valid = torch.where(mask, logits, torch.tensor(-torch.inf))
    best = int(valid.argmax())
    if best != WAIT or int(mask.sum()) == 1 or way == "published" or (way == "majority" and valid.softmax(0)[WAIT] > 0.5) \
            or (way == "never" and not can_attack):
        return best
    others = valid.clone()  # not the probabilities, which can all round to zero
    others[WAIT] = -torch.inf
    return int(others.argmax())


def fly(scenario: dict, name: str, way: str, shared: dict) -> dict:
    env = GeographicTrainingEnv(scenario, drop_bonus_per_cell=0.0, action_mode="frontier")
    observation, done, memory, waits, changed = env.reset(seed=scenario.get("seed")), False, None, 0, 0
    mapper = env.action_mapper()
    tensorizer = make_input_tensorizer(scenario, focus_slots=True, frontier=True, action_features=True, **shared)
    while not done:
        valid = mapper.compute_mask(observation)
        if sum(valid) == 1:
            observation, _, done, _ = env.step_discrete(valid.index(True))
            continue
        logits, _, memory = _MODELS[name].forward(*tensorizer.to_torch(observation), state=memory)
        mask, cells = torch.tensor(valid), observation["fire"]["cells"]
        can_attack = observation["aircraft"]["water_l"] > 0 and any(_observed_burning(cells[r][c]) for r, c in candidate_cells(observation))
        action = choose(logits.reshape(-1), mask, way, can_attack)
        waits += can_attack and action == WAIT
        changed += action != choose(logits.reshape(-1), mask, "published", can_attack)
        observation, _, done, _ = env.step_discrete(action)
    return {"ha": env.replay["affected_area_ha"], "drops": env.replay["aircraft_metrics"]["drops_count"], "waits": waits, "changed": changed}


def task(item: tuple) -> dict:
    scenario, ways, *options = item
    shared = load(scenario, *options)
    with torch.no_grad():
        return {"scenario_id": scenario["scenario_id"], "activation_id": scenario["activation_id"],
                **{way: {name: fly(scenario, name, way, shared) for name in NAMES} for way in ways}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="folder with the D-107 weights, scenarios and imagery")
    parser.add_argument("--scenarios", type=Path, required=True, help="JSON list of scenario ids")
    parser.add_argument("--ways", nargs="+", choices=WAYS, default=list(WAYS))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    flown, *options = recorded(args.runs, json.loads(args.scenarios.read_text(encoding="utf-8")))
    rows = []
    with get_context("spawn").Pool(args.workers) as pool:
        for row in pool.imap_unordered(task, [(scenario, args.ways, *options) for scenario in flown]):
            rows.append(row)
            args.output.with_suffix(".partial").write_text(json.dumps(sorted(rows, key=lambda r: r["scenario_id"]), indent=1), encoding="utf-8")
    args.output.with_suffix(".partial").replace(args.output)
    for way in args.ways:
        each = [sum(row[way][name]["ha"] for row in rows) / len(rows) for name in NAMES]
        print(f"{way:10s} {sum(each) / len(each):7.2f} ha  " + "  ".join(
            f"{name} {ha:.2f} ({sum(row[way][name]['waits'] for row in rows)} waits)" for name, ha in zip(NAMES, each)))


if __name__ == "__main__":
    main()
