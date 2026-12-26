"""Fly the three D-107 networks deciding together: python fly.py --help.

At each decision every network looks at the map in several of its eight orientations (turned and
mirrored), the probabilities of each cell are averaged, and the most probable order is given. No
training, no rule and no simulation. A lone network that looks only at the original map repeats the
published flights.
"""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import time

import torch

from pandion.augmentation import NUM_TRANSFORMS, augment_scenario, transform_cell, turn_observation
from pandion.geographic_ppo import build_policy_model, load_geographic_split, make_input_tensorizer, with_fleet, with_water_model
from pandion.geographic_training_env import GeographicTrainingEnv
from pandion.policy_artifact import atomic_write, inference_config

ALL = tuple(range(NUM_TRANSFORMS))
TEAMS = {  # name: (networks, orientations)
    "v1": (("v1",), (0,)), "v2": (("v2",), (0,)), "v3": (("v3",), (0,)),
    "three": (("v1", "v2", "v3"), (0,)),
    "v1_turned": (("v1",), ALL), "v2_turned": (("v2",), ALL), "v3_turned": (("v3",), ALL),
    "three_turned": (("v1", "v2", "v3"), ALL),
}
_MODELS: dict = {}


def fly(scenario: dict, models: list, turns: tuple, shared: dict) -> dict:
    env = GeographicTrainingEnv(scenario, drop_bonus_per_cell=0.0, action_mode="frontier")
    observation, done = env.reset(seed=scenario.get("seed")), False
    mapper, rows, cols = env.action_mapper(), scenario["grid"]["rows"], scenario["grid"]["cols"]
    tensorizers = [make_input_tensorizer(augment_scenario(scenario, t), focus_slots=True, frontier=True, action_features=True, **shared)
                   for t in turns]
    states, decisions = [None] * len(models), 0
    while not done:
        valid = mapper.compute_mask(observation)
        if sum(valid) == 1:  # as in training: no decision, no query
            observation, _, done, _ = env.step_discrete(valid.index(True))
            continue
        views = [turn_observation(observation, t) for t in turns]
        inputs = [torch.cat(parts) for parts in zip(*(tensorizer.to_torch(view) for tensorizer, view in zip(tensorizers, views)))]
        masks = torch.cat([mapper.to_mask_torch(view) for view in views])
        votes = torch.zeros(masks.shape)
        for k, model in enumerate(models):
            logits, _, states[k] = model.forward(*inputs, state=states[k])
            votes += torch.softmax(model._masked(logits, masks), dim=-1)
        total = votes[:, :2].sum(dim=0).tolist() + [0.0] * (len(valid) - 2)
        index = {cell: i for i, cell in mapper.targets(observation).items()}
        for v, t in enumerate(turns):
            # The simulator lists the cells row by row, so each orientation numbers them differently.
            turned = {tuple(cell): i for i, cell in mapper.targets(views[v]).items()}
            for cell, i in index.items():
                seen = turned.get(transform_cell(*cell, t, rows, cols))
                total[i] += float(votes[v, seen]) if seen is not None else 0.0
        decisions += 1
        observation, _, done, _ = env.step_discrete(max((i for i, ok in enumerate(valid) if ok), key=lambda i: total[i]))
    replay = env.replay
    return {"ha": replay["affected_area_ha"], "drops": replay["aircraft_metrics"]["drops_count"], "decisions": decisions,
            "truncated": env.frontier_truncated_decisions}


def task(item: tuple) -> dict:
    scenario, report, weights, imagery, teams = item
    torch.set_num_threads(1)
    config = inference_config(report)
    shared = {"input_mode": config["input_mode"], "imagery_dir": imagery, "include_ros": config["include_ros"],
              "include_thermal": config["include_thermal"], "measured_intensity": bool(config.get("measured_intensity", False)),
              **{key: config.get(key) for key in ("learned_speed", "learned_hold", "learned_burn")},
              "target_state": bool(config.get("target_state"))}
    row = {"scenario_id": scenario["scenario_id"], "activation_id": scenario["activation_id"]}
    for path in weights.values():
        if path not in _MODELS:
            model = build_policy_model(scenario, action_mode=config["action_mode"], recurrent=config["recurrent"],
                                       slot_features=bool(config["slot_features"]), drop_distances=tuple(config["drop_distances"]),
                                       action_features=bool(config["action_features"]), action_skip=bool(config["action_skip"]), **shared)
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            _MODELS[path] = model.eval()
    with torch.no_grad():
        for name in teams:
            start = time.perf_counter()
            members, turns = TEAMS[name]
            row[name] = fly(scenario, [_MODELS[weights[member]] for member in members], turns, shared)
            row[name]["seconds"] = round(time.perf_counter() - start, 2)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="folder with the D-107 weights, scenarios and imagery")
    parser.add_argument("--activations", nargs="+", required=True, help="activation prefixes, e.g. EMSR837 EMSR590")
    parser.add_argument("--teams", nargs="+", choices=TEAMS, default=list(TEAMS))
    parser.add_argument("--every", type=int, default=1, help="fly one of every N scenarios")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(name.startswith(("EMSR592", "EMSR600")) for name in args.activations):
        parser.error("the reserved fires are not flown")
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    source = args.runs / "geographic-free-water-20261126"
    report = json.loads((source / "v1.json").read_text(encoding="utf-8"))
    report.update({key: str(source / Path(report[key]).name) for key in ("learned_speed", "learned_hold", "learned_burn")})
    weights = {name: source / f"{name}.pt" for name in ("v1", "v2", "v3")}
    family = args.runs / "geographic-multi-ignition-family-d73-20261006"
    scenarios = [s for split in ("development", "validation") for s in load_geographic_split(split, family)
                 if s["activation_id"].startswith(tuple(args.activations))]
    scenarios = with_water_model(with_fleet(scenarios, report["fleet_size"]), report["water_model"])
    scenarios = sorted(scenarios, key=lambda s: s["scenario_id"])[::args.every]
    items = [(s, report, weights, args.runs / "geographic-imagery-s2-d73-px4-20261006", args.teams) for s in scenarios]
    rows = []
    with get_context("spawn").Pool(args.workers) as pool:
        for row in pool.imap_unordered(task, items):
            rows.append(row)
            atomic_write(args.output, json.dumps(sorted(rows, key=lambda r: r["scenario_id"]), indent=1))
            print(len(rows), "/", len(items), row["scenario_id"], *(f"{name} {row[name]['ha']}" for name in args.teams), flush=True)


if __name__ == "__main__":
    main()
