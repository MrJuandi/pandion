"""Do the two aircraft need the same brain? No training: python -m experiments.teams.crossplay --help.

The three D-107 networks were trained apart, each flying both aircraft. Here they fly mixed (a different network in each
aircraft) and blind (the same network, which is not told where the other aircraft is or where it is going). The networks
have a memory that in training received the turns of both aircraft, so here too each one watches every turn and answers its own.
"""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import torch

from pandion.geographic_ppo import build_policy_model, load_geographic_split, make_input_tensorizer, with_fleet, with_water_model
from pandion.policy_artifact import atomic_write, inference_config, protect_cli_inputs
from pandion.team_model import team_env

NAMES = ("v1", "v2", "v3")
CREWS = {**{f"{a}+{b}": (a, b, False) for a in NAMES for b in NAMES}, **{f"{a} blind": (a, a, True) for a in NAMES}}
_MODELS: dict = {}


def fly(scenario: dict, crew: tuple, blind: bool, shared: dict) -> dict:
    env = team_env(blind)(scenario, drop_bonus_per_cell=0.0, action_mode="frontier")
    observation, done, turns = env.reset(seed=scenario.get("seed")), False, [0, 0]
    mapper, memory = env.action_mapper(), {}
    tensorizer = make_input_tensorizer(scenario, focus_slots=True, frontier=True, action_features=True, **shared,
                                       **({"blind_team": True} if blind else {}))
    while not done:
        valid = mapper.compute_mask(observation)
        if sum(valid) == 1:  # as in training: no decision, no query
            observation, _, done, _ = env.step_discrete(valid.index(True))
            continue
        inputs, pilot = tensorizer.to_torch(observation), crew[observation["aircraft_index"]]
        logits = {}
        for name in set(crew):
            logits[name], _, memory[name] = _MODELS[name].forward(*inputs, state=memory.get(name))
        turns[observation["aircraft_index"]] += 1
        masked = _MODELS[pilot]._masked(logits[pilot], mapper.to_mask_torch(observation))
        observation, _, done, _ = env.step_discrete(int(masked.argmax()))
    return {"ha": env.replay["affected_area_ha"], "drops": env.replay["aircraft_metrics"]["drops_count"], "decisions": turns}


def load(scenario: dict, report: dict, weights: dict, imagery: Path) -> dict:
    """Build the networks once per process. Returns the input options they share."""
    torch.set_num_threads(1)
    config = inference_config(report)
    shared = {"input_mode": config["input_mode"], "imagery_dir": imagery, "include_ros": config["include_ros"],
              "include_thermal": config["include_thermal"], "measured_intensity": bool(config.get("measured_intensity", False)),
              **{key: config.get(key) for key in ("learned_speed", "learned_hold", "learned_burn")},
              "target_state": bool(config.get("target_state"))}
    for name, path in weights.items():
        if name not in _MODELS:
            model = build_policy_model(scenario, action_mode=config["action_mode"], recurrent=config["recurrent"],
                                       slot_features=bool(config["slot_features"]), drop_distances=tuple(config["drop_distances"]),
                                       action_features=bool(config["action_features"]), action_skip=bool(config["action_skip"]), **shared)
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            _MODELS[name] = model.eval()
    return shared


def task(item: tuple) -> dict:
    scenario, report, weights, imagery, crews = item
    shared = load(scenario, report, weights, imagery)
    row = {"scenario_id": scenario["scenario_id"], "activation_id": scenario["activation_id"]}
    with torch.no_grad():
        for name in crews:
            first, second, blind = CREWS[name]
            row[name] = fly(scenario, (first, second), blind, shared)
    return row


def recorded(runs: Path, wanted: list[str]) -> tuple[list[dict], dict, dict, Path]:
    """The scenarios as the D-107 networks fly them, their report, their weights and the images."""
    source = runs / "geographic-free-water-20261126"
    report = json.loads((source / "v1.json").read_text(encoding="utf-8"))
    report.update({key: str(source / Path(report[key]).name) for key in ("learned_speed", "learned_hold", "learned_burn")})
    family = runs / "geographic-multi-ignition-family-d73-20261006"
    scenarios = {s["scenario_id"]: s for split in ("development", "validation") for s in load_geographic_split(split, family)}
    if any(scenarios[i]["activation_id"].startswith(("EMSR592", "EMSR600")) for i in wanted):
        raise ValueError("the reserved fires are not flown")
    flown = with_water_model(with_fleet([scenarios[i] for i in wanted], report["fleet_size"]), report["water_model"])
    return flown, report, {name: source / f"{name}.pt" for name in NAMES}, runs / "geographic-imagery-s2-d73-px4-20261006"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="folder with the D-107 weights, scenarios and imagery")
    parser.add_argument("--scenarios", type=Path, required=True, help="JSON list of scenario ids")
    parser.add_argument("--crews", nargs="+", choices=CREWS, default=list(CREWS))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protect_cli_inputs(parser, args.output, args.scenarios)
    wanted = json.loads(args.scenarios.read_text(encoding="utf-8"))
    rows = {row["scenario_id"]: row for row in json.loads(args.output.read_text(encoding="utf-8"))} if args.output.exists() else {}
    missing = {i: [crew for crew in args.crews if crew not in rows.get(i, {})] for i in wanted}  # continue after a stop
    flown, *options = recorded(args.runs, [i for i in wanted if missing[i]])
    items = [(scenario, *options, missing[scenario["scenario_id"]]) for scenario in flown]
    with get_context("spawn").Pool(args.workers) as pool:
        for count, row in enumerate(pool.imap_unordered(task, items), 1):
            name = row["scenario_id"]
            rows[name] = {**rows.get(name, {}), **row}
            atomic_write(args.output, json.dumps([rows[key] for key in sorted(rows)], indent=1))
            print(count, "/", len(items), name, *(f"{crew} {row[crew]['ha']}" for crew in missing[name]), flush=True)


if __name__ == "__main__":
    main()
