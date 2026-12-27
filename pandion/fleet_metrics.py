"""Audit aircraft activity on finished geographic replays."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, median

_PHASES = ("to_target_s", "to_water_s", "refilling_s", "holding_s")
_MODELS: dict = {}


def _cell(target: list[float], cell_size: float) -> tuple[int, int]:
    x, y = target
    return round(y / cell_size), round(x / cell_size)


def _elapsed(start: float, end: float, cutoff: float) -> float:
    return max(0.0, min(end, cutoff) - max(start, 0.0))


def fleet_metrics(replay: dict) -> dict:
    """Measure aircraft activity using replay timestamps and target cells.

    A repeat is not waste by itself: strong fronts can need up to three drops.
    A refill ending within 0.01 s of the horizon can differ from the fleet-wide
    replay count because the recorded completion time is rounded.
    """
    horizon = replay["horizon_s"]
    pending = replay.get("pending_observation")
    cutoff = min(horizon, pending["time_s"]) if pending is not None else horizon
    cell_size = replay["grid"]["cell_size_m"]
    aircraft = {}
    loss_times = {}
    for state in sorted(replay["aircraft_initial_state"], key=lambda state: state["index"]):
        index = state["index"]
        lost_at = state.get("lost_at_s")
        if lost_at is not None:
            loss_times[index] = lost_at
        aircraft[index] = {
            "aircraft_index": index, "drops": 0, "refills": 0, "holds": 0, "first_drop_s": None,
            **dict.fromkeys(_PHASES, 0.0), "lost_s": 0.0 if lost_at is None else _elapsed(lost_at, horizon, cutoff),
        }

    drop_orders = defaultdict(deque)
    for decision in sorted(replay["decisions"], key=lambda decision: decision["decision_time_s"]):
        index = decision.get("aircraft_index", 0)
        craft = aircraft[index]
        start, end = decision["decision_time_s"], decision["completed_at_s"]
        lost_at = loss_times.get(index)
        # A mission ending at the loss shares the exact boundary used by lost_s.
        phase_end = lost_at if lost_at is not None and end == round(lost_at, 2) else end
        order = decision["order"]
        if order["type"] == "DROP":
            cell = _cell(order["target_m"], cell_size)
            drop_orders[index, end].append((start, cell))
            craft["to_target_s"] += _elapsed(start, phase_end, cutoff)
        elif order["type"] == "RETURN_TO_REFILL":
            service_start = min(phase_end, start + decision["refill_transit_s"])
            craft["to_water_s"] += _elapsed(start, service_start, cutoff)
            craft["refilling_s"] += _elapsed(service_start, phase_end, cutoff)
            craft["refills"] += end <= cutoff
        elif order["type"] == "HOLD":
            # The executor shortens the final hold to end at the horizon.
            if end == round(horizon, 2):
                end = min(end, horizon)
            craft["holding_s"] += _elapsed(start, phase_end, cutoff)
            craft["holds"] += end <= cutoff

    drop_classes = dict.fromkeys(("no_effect", "first", "repeat_own", "repeat_other"), 0)
    effective_aircraft = defaultdict(set)
    drop_times = []
    overtaken = 0
    arrivals = replay["arrival_time_s"]
    for drop in sorted(replay["drops"], key=lambda drop: drop["time_s"]):
        index, time = drop.get("aircraft_index", 0), drop["time_s"]
        orders = drop_orders.get((index, time))
        if not orders:
            raise ValueError(f"Drop at {time} s for aircraft {index} has no matching DROP order")
        # The order retains the coordinates the executor rounded to a grid cell.
        start, (row, col) = orders.popleft()
        cell = row, col
        craft = aircraft[index]
        craft["drops"] += 1
        if craft["first_drop_s"] is None:
            craft["first_drop_s"] = time
        drop_times.append(time)

        prior = effective_aircraft[cell]
        if not drop["treated_cells_count"]:
            drop_classes["no_effect"] += 1
        else:
            kind = "first" if not prior else "repeat_own" if prior == {index} else "repeat_other"
            drop_classes[kind] += 1
            prior.add(index)
        if 0 <= row < len(arrivals) and 0 <= col < len(arrivals[row]):
            reached = arrivals[row][col]
            overtaken += reached is not None and start < reached <= time

    for craft in aircraft.values():
        remaining = horizon - sum(craft[phase] for phase in _PHASES) - craft["lost_s"]
        craft["unaccounted_s"] = max(0.0, remaining) if craft["aircraft_index"] in loss_times else remaining
    counts = [craft["drops"] for craft in aircraft.values()]
    return {
        "aircraft": list(aircraft.values()),
        "first_drop_s": drop_times[0] if drop_times else None,
        "median_gap_s": median(b - a for a, b in zip(drop_times, drop_times[1:])) if len(drop_times) > 1 else None,
        "drops_share_min": min(counts) / max(counts) if len(counts) > 1 and drop_times else None,
        "drop_classes": drop_classes,
        "overtaken": overtaken,
    }


def _flight_result(replay: dict) -> dict:
    return {"final_burned_ha": replay["outcomes"]["final_burned_ha"], "fleet_metrics": fleet_metrics(replay)}


def _evaluate_row(item: tuple) -> dict:
    from .geographic_integrated import run_geographic_integrated

    config, imagery_dir, checkpoints, scenario, references = item
    row = {key: scenario[key] for key in ("scenario_id", "activation_id")}
    for name, (policy, candidates) in references.items():
        flown = {**scenario, "water_model": {**scenario.get("water_model", {}), "candidates": candidates}} if candidates else scenario
        row[name] = _flight_result(run_geographic_integrated(flown, policy, _record_observations=False))
    if not checkpoints:
        return row

    import torch

    from .geographic_ppo import build_policy_model, rollout_geographic

    torch.set_num_threads(1)
    shared = {
        "input_mode": config["input_mode"],
        "imagery_dir": imagery_dir,
        "include_ros": config["include_ros"],
        "include_thermal": config["include_thermal"],
        "measured_intensity": bool(config.get("measured_intensity", False)),
        **{key: config.get(key) for key in ("learned_speed", "learned_hold", "learned_burn")},
    }
    for label, path in checkpoints.items():
        if path not in _MODELS:
            model = build_policy_model(
                scenario, action_mode=config["action_mode"], recurrent=config["recurrent"],
                slot_features=bool(config["slot_features"]), drop_distances=tuple(config["drop_distances"]),
                action_features=bool(config.get("action_features", False)),
                action_skip=bool(config.get("action_skip", False)),
                **{key: config[key] for key in ("team", "blind_team", "target_state") if key in config}, **shared,
            )
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            _MODELS[path] = model.eval()
        replays = []
        with torch.no_grad():
            rollout_geographic(
                _MODELS[path], scenario, deterministic=True, inference_only=True,
                skip_forced=bool(config["skip_forced"]), replay_out=replays, record_observations=False, **shared,
            )
        row[label] = _flight_result(replays.pop())
    return row


def _means(columns: list[list]) -> list:
    """Mean of every value for each controller, over the scenarios where all of them have it."""
    sample = columns[0][0]
    if isinstance(sample, (dict, list)):
        keys = list(sample) if isinstance(sample, dict) else range(len(sample))
        parts = [_means([[value[key] for value in column] for column in columns]) for key in keys]
        return [dict(zip(keys, values)) if isinstance(sample, dict) else list(values) for values in zip(*parts)]
    shared = [values for values in zip(*columns, strict=True) if None not in values]
    return [{"mean": mean(values[i] for values in shared) if shared else None, "n": len(shared)} for i in range(len(columns))]


def _sample(scenarios: list[dict], limit: int | None) -> list[dict]:
    if limit is None or limit >= len(scenarios):
        return scenarios
    if limit == 1:
        return [scenarios[len(scenarios) // 2]]
    return [scenarios[round(i * (len(scenarios) - 1) / (limit - 1))] for i in range(limit)]


def _evaluate(args: argparse.Namespace) -> None:
    from .fleet_variants import FLEET_VARIANTS, with_variant
    from .stress_variants import with_stress
    from .geographic_split import load_geographic_split, with_fleet, with_water_model
    from .headline_eval import _file_info, _package_version
    from .identity import incident_group
    from .policy_artifact import execution_provenance, inference_config
    from .viewer import strip_local_paths

    checkpoints = {label: Path(path) for label, path in args.checkpoint.items()}
    references = args.reference
    report = json.loads(args.report.read_text(encoding="utf-8"))
    learned_keys = ("learned_speed", "learned_hold", "learned_burn")
    report.update({key: str(args.learned_dir / Path(report[key]).name) for key in learned_keys if report.get(key)})
    config = inference_config(report)
    water_model = config.get("water_model", {})
    if any(candidates for _, candidates in references.values()) and not water_model.get("burning_cells"):
        raise ValueError("burning_only references need a report with water on burning cells")

    excluded = {incident_group(activation) for activation in args.exclude_activations}
    scenarios = load_geographic_split("development", args.scenarios_dir)
    unknown = excluded - {incident_group(item["activation_id"]) for item in scenarios}
    if unknown:
        raise ValueError("not development incidents: " + ", ".join(sorted(unknown)))
    scenarios = [item for item in scenarios if incident_group(item["activation_id"]) not in excluded]
    if not scenarios:
        raise ValueError("no development scenarios remain after exclusions")
    scenarios = with_water_model(with_fleet(_sample(scenarios, args.limit), config["fleet_size"]), water_model)
    if args.variant is not None:
        scenarios = (with_variant if args.variant in FLEET_VARIANTS else with_stress)(scenarios, args.variant)
    result = {
        "split": "development",
        "fleet_size": config["fleet_size"],
        "variant": args.variant,
        "water_model": water_model,
        "report": _file_info(args.report),
        "checkpoints": {label: _file_info(path) for label, path in checkpoints.items()},
        "learned_files": {key: _file_info(Path(config[key])) for key in learned_keys if config.get(key)},
        "scenario_manifest": _file_info(args.scenarios_dir / "manifest.json"),
        "references": {name: {"policy": policy, "candidates": candidates or "all"} for name, (policy, candidates) in references.items()},
        "package_version": _package_version(),
        "execution": execution_provenance(),
        "exclude_activations": sorted(excluded),
        "limit": args.limit,
    }
    items = [(config, args.imagery_dir, checkpoints, scenario, references) for scenario in scenarios]
    with get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_evaluate_row, items, chunksize=2)
    result["rows"] = rows
    labels = (*references, *checkpoints)
    result["summary"] = dict(zip(labels, _means([[row[label] for row in rows] for label in labels])))
    serialized = json.dumps(strip_local_paths(result), indent=1, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(serialized + "\n")


def main(argv: list[str] | None = None) -> None:
    from .fleet_variants import FLEET_VARIANTS
    from .stress_variants import STRESS_VARIANTS

    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("report", "learned-dir", "scenarios-dir", "imagery-dir", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", default=[], metavar="LABEL=FILE")
    parser.add_argument("--reference", action="append", default=[], metavar="NAME=POLICY[:burning_only]")
    parser.add_argument("--exclude-activations", nargs="+", default=[], metavar="ID")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--variant", choices=(*FLEET_VARIANTS, *STRESS_VARIANTS))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"{args.output.name} already exists")
    if not args.output.parent.is_dir():
        parser.error("the folder of --output does not exist")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    if not args.checkpoint and not args.reference:
        parser.error("supply at least one --checkpoint or --reference")

    from .headline_eval import BASELINES, _named_references, _named_values

    try:
        args.checkpoint = _named_values(args.checkpoint, (*BASELINES, "n", "scenario_id", "activation_id"))
        args.reference = _named_references(args.reference)
        if args.checkpoint.keys() & args.reference.keys():
            raise ValueError("a reference and a checkpoint share a label")
        _evaluate(args)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
