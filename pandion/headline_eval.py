"""Evaluate geographic checkpoints and summarize paired multi-seed results."""
from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
from math import exp, lgamma, pi, sqrt
from multiprocessing import get_context
from pathlib import Path, PureWindowsPath
import random
import tomllib

import numpy as np

from .identity import partition_holdout
from .policy_artifact import OutputAliasError, file_hash, inference_config, protect_cli_inputs, protect_inputs
from .viewer import strip_local_paths

SETS = ("holdout", "development_sample")
REFERENCES = ("heuristic", "hold_aware_heuristic")
BASELINES = (*REFERENCES, "no_intervention")
_MODELS: dict = {}


def bootstrap_ci(diff: np.ndarray) -> list[float]:
    """Return the seeded percentile interval for the mean paired difference."""
    means = np.random.default_rng(0).choice(diff, size=(10000, len(diff))).mean(axis=1)
    return [round(float(value), 2) for value in np.percentile(means, [2.5, 97.5])]


def block_bootstrap_ci(diff: np.ndarray, blocks: list[str], *, draws: int = 4_000) -> list[float]:
    """Seeded percentile interval for the mean difference, resampling whole blocks (mapped areas)."""
    groups = np.array(blocks)
    sums = np.array([[diff[groups == key].sum(), (groups == key).sum()] for key in sorted(set(blocks))])
    pick = np.random.default_rng(0).integers(0, len(sums), (draws, len(sums)))
    means = sums[pick, 0].sum(axis=1) / sums[pick, 1].sum(axis=1)
    return [round(float(value), 2) for value in np.percentile(means, [2.5, 97.5])]


def seed_block_bootstrap_ci(diffs: np.ndarray, blocks: list[str], *, draws: int = 10_000) -> list[float]:
    """Seeded percentile interval that resamples training seeds (rows of ``diffs``) and whole mapped areas together.

    The other intervals take the trained networks as fixed. With three seeds this one is still too narrow: resampling
    n seeds shows only (n - 1)/n of the variance between trainings.
    """
    groups = np.array(blocks)
    keys = sorted(set(blocks))
    sums = np.array([[row[groups == key].sum() for key in keys] for row in diffs])
    sizes = np.array([(groups == key).sum() for key in keys])
    rng = np.random.default_rng(0)
    areas = rng.integers(0, len(keys), (draws, len(keys)))
    seeds = rng.integers(0, len(diffs), (draws, len(diffs)))
    totals = sums[seeds[:, :, None], areas[:, None, :]].sum(axis=2).mean(axis=1)
    return [round(float(value), 2) for value in np.percentile(totals / sizes[areas].sum(axis=1), [2.5, 97.5])]


def _t_quantile(df: int, probability: float = 0.975) -> float:
    """Quantile of Student's t by integrating its density (the standard library has none)."""
    grid = np.linspace(0.0, 400.0, 4_000_001)
    density = np.exp(-(df + 1) / 2 * np.log1p(grid * grid / df)) * exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / sqrt(df * pi)
    below = 0.5 + np.concatenate([[0.0], np.cumsum((density[1:] + density[:-1]) / 2)]) * (grid[1] - grid[0])
    return float(np.interp(probability, below, grid))


def few_blocks_test(diff: np.ndarray, blocks: list[str]) -> dict:
    """For few mapped areas, where the bootstrap is too narrow: a t interval and an exact sign-flip test.

    The interval uses the spread between area totals and as many degrees of freedom as areas less one. The test asks how
    often the mean would be this far from zero if every area could equally well have gone the other way.
    """
    groups = np.array(blocks)
    keys = sorted(set(blocks))
    if not 2 <= len(keys) <= 20:
        raise ValueError("the test for few areas needs between 2 and 20 areas")
    mean = diff.mean()
    residuals = np.array([(diff[groups == key] - mean).sum() for key in keys])
    half = _t_quantile(len(keys) - 1) * sqrt(len(keys) / (len(keys) - 1) * (residuals ** 2).sum()) / len(diff)
    totals = np.array([diff[groups == key].sum() for key in keys])
    signs = 1 - 2 * ((np.arange(2 ** len(keys))[:, None] >> np.arange(len(keys))) & 1)
    extreme = np.abs(signs @ totals) >= abs(totals.sum()) - 1e-9
    return {"t95": [round(float(mean - half), 2), round(float(mean + half), 2)], "sign_flip_p": round(float(extreme.mean()), 4)}


def _rounded_mean(values: np.ndarray) -> float:
    return round(float(values.mean()), 2)


def _better_equal_worse(diff: np.ndarray) -> list[int]:
    return [int((diff < 0).sum()), int((diff == 0).sum()), int((diff > 0).sum())]


def _package_version() -> str:
    try:
        return version("pandion")
    except PackageNotFoundError:
        with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as source:
            return tomllib.load(source)["project"]["version"]


def _evaluate_row(item: tuple) -> dict:
    import torch

    from .geographic_integrated import run_geographic_integrated
    from .geographic_ppo import build_policy_model, rollout_geographic

    torch.set_num_threads(1)
    report, imagery_dir, checkpoints, scenario, *rest = item
    config = inference_config(report)
    shared = {
        "input_mode": config["input_mode"],
        "imagery_dir": imagery_dir,
        "include_ros": config["include_ros"],
        "include_thermal": config["include_thermal"],
        "measured_intensity": bool(config.get("measured_intensity", False)),
        "learned_speed": config.get("learned_speed"),
        "learned_hold": config.get("learned_hold"),
        "learned_burn": config.get("learned_burn"),
    }
    row = {key: scenario[key] for key in ("scenario_id", "activation_id")}
    for name in BASELINES:
        row[name] = run_geographic_integrated(scenario, name, _record_observations=False)["affected_area_ha"]
    for name, (policy, candidates) in (rest[0] if rest else {}).items():
        flown = {**scenario, "water_model": {**scenario.get("water_model", {}), "candidates": candidates}} if candidates else scenario
        row[name] = run_geographic_integrated(flown, policy, _record_observations=False)["affected_area_ha"]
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
        with torch.no_grad():
            _, metrics = rollout_geographic(
                _MODELS[path], scenario, deterministic=True, inference_only=True,
                skip_forced=bool(config["skip_forced"]), **shared,
            )
        row[label] = metrics["final_burned_ha"]
    return row


def _file_info(path: Path) -> dict:
    return {"filename": path.name, "sha256": file_hash(path)}


def _evaluate(args: argparse.Namespace) -> None:
    from .geographic_ppo import load_geographic_split, scenario_inputs, with_fleet, with_water_model
    from .imagery_acquire import imagery_inputs

    checkpoints = {label: Path(path) for label, path in args.checkpoint.items()}
    report = json.loads(args.report.read_text(encoding="utf-8"))
    learned_dir = getattr(args, "learned_dir", None)
    if learned_dir:
        report.update({key: str(learned_dir / Path(report[key]).name)
                       for key in ("learned_speed", "learned_hold", "learned_burn") if report.get(key)})
    config = inference_config(report)
    splits = ("development", "validation") if getattr(args, "validation_activation", None) else ("development",)
    protect_inputs(args.output, args.report, *checkpoints.values(), *scenario_inputs(args.scenarios_dir, *splits),
                   *imagery_inputs(args.imagery_dir), *(config.get(key) for key in ("learned_speed", "learned_hold", "learned_burn")))
    references = getattr(args, "reference", None) or {}
    if any(candidates for _, candidates in references.values()) and not config.get("water_model", {}).get("burning_cells"):
        raise ValueError("burning_only references need a report with water on burning cells")

    def load(split: str) -> list[dict]:
        scenarios = load_geographic_split(split, args.scenarios_dir, synthetic=args.synthetic)
        return with_water_model(with_fleet(scenarios, config["fleet_size"]), config.get("water_model", {}))

    train, held = partition_holdout(load("development"), report["holdout_activation"])
    validation = getattr(args, "validation_activation", None) or []
    if validation:
        extra = [scenario for scenario in load("validation") if scenario["activation_id"] in validation]
        missing = set(validation) - {scenario["activation_id"] for scenario in extra}
        if missing:
            raise ValueError("activations absent from the validation split: " + ", ".join(sorted(missing)))
        held = held + extra
    random.Random(args.sample_seed).shuffle(train)
    sets = {"holdout": held, "development_sample": train[:args.sample]}
    result = {
        "report": _file_info(args.report),
        "checkpoints": {label: _file_info(path) for label, path in checkpoints.items()},
        "package_version": _package_version(),
        "sample": args.sample,
        "sample_seed": args.sample_seed,
        "synthetic": args.synthetic,
        **({"references": {name: {"policy": policy, "candidates": candidates or "all"}
                           for name, (policy, candidates) in references.items()}} if references else {}),
        **({"validation_activations": sorted(validation)} if validation else {}),
        **({"learned_files": {key: _file_info(Path(config[key])) for key in ("learned_speed", "learned_hold", "learned_burn")
                              if config.get(key)}} if learned_dir else {}),
    }
    compared = (*REFERENCES, *references)
    with get_context("spawn").Pool(args.workers) as pool:
        for name, scenarios in sets.items():
            rows = pool.map(
                _evaluate_row, [(report, args.imagery_dir, checkpoints, scenario, references) for scenario in scenarios], chunksize=2,
            )
            columns = {key: np.array([row[key] for row in rows]) for key in (*BASELINES, *references, *checkpoints)}
            summary = {"n": len(rows), **{ref: _rounded_mean(columns[ref]) for ref in (*BASELINES, *references)}}
            for label in checkpoints:
                policy = columns[label]
                entry = {"policy": _rounded_mean(policy)}
                for ref in compared:
                    diff = policy - columns[ref]
                    entry[f"minus_{ref}"] = _rounded_mean(diff)
                    entry[f"ci95_{ref}"] = bootstrap_ci(diff)
                    entry[f"better_equal_worse_{ref}"] = _better_equal_worse(diff)
                summary[label] = entry
            result[name] = {"summary": summary, "rows": rows}
            args.output.write_text(json.dumps(strip_local_paths(result), indent=1), encoding="utf-8")
            print(name, json.dumps(summary), flush=True)


def _merge_rows(evaluations: list[tuple[Path, dict]], split: str) -> list[dict]:
    merged = {}
    for index, (path, evaluation) in enumerate(evaluations):
        rows = evaluation.get(split, {}).get("rows", [])
        by_id = {row["scenario_id"]: row for row in rows}
        if not by_id or len(by_id) != len(rows):
            raise ValueError(f"{path.name}: {split} must contain unique, nonempty scenario IDs")
        if index == 0:
            merged = by_id
            continue
        if by_id.keys() != merged.keys():
            raise ValueError(f"{path.name}: mismatched scenario IDs for {split}")
        for scenario_id, row in by_id.items():
            target = merged[scenario_id]
            for key, value in row.items():
                if key in target and value != target[key]:
                    raise ValueError(f"{path.name}: conflicting {key!r} for {split} scenario {scenario_id!r}")
                target[key] = value
    return [merged[scenario_id] for scenario_id in sorted(merged)]


def _summarize(args: argparse.Namespace) -> None:
    policies = {name: labels.split(",") for name, labels in args.policy.items()}
    compared = tuple(getattr(args, "reference", None) or REFERENCES)
    for name, labels in policies.items():
        if any(not label or label in (*BASELINES, "scenario_id", "activation_id") for label in labels):
            raise ValueError(f"{name}: supply checkpoint labels as a comma-separated list")
        if len(set(labels)) != len(labels):
            raise ValueError(f"{name}: checkpoint labels must be unique within each policy")
    if getattr(args, "seed_intervals", False) and (not args.blocks or any(len(labels) < 2 for labels in policies.values())):
        raise ValueError("--seed-intervals needs --blocks and at least two seeds in every policy")
    if getattr(args, "few_blocks", False) and not args.blocks:
        raise ValueError("--few-blocks needs --blocks")
    if args.pair:
        left, right = args.pair
        if left not in policies or right not in policies or len(policies[left]) != len(policies[right]):
            raise ValueError("--pair requires two named policies with the same number of seeds")
        pair_name = f"{left}_minus_{right}"
        if pair_name in policies:
            raise ValueError(f"pair name conflicts with policy {pair_name!r}")

    evaluations = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in args.evaluation]
    result = {}
    for split in SETS:
        rows = _merge_rows(evaluations, split)
        labels = {label for names in policies.values() for label in names}
        for label in sorted(labels):
            if any(label not in row for row in rows):
                raise ValueError(f"missing checkpoint label {label!r} in {split}")
        absent = [ref for ref in compared if any(ref not in row for row in rows)]
        if absent:
            raise ValueError(f"missing references {absent} in {split}")
        columns = {key: np.array([row[key] for row in rows]) for key in (*compared, *labels)}
        summary = {"n": len(rows)}
        if args.blocks:
            blocks = [row["activation_id"] for row in rows]
            summary["blocks"] = len(set(blocks))
            summary["references"] = {ref: _rounded_mean(columns[ref]) for ref in compared}
        for name, seeds in policies.items():
            policy = np.mean([columns[label] for label in seeds], axis=0)
            entry = {"policy": _rounded_mean(policy)}
            for ref in compared:
                reference = columns[ref]
                diff = policy - reference
                entry[f"minus_{ref}"] = _rounded_mean(diff)
                entry[f"ci95_{ref}"] = bootstrap_ci(diff)
                if args.blocks:
                    entry[f"ci95_blocks_{ref}"] = block_bootstrap_ci(diff, blocks)
                if getattr(args, "few_blocks", False):
                    entry[f"few_blocks_{ref}"] = few_blocks_test(diff, blocks)
                if getattr(args, "seed_intervals", False):
                    entry[f"ci95_seeds_blocks_{ref}"] = seed_block_bootstrap_ci(
                        np.array([columns[label] - reference for label in seeds]), blocks)
                entry[f"per_seed_minus_{ref}"] = {label: _rounded_mean(columns[label] - reference) for label in seeds}
                entry[f"bew_{ref}"] = _better_equal_worse(diff)
            summary[name] = entry
        if args.pair:
            per_seed = {a: columns[a] - columns[b] for a, b in zip(policies[left], policies[right], strict=True)}
            diff = np.mean(list(per_seed.values()), axis=0)
            summary[pair_name] = {
                "mean": _rounded_mean(diff),
                "ci95": bootstrap_ci(diff),
                "per_seed": {label: _rounded_mean(values) for label, values in per_seed.items()},
            }
        result[split] = summary
    serialized = json.dumps(result, indent=1)
    args.output.write_text(serialized, encoding="utf-8")
    print(serialized)


def _named_values(values: list[str], reserved: tuple[str, ...]) -> dict[str, str]:
    parsed = {}
    for value in values:
        label, _, item = value.partition("=")
        if not label or not item or label in reserved or Path(label).is_absolute() or PureWindowsPath(label).is_absolute():
            raise ValueError(f"expected a non-reserved label followed by '=VALUE': {value!r}")
        if label in parsed:
            raise ValueError(f"duplicate label {label!r}")
        parsed[label] = item
    return parsed


def _named_references(values: list[str]) -> dict[str, tuple[str, str | None]]:
    from .geographic_integrated import POLICIES

    parsed = {}
    for name, item in _named_values(values, (*BASELINES, "n", "scenario_id", "activation_id")).items():
        policy, _, candidates = item.partition(":")
        if policy not in POLICIES or candidates not in ("", "burning_only"):
            raise ValueError(f"unknown reference {item!r}: expected POLICY or POLICY:burning_only")
        parsed[name] = (policy, candidates or None)
    return parsed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="Evaluate checkpoints on holdout and sampled development cases")
    evaluate.add_argument("--report", type=Path, required=True)
    evaluate.add_argument("--scenarios-dir", type=Path, required=True)
    evaluate.add_argument("--imagery-dir", type=Path, required=True)
    evaluate.add_argument("--checkpoint", action="append", required=True, metavar="LABEL=PATH")
    evaluate.add_argument("--reference", action="append", default=[], metavar="NAME=POLICY[:burning_only]",
                          help="Fly one more rule; burning_only restricts its drops to burning cells")
    evaluate.add_argument("--validation-activation", nargs="+", metavar="ACTIVATION",
                          help="Add these validation incidents to the held-out set")
    evaluate.add_argument("--learned-dir", type=Path,
                          help="Folder with the learned files named in the report (default: the paths it records)")
    evaluate.add_argument("--workers", type=int, default=1)
    evaluate.add_argument("--sample", type=int, default=120)
    evaluate.add_argument("--sample-seed", type=int, default=0)
    evaluate.add_argument("--synthetic", action="store_true", help="Use a manifest-verified synthetic family")
    evaluate.add_argument("--output", type=Path, required=True)
    summarize = commands.add_parser("summarize", help="Aggregate paired results across policy seeds")
    summarize.add_argument("--evaluation", action="append", type=Path, required=True)
    summarize.add_argument("--policy", action="append", required=True, metavar="NAME=L1,L2,L3")
    summarize.add_argument("--pair", nargs=2, metavar=("NAME_A", "NAME_B"), help="Pair seeds in the supplied label order")
    summarize.add_argument("--reference", action="append", metavar="NAME",
                           help="Compare with these evaluated rules (default: heuristic and hold_aware_heuristic)")
    summarize.add_argument("--blocks", action="store_true", help="Add intervals that resample whole mapped areas")
    summarize.add_argument("--seed-intervals", action="store_true",
                           help="With --blocks, add intervals that also resample the training seeds")
    summarize.add_argument("--few-blocks", action="store_true",
                           help="With --blocks, add a t interval and a sign-flip test, more honest with about ten areas")
    summarize.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "evaluate":
        if args.workers < 1 or args.sample < 1:
            evaluate.error("--workers and --sample must be positive")
        try:
            args.checkpoint = _named_values(args.checkpoint, (*BASELINES, "n", "scenario_id", "activation_id"))
            args.reference = _named_references(args.reference)
            if set(args.reference) & set(args.checkpoint):
                raise ValueError("a reference and a checkpoint share a label")
        except ValueError as exc:
            evaluate.error(str(exc))
        try:
            _evaluate(args)
        except OutputAliasError as exc:
            evaluate.error(str(exc))
    else:
        protect_cli_inputs(summarize, args.output, *args.evaluation)
        try:
            args.policy = _named_values(args.policy, ("n",))
        except ValueError as exc:
            summarize.error(str(exc))
        _summarize(args)


if __name__ == "__main__":
    main()
