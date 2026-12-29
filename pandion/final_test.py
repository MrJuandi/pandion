"""Rehearse, open once, or score the final test in docs/NEW_FIRES.md."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import json
from math import isfinite, sqrt
from multiprocessing import get_context
import os
from pathlib import Path
from statistics import mean, stdev

from .cems_catalog import incidents_for_split
from .geographic_family import canonical_hash, validate_manifest_counts
from .headline_eval import _file_info
from .policy_artifact import (SCHEMA_VERSION as ARTIFACT_SCHEMA, execution_provenance, file_hash, inference_config,
                              local_filename, read_json_object)
from .reserved_test import ROOT, RULES, _git, _write, merged_commit

RECIPE = ROOT / "experiments" / "final-test" / "recipe.json"
OPENING = "final-test-opening"
REHEARSAL = "final-test-rehearsal.json"
TRAINING_AREAS = ("EMSR678_AOI01", "EMSR812_AOI01")
FINAL_AREAS = incidents_for_split("final_test")
CASES_PER_AREA = 32
BASELINE = "finish_limited_heuristic"
REFERENCES = {BASELINE: (BASELINE, None), "fair_rule": RULES["fair_rule"], "direct_attack": RULES["direct_attack"]}
MAPS = ("learned_speed", "learned_hold", "learned_burn")
EXECUTION_KEYS = ("source_sha256", "packages", "python")
SCHEMA = "pandion-final-test-1"
# The set-up that the test is about; a recipe or a case with anything else is refused before any flight.
FLEET_SIZE, HORIZON_S = 2, 3600
# Student t 0.975 quantiles for 1 through 21 degrees of freedom (at most 22 areas/fires).
T975 = (12.7062047361747, 4.30265272969614, 3.18244630528371, 2.77644510519779,
        2.57058183563631, 2.44691185114497, 2.36462425159278, 2.30600413520417, 2.26215716274099,
        2.22813885196494, 2.20098516008295, 2.17881282966342, 2.16036865646101,
        2.14478668791693, 2.13144954555932, 2.11990529922101, 2.10981557783318,
        2.10092204024096, 2.09302405440826, 2.08596344726584, 2.07961384472766)
SUCCESS = "The networks met the final-test criterion against the finishing rule."
LESS = "The networks burned less than the finishing rule but did not meet the final-test criterion."
NO_ADVANTAGE = "The final test did not establish an advantage over the finishing rule."
FAILED_FLIGHTS = "Some flights failed, so the criterion is not met and the test compares nothing."


def t_interval(values: list[float]) -> dict:
    center = mean(values)
    n = len(values)
    if n == 1:  # Possible for the informational interval if all areas belong to one fire.
        return {"n": n, "mean_ha": center, "ci95_ha": None}
    half_width = T975[n - 2] * stdev(values) / sqrt(n)
    return {"n": n, "mean_ha": center, "ci95_ha": [center - half_width, center + half_width]}


def _unique_ids(items: list[dict]) -> None:
    ids = [item["scenario_id"] for item in items]
    if not ids or any(not isinstance(sid, str) or not sid for sid in ids) or len(set(ids)) != len(ids):
        raise ValueError("cases must have unique, nonempty scenario IDs")


def _differences(cases: list[dict], comparison: str, seed: str | None = None) -> dict:
    areas, fires = defaultdict(list), defaultdict(list)
    for case in cases:
        area = case["activation_id"]
        network = case["network_mean_ha"] if seed is None else case["networks"][seed]
        diff = network - case[comparison]
        areas[area].append(diff)
        fires[area.partition("_AOI")[0]].append(diff)
    return {
        "areas": t_interval([mean(values) for values in areas.values()]),
        "fires": t_interval([mean(values) for values in fires.values()]),
    }


def score(rows: list[dict]) -> dict:
    """Apply rule 4 to saved flights; positive differences mean the networks burned more."""
    _unique_ids(rows)
    rows = sorted(rows, key=lambda row: row["scenario_id"])
    failures = {row["scenario_id"]: row["errors"] for row in rows if row.get("errors")}
    if failures:
        return {"n": len(rows), "primary": False, "sentence": FAILED_FLIGHTS, "failed_flights": failures}

    seeds = sorted(rows[0]["networks"])
    if not seeds:
        raise ValueError("at least one network seed is required")
    cases = []
    for row in rows:
        networks = row["networks"]
        if sorted(networks) != seeds:
            raise ValueError("each case must contain the same network seeds")
        values = [row[key] for key in ("initial_burned_ha", "no_intervention", *REFERENCES)]
        if any(type(value) not in (int, float) or not isfinite(value) for value in [*values, *networks.values()]):
            raise ValueError("burned areas must be finite numbers")
        growth = Decimal(str(row["no_intervention"])) - Decimal(str(row["initial_burned_ha"]))
        network_mean = mean(networks.values())
        cases.append({**row, "growth_ha": float(growth), "decides": growth > 10, "network_mean_ha": network_mean,
                      "network_minus_ha": {name: network_mean - row[name] for name in REFERENCES}})

    deciding = [case for case in cases if case["decides"]]
    area_counts = Counter(case["activation_id"] for case in cases)
    area_values = defaultdict(list)
    for case in deciding:
        area_values[case["activation_id"]].append(case["network_minus_ha"][BASELINE])
    empty = sorted(area_counts.keys() - area_values.keys())
    if empty:
        raise ValueError("areas without deciding cases: " + ", ".join(empty))
    if not 2 <= len(area_counts) <= len(T975) + 1:
        raise ValueError(f"the t interval needs between 2 and {len(T975) + 1} mapped areas")

    def summarize(group: list[dict]) -> dict:
        return {
            "network_minus_ha": {name: _differences(group, name) for name in REFERENCES},
            "per_seed": {seed: {name: _differences(group, name, seed) for name in REFERENCES} for seed in seeds},
        }

    deciding_summary = summarize(deciding)
    primary_stats = deciding_summary["network_minus_ha"][BASELINE]["areas"]
    estimate, (_, upper) = primary_stats["mean_ha"], primary_stats["ci95_ha"]
    # A mean of exactly -1 ha meets the margin, whatever the float rounding of its thirds.
    primary = round(estimate, 9) <= -1.0 and upper < 0
    sentence = SUCCESS if primary else LESS if estimate < 0 else NO_ADVANTAGE
    return {"n": len(rows), "n_deciding": len(deciding), "primary": primary, "sentence": sentence,
            "deciding": deciding_summary, "all_cases": summarize(cases),
            "per_area": {area: {"n": area_counts[area], "n_deciding": len(area_values[area]),
                                "mean_ha": mean(area_values[area])} for area in sorted(area_counts)},
            "cases": cases}


@dataclass(frozen=True)
class Inputs:
    recipe: dict
    report: dict
    checkpoints: dict[str, Path]
    images: Path
    family: Path


def _under(parent: Path, name: str) -> Path:
    relative = Path(name)
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        raise ValueError("recipe paths must be relative to their input directory")
    path = parent / relative
    if path.resolve() != path:
        raise ValueError(f"input paths must not use symbolic links: {name}")
    return path


def _verify_hash(path: Path, expected: str) -> None:
    if not path.is_file() or file_hash(path) != expected:
        raise ValueError(f"missing input or SHA-256 mismatch: {path}")


def _file(runs: Path, entry: dict) -> Path:
    path = _under(runs, entry["path"])
    _verify_hash(path, entry["sha256"])
    return path


def _recipe_info(path: Path, commit: str) -> dict:
    if not path.is_file():
        raise ValueError("the frozen recipe is missing; commit it before rehearsing or opening")
    path = path.resolve()
    try:
        relative = path.relative_to(ROOT).as_posix()
    except ValueError as exc:
        raise ValueError("the frozen recipe must be committed in this repository") from exc
    stored = _git("rev-parse", "--verify", f"{commit}:{relative}")
    working = _git("hash-object", "--no-filters", "--", str(path))
    if stored.returncode or working.returncode or stored.stdout != working.stdout:
        raise ValueError("the frozen recipe must match the committed file")
    return {"path": relative, "sha256": file_hash(path)}


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _verify_report(seed: str, report: dict, checkpoint_sha256: str, maps: dict) -> dict:
    """The settings of one training report, which must name this checkpoint and these maps.

    The checkpoint is the one the training selected, or one of the last evaluations it kept. The update of
    a kept one is part of the settings, so that every seed is taken at the same point.
    """
    bound = report.get("artifact") or {}
    kept = {entry["sha256"]: entry["update"] for candidate in report.get("candidates", [])
            for entry in candidate.get("last_evaluations", []) if candidate["seed"] == report["selected_seed"]}
    selected = bound.get("checkpoint_sha256") == checkpoint_sha256
    _require(bound.get("schema_version") == ARTIFACT_SCHEMA and (selected or checkpoint_sha256 in kept),
             f"seed {seed}: the checkpoint is not the one named by its training report")
    _require(set(maps) == {key for key in MAPS if report.get(key)},
             "the recipe must pin every learned map used by the training report")
    _require(bound.get("auxiliary_sha256", {}) == {key: entry["sha256"] for key, entry in maps.items()},
             f"seed {seed}: the learned maps are not the ones of its training report")
    config = inference_config(report)
    _require(config["fleet_size"] == FLEET_SIZE, f"seed {seed}: the test needs {FLEET_SIZE} aircraft")
    water = config.get("water_model", {})
    _require(water.get("burning_cells") is True, f"seed {seed}: the test needs water on burning cells")
    _require("max_stacked_drops" in water and water["max_stacked_drops"] is None,
             f"seed {seed}: the test needs no cap on stacked drops")
    settings = {key: value for key, value in config.items() if key != "imagery_dir" and key not in MAPS}
    return {**settings, "kept_update": kept.get(checkpoint_sha256)}


def _verify_inputs(runs: Path, path: Path) -> Inputs:
    recipe = read_json_object(path)
    try:
        checkpoints = {seed: _file(runs, entry) for seed, entry in recipe["checkpoints"].items()}
        if not checkpoints or any(not seed.strip() for seed in checkpoints):
            raise ValueError("the recipe needs at least one named checkpoint")
        _require(len({entry["sha256"] for entry in recipe["checkpoints"].values()}) == len(checkpoints),
                 "two seeds name the same checkpoint")
        maps = recipe["learned_maps"]
        shared = []
        for seed, entry in recipe["checkpoints"].items():
            report = read_json_object(_file(runs, entry["training_report"]))
            shared.append(_verify_report(seed, report, entry["sha256"], maps))
        _require(all(settings == shared[0] for settings in shared), "the seeds do not share their inference settings and update")
        report.update({key: str(_file(runs, entry)) for key, entry in maps.items()})
        inference_config(report)

        images = _under(runs, recipe["images"]["path"])
        from .imagery_acquire import imagery_inputs
        hashes = recipe["images"]["files"]
        image_manifest = _under(images, "sources.json")
        _verify_hash(image_manifest, hashes["sources.json"])
        image_paths = imagery_inputs(images)
        if set(hashes) != {item.name for item in image_paths}:
            raise ValueError("recipe image hashes must cover the imagery manifest and all its arrays")
        for item in image_paths:
            if item != image_manifest:
                _verify_hash(_under(images, item.name), hashes[item.name])

        family = _under(runs, recipe["family"]["path"])
        for folder in ("training", "final-test"):
            _verify_hash(_under(family, f"{folder}/manifest.json"), recipe["family"]["manifests"][folder])
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f"invalid frozen recipe: {exc}") from exc
    return Inputs(recipe, report, checkpoints, images, family)


def _check_shape(items: list[dict], areas: tuple[str, ...]) -> None:
    _unique_ids(items)
    actual = Counter(item["activation_id"] for item in items)
    if actual != {area: CASES_PER_AREA for area in areas}:
        raise ValueError("unexpected case shape: expected 32 cases in each designated mapped area")


def _read_cases(pack: Path, split: str, areas: tuple[str, ...], manifest_hash: str) -> list[dict]:
    manifest_path = pack / "manifest.json"
    _verify_hash(manifest_path, manifest_hash)
    manifest = read_json_object(manifest_path)
    validate_manifest_counts(manifest, manifest_path)
    entries = manifest["scenarios"][split]
    _check_shape(entries, areas)
    if manifest.get("multi_ignition", {}).get("corrected") is not True:
        raise ValueError("expected the corrected family")
    expected = {f"{local_filename(entry['scenario_id'], manifest_path)}.json": entry for entry in entries}
    directory = _under(pack, split)
    paths = sorted(directory.glob("*.json"))
    if set(expected) != {path.name for path in paths}:
        raise ValueError("case files do not match manifest membership")
    scenarios = []
    for path in paths:
        case = read_json_object(_under(directory, path.name))
        entry = expected[path.name]
        if (case["split"] != split or case["scenario_id"] != entry["scenario_id"]
                or case["activation_id"] != entry["activation_id"] or case["seed"] != entry["seed"]):
            raise ValueError("case split, ID, area or seed differs from the manifest")
        digest = canonical_hash({key: value for key, value in case.items() if key != "scenario_hash"})
        if case.get("scenario_hash") != digest or entry.get("hash") != digest:
            raise ValueError("case hash differs from the manifest")
        scenarios.append(case)
    return scenarios


def _load_final_cases(inputs: Inputs) -> list[dict]:
    return _read_cases(inputs.family / "final-test", "final_test", FINAL_AREAS,
                       inputs.recipe["family"]["manifests"]["final-test"])


_MODELS = {}


def _fly_case(item: tuple) -> dict:
    import torch

    from .geographic_integrated import run_geographic_integrated
    from .geographic_ppo import build_policy_model, rollout_geographic

    torch.set_num_threads(1)
    config, images, checkpoints, scenario = item
    shared = {key: config[key] for key in ("input_mode", "include_ros", "include_thermal", "measured_intensity", *MAPS)
              if key in config}
    shared["imagery_dir"] = images
    row = {key: scenario[key] for key in ("scenario_id", "activation_id", "scenario_hash", "seed", "crs")}
    row.update(networks={}, errors={})

    @contextmanager
    def controller(label: str):
        try:
            yield
        except (MemoryError, OSError):
            raise
        except Exception as exc:
            cause = exc.__cause__ or exc.__context__
            if isinstance(cause, OSError):  # Such as an image that could not be read: a machine fault, not a flight.
                raise cause
            row["errors"][label] = f"{type(exc).__name__}: {exc}"

    def rule(label: str, policy: str, candidates: str | None) -> None:
        flown = ({**scenario, "water_model": {**scenario.get("water_model", {}), "candidates": candidates}}
                 if candidates else scenario)
        outcome = run_geographic_integrated(flown, policy, _record_observations=False)["outcomes"]
        row[label] = _burned(outcome["final_burned_ha"])
        if label == "no_intervention":
            row["initial_burned_ha"] = _burned(outcome["initial_burned_ha"])

    def network(seed: str, checkpoint: Path) -> None:
        if checkpoint not in _MODELS:
            model = build_policy_model(
                scenario, action_mode=config["action_mode"], recurrent=config["recurrent"],
                slot_features=bool(config["slot_features"]), drop_distances=tuple(config["drop_distances"]),
                action_features=bool(config.get("action_features")), action_skip=bool(config.get("action_skip")),
                **{key: config[key] for key in ("team", "blind_team", "target_state") if key in config}, **shared,
            )
            model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
            _MODELS[checkpoint] = model.eval()
        with torch.no_grad():
            _, metrics = rollout_geographic(_MODELS[checkpoint], scenario, deterministic=True, inference_only=True,
                                            skip_forced=bool(config["skip_forced"]), **shared)
        row["networks"][seed] = _burned(metrics["final_burned_ha"])

    for label, (policy, candidates) in {"no_intervention": ("no_intervention", None), **REFERENCES}.items():
        with controller(label):
            rule(label, policy, candidates)
    for seed, checkpoint in checkpoints.items():
        with controller(f"network:{seed}"):
            network(seed, checkpoint)
    return row


def _burned(value: float) -> float:
    if not isfinite(value):
        raise ValueError("flight returned a non-finite burned area")
    return float(value)


def _configure(inputs: Inputs, scenarios: list[dict]) -> list[dict]:
    """The cases as they are flown."""
    from .geographic_ppo import with_fleet, with_water_model

    config = inference_config(inputs.report)
    return with_water_model(with_fleet(scenarios, config["fleet_size"]), config.get("water_model", {}))


def _check_files(images: Path, cases: list[dict]) -> None:
    """Refuse a case that the simulator would refuse, or whose image is missing or of another place."""
    from .imagery_acquire import read_imagery_manifest, validate_activation_images
    from .scenario_check import check_scenario

    for case in cases:
        check_scenario(case)
    sources = read_imagery_manifest(images)["activations"]
    missing = sorted({case["activation_id"] for case in cases} - set(sources))
    _require(not missing, "areas without an image: " + ", ".join(missing))
    validate_activation_images(images, sources, cases)


def _check_setup(inputs: Inputs, scenarios: list[dict]) -> None:
    """Check every case as it would be flown, before the first flight."""
    cases = _configure(inputs, scenarios)
    for case in cases:
        water, fire = case.get("water_model", {}), case.get("fire", {})
        for right, message in (
                (case.get("aircraft", {}).get("fleet_size") == FLEET_SIZE, f"{FLEET_SIZE} aircraft"),
                (water.get("burning_cells") is True, "water on burning cells"),
                ("max_stacked_drops" in water and water["max_stacked_drops"] is None, "no cap on stacked drops"),
                (fire.get("horizon_s") == HORIZON_S, f"a horizon of {HORIZON_S} s"),
                (fire.get("spread_distance") == "along_slope", "fire.spread_distance along_slope"),
                (water.get("record_held_burning_drops") is True, "water_model.record_held_burning_drops")):
            _require(right, f"{case['scenario_id']}: the test needs {message}")
    _check_files(inputs.images, cases)


def _fly(inputs: Inputs, scenarios: list[dict], workers: int) -> list[dict]:
    config = inference_config(inputs.report)
    items = [(config, inputs.images, inputs.checkpoints, scenario) for scenario in _configure(inputs, scenarios)]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        return list(pool.map(_fly_case, items))


def _execution() -> dict:
    provenance = execution_provenance()
    return {key: provenance[key] for key in EXECUTION_KEYS}


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _record(split: str, recipe: dict, execution: dict, rows: list[dict]) -> dict:
    try:
        result = score(rows)
    except ValueError as exc:
        # Keep the entire completed flight even if the criterion is undefined.
        result = {"primary": False, "error": str(exc)}
    return {"schema_version": SCHEMA, "units": {"burned_area": "ha"}, "set": split, "completed_at_utc": _timestamp(),
            "recipe": recipe, "execution": execution, "rows": rows, "result": result}


def rehearse(runs: Path, recipe: Path, workers: int) -> dict:
    runs = runs.resolve()
    recipe_info = _recipe_info(recipe, "HEAD")
    execution = _execution()
    inputs = _verify_inputs(runs, recipe)
    scenarios = _read_cases(inputs.family / "training", "development", TRAINING_AREAS,
                            inputs.recipe["family"]["manifests"]["training"])
    _check_setup(inputs, scenarios)
    rows = _fly(inputs, scenarios, workers)
    record = _record("training", recipe_info, execution, rows)
    _write(runs / REHEARSAL, record)
    return record


def _check_rehearsal(record: dict, recipe: dict, execution: dict) -> None:
    if record.get("schema_version") != SCHEMA or record.get("set") != "training":
        raise ValueError("a completed training rehearsal is required")
    if record.get("recipe") != recipe or record.get("execution") != execution:
        raise ValueError("the recipe, code or packages changed after the rehearsal")
    rows = record["rows"]
    _check_shape(rows, TRAINING_AREAS)
    if score(rows).get("failed_flights"):
        raise ValueError("the rehearsal has controller failures")


def open_final(runs: Path, recipe: Path, workers: int, *, once: bool, restart_reason: str | None = None) -> dict:
    """Fly the final split after checking the freeze and claiming the opening."""
    from fcntl import LOCK_EX, LOCK_NB, flock

    if not once:
        raise ValueError("the final test can only be opened once: add --once to confirm")
    runs = runs.resolve()
    if not recipe.is_file():
        raise ValueError("the frozen recipe is missing; commit it before rehearsing or opening")
    output = _under(runs, OPENING)
    output.mkdir(parents=True, exist_ok=True)
    opened, result_path = output / "OPENED.json", output / "result.json"

    # The kernel releases this lock after an interruption, including a process crash.
    directory = os.open(output, os.O_RDONLY)
    try:
        try:
            flock(directory, LOCK_EX | LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another final-test opening is in progress") from exc
        if result_path.exists():
            raise ValueError("the final test was already flown; score its saved rows")
        previous = read_json_object(opened) if opened.exists() else None
        if previous is not None and not (restart_reason and restart_reason.strip()):
            raise ValueError("a previous opening did not finish; give the technical fault with --restart-reason")
        if previous is None and restart_reason is not None:
            raise ValueError("--restart-reason requires an interrupted previous opening")
        commit = merged_commit()
        recipe_info = _recipe_info(recipe, commit)
        execution = _execution()
        identity = {"recipe": recipe_info, "execution": execution}
        if previous is not None and any(previous.get(key) != value for key, value in identity.items()):
            raise ValueError("a restart must use the code, packages and recipe of the first start")
        rehearsal_path = runs / REHEARSAL
        if not rehearsal_path.is_file():
            raise ValueError("a completed training rehearsal is required")
        _check_rehearsal(read_json_object(rehearsal_path), recipe_info, execution)
        rehearsal_info = _file_info(rehearsal_path)
        inputs = _verify_inputs(runs, recipe)
        scenarios = _load_final_cases(inputs)
        _check_setup(inputs, scenarios)
        starts = [] if previous is None else previous["starts"]
        starts.append({"at_utc": _timestamp(), "commit": commit, "restart_reason": restart_reason})
        _write(opened, {"schema_version": SCHEMA, **identity, "starts": starts})
        rows = _fly(inputs, scenarios, workers)
        record = _record("final_test", recipe_info, execution, rows)
        record.update(commit=commit, rehearsal=rehearsal_info, starts=starts)
        _write(result_path, record)
        return record
    finally:
        os.close(directory)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scoring = commands.add_parser("score", help="Score stored rows without flying")
    scoring.add_argument("--rows", type=Path, required=True)
    rehearsal = commands.add_parser("rehearse", help="Rehearse on the 64 training cases")
    opening = commands.add_parser("open", help="Fly the final test once")
    opening.add_argument("--once", action="store_true", help="Confirm that the test is being opened for good")
    opening.add_argument("--restart-reason", help="Technical fault that interrupted a previous opening")
    for command in (rehearsal, opening):
        command.add_argument("--runs", type=Path, default=Path("runs"))
        command.add_argument("--recipe", type=Path, default=RECIPE)
        command.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be positive")
    try:
        if args.command == "score":
            result = score(read_json_object(args.rows)["rows"])
        elif args.command == "rehearse":
            result = rehearse(args.runs, args.recipe, args.workers)["result"]
        else:
            result = open_final(args.runs, args.recipe, args.workers, once=args.once,
                                restart_reason=args.restart_reason)["result"]
        print(json.dumps(result, indent=1))
        if result.get("error") or result.get("failed_flights"):
            raise SystemExit(1)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
