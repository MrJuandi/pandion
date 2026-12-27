"""Compare the five fixed controllers on paired versions of the training cases."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
from time import monotonic

from experiments.rules.common import NEVER_FLOWN, REFERENCES, SELECTION, WATER, activation
from pandion.geographic_family import canonical_hash
from pandion.geographic_integrated import run_geographic_integrated
from pandion.geographic_split import load_geographic_split, with_fleet, with_water_model
from pandion.policy_artifact import atomic_write, read_json_object

NEW_AREAS = {"EMSR678_AOI01", "EMSR812_AOI01"}
TRAINING_AREAS = NEW_AREAS | {
    "EMSR365", "EMSR375", "EMSR458", "EMSR522", "EMSR538", "EMSR545", "EMSR578", "EMSR581",
    "EMSR583", "EMSR597", "EMSR599_AOI01", "EMSR599_AOI02", "EMSR602_AOI02", "EMSR602_AOI04",
    "EMSR620", "EMSR623", "EMSR625_AOI01", "EMSR625_AOI02", "EMSR656", "EMSR704", "EMSR888",
    "EMSR896", "EMSR898_AOI01", "EMSR900_AOI01", "EMSR900_AOI02", "EMSR900_AOI03", "EMSR913", "EMSR921",
}
CONTROLLERS = {
    "no_intervention": ("no_intervention", "all"),
    "finish_limited_heuristic": ("finish_limited_heuristic", "all"),
    "finish_urgent_heuristic": ("finish_urgent_heuristic", "all"),
    **REFERENCES,
}
OLD_FAMILY = "geographic-multi-ignition-family-d73-20261006"
NEW_FAMILY = "new-fires-20261224/corrected-20261225/training"


def require_training(scenario: dict) -> None:
    if scenario.get("split") != "development" or scenario.get("activation_id") not in TRAINING_AREAS:
        raise ValueError(f"Refusing non-training fire: {scenario.get('activation_id')} ({scenario.get('split')})")


def old_physics(scenario: dict) -> dict:
    old = {**scenario, "fire": dict(scenario["fire"]), "provenance": dict(scenario["provenance"])}
    if old["fire"].pop("spread_distance") != "along_slope":
        raise ValueError(f"Expected corrected spread: {old['scenario_id']}")
    if old["provenance"].pop("ignition_candidate_count") < 100:
        raise ValueError(f"Expected at least 100 ignition candidates: {old['scenario_id']}")
    expected_hash = old["provenance"].pop("original_scenario_hash", None)
    if expected_hash is not None:
        old["provenance"].pop("corrected_family")
    water = dict(old.pop("water_model"))
    if water.pop("record_held_burning_drops") is not True:
        raise ValueError(f"Expected corrected water model: {old['scenario_id']}")
    if water:
        old["water_model"] = water
    old.pop("scenario_hash")
    old["scenario_hash"] = canonical_hash(old)
    if expected_hash is not None and old["scenario_hash"] != expected_hash:
        # A recorded case may already have an empty water model.
        if water:
            raise ValueError(f"Old scenario hash disagrees with the original: {old['scenario_id']}")
        old.pop("scenario_hash")
        old["water_model"] = {}
        old["scenario_hash"] = canonical_hash(old)
        if old["scenario_hash"] != expected_hash:
            raise ValueError(f"Old scenario hash disagrees with the original: {old['scenario_id']}")
    return old


def fly_one(scenario: dict, controller: str) -> float:
    require_training(scenario)
    policy, candidates = CONTROLLERS[controller]
    configured = {**scenario, "water_model": {**scenario["water_model"], "candidates": candidates}}
    return run_geographic_integrated(configured, policy, _record_observations=False)["affected_area_ha"]


def load_training(runs: Path, family: Path) -> list[dict]:
    legacy = load_geographic_split("development", family)
    fresh = load_geographic_split("development", runs / NEW_FAMILY)
    if {s["activation_id"] for s in fresh} != NEW_AREAS or len(fresh) != 64:
        raise ValueError("Expected the 64 new training cases")
    cases = [s for s in legacy if activation(s) not in (*NEVER_FLOWN, *SELECTION)] + fresh
    for case in cases:
        require_training(case)
    if Counter(s["activation_id"] for s in cases) != dict.fromkeys(TRAINING_AREAS, 32):
        raise ValueError("Expected 32 paired cases per training area")
    if len({s["scenario_id"] for s in cases}) != len(cases):
        raise ValueError("Training case IDs overlap")
    return cases


def recorded_old(runs: Path, ids: set[str]) -> dict[tuple[str, str], tuple[float, str]]:
    stored = {}

    def add(source: str, controller: str, value: str, rows: list[dict]) -> None:
        for row in rows:
            sid = row["id"]
            if sid in ids:
                key = (sid, controller)
                if key in stored:
                    raise ValueError(f"Duplicate recorded result: {key}")
                stored[key] = (row[value], source)

    path = "water-free-20261126/results.json"
    if (runs / path).is_file():
        add(path, "no_intervention", "ha", [
            row for row in json.loads((runs / path).read_text())
            if row["partition"] == "development" and row["policy"] == "no_intervention" and row["config"] == "off"
        ])
    for stage in ("design", "confirmation"):
        for controller in ("finish_urgent_heuristic", "direct", "fair"):
            path = f"rules-20261225/{stage}/{controller}.json"
            if (runs / path).is_file():
                add(path, controller, "ha", json.loads((runs / path).read_text()))
    controller = "finish_limited_heuristic"
    path = "rules-limited-20261225/training.json"
    if (runs / path).is_file():
        add(path, controller, controller, json.loads((runs / path).read_text()))
    return stored


def run_cases(cases: list[dict], runs: Path, out: Path, *, probe: bool, shard: int, shards: int) -> None:
    legacy_ids = {s["scenario_id"] for s in cases if s["activation_id"] not in NEW_AREAS}
    originals = {s["scenario_id"]: s["hash"] for s in read_json_object(runs / OLD_FAMILY / "manifest.json")[
        "scenarios"]["development"] if s["scenario_id"] in legacy_ids}
    if set(originals) != legacy_ids:
        raise ValueError("Missing old training case hashes")
    stored = recorded_old(runs, legacy_ids)
    by_area = defaultdict(list)
    for case in cases:
        by_area[case["activation_id"]].append(case)
    selected = [[group[8], group[24]] for group in by_area.values()] if probe else by_area.values()
    selected = sorted((s for group in selected for s in group), key=lambda s: s["scenario_id"])
    path = out / ("probe.json" if probe else f"rows-{shard + 1}-of-{shards}.json")
    if path.exists():
        raise FileExistsError(path)
    rows = []
    for case in selected[shard::shards]:
        started = monotonic()
        old = old_physics(case)
        sid = case["scenario_id"]
        # The retained legacy cases must be exact pairs before their recorded areas can be used.
        if sid in originals and old["scenario_hash"] != originals[sid]:
            raise ValueError(f"Old scenario hash disagrees with the original: {sid}")
        old, corrected = with_water_model(with_fleet([old, case], 2), WATER)
        row = {"scenario_id": sid, "activation_id": case["activation_id"],
               "initial_ha": case["provenance"]["initial_burned_cells"] * case["grid"]["cell_size_m"] ** 2 / 1e4,
               "old_scenario_hash": old["provenance"]["fleet_override"]["original_scenario_hash"],
               "corrected_scenario_hash": case["scenario_hash"], "old": {}, "corrected": {}, "old_sources": {}}
        for controller in CONTROLLERS:
            recorded = stored.get((sid, controller))
            row["old"][controller], row["old_sources"][controller] = (
                recorded if recorded is not None else (fly_one(old, controller), "flown")
            )
            row["corrected"][controller] = fly_one(corrected, controller)
        row["seconds"] = monotonic() - started
        rows.append(row)
        if len(rows) % 25 == 0:
            print(path.name, len(rows), f"{mean(r['seconds'] for r in rows):.3f} s/case", flush=True)
    atomic_write(path, json.dumps(rows, indent=2))
    print(path.name, len(rows), f"{sum(r['seconds'] for r in rows):.2f} s of case time", flush=True)
    if probe:
        total = sum(len(group) * mean(r["seconds"] for r in rows if r["activation_id"] == area)
                    for area, group in by_area.items())
        print(f"Projected flight time on one process: {total / 60:.1f} minutes", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--family", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--shard", type=int, default=0, choices=(0, 1))
    parser.add_argument("--shards", type=int, default=1, choices=(1, 2))
    args = parser.parse_args()
    if args.shard >= args.shards or (args.probe and args.shards != 1):
        parser.error("Choose a valid shard, or run the probe unsharded")
    cases = load_training(args.runs, args.family)
    args.out.mkdir(parents=True, exist_ok=True)
    run_cases(cases, args.runs, args.out, probe=args.probe, shard=args.shard, shards=args.shards)


if __name__ == "__main__":
    main()
