"""Apply the corrected physics to manifest-verified October cases."""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

from pandion.geographic_family import canonical_hash, validate_manifest_counts, write_family
from pandion.geographic_split import load_geographic_split
from pandion.ignition_family import SPLITS, ignition_candidates
from pandion.policy_artifact import check_new_directory, read_json_object

OLD_FAMILY = "geographic-multi-ignition-family-d73-20261006"
EXCLUSIONS = ("EMSR837_AOI17", "EMSR881")
MIN_CANDIDATES = 100
FAMILY_ID = "corrected-family-20261226"
CORRECTION_FIELDS = [
    "fire.spread_distance",
    "water_model.record_held_burning_drops",
    "provenance.corrected_family",
    "provenance.original_scenario_hash",
    "provenance.ignition_candidate_count",
    "scenario_hash",
]


def manifests(source: Path, parents: Path) -> tuple[dict, dict]:
    original = read_manifest(source)
    parent_manifest = read_manifest(parents)
    if original["parent_family"]["manifest_sha256"] != canonical_hash(parent_manifest):
        raise ValueError("Parent manifest hash differs from the original family's recorded parent")
    return original, parent_manifest


def read_manifest(folder: Path) -> dict:
    path = folder / "manifest.json"
    manifest = read_json_object(path)
    validate_manifest_counts(manifest, path)
    return manifest


def candidates_by_parent(cases: list[dict]) -> dict[str, tuple[dict, set]]:
    return {p["scenario_id"]: (p, set(ignition_candidates(p["fire"]))) for p in cases}


def matched_parent(case: dict, parents: dict) -> tuple[dict, set]:
    parent_id, _, _ = case["scenario_id"].rpartition("-mf")
    parent, candidates = parents[parent_id]
    if (case["provenance"]["multi_ignition_parent_scenario_hash"] != parent["scenario_hash"]
            or case["activation_id"] != parent["activation_id"]):
        raise ValueError(f"{case['scenario_id']}: parent does not match the recorded lineage")
    return parent, candidates


def apply_correction(case: dict, candidates: set) -> dict:
    sid = case["scenario_id"]
    count = len(candidates)
    if count < MIN_CANDIDATES:
        raise ValueError(f"{case['activation_id']}: {count} ignition candidate cells, minimum is {MIN_CANDIDATES}")
    provenance = case["provenance"]
    water = case.get("water_model", {})
    if ("spread_distance" in case["fire"] or "record_held_burning_drops" in water
            or any(k in provenance for k in ("corrected_family", "original_scenario_hash", "ignition_candidate_count"))):
        raise ValueError(f"{sid}: correction fields already present")
    child = {**case, "fire": {**case["fire"], "spread_distance": "along_slope"},
             "water_model": {**water, "record_held_burning_drops": True},
             "provenance": {**provenance, "corrected_family": FAMILY_ID,
                            "original_scenario_hash": case["scenario_hash"], "ignition_candidate_count": count}}
    child.pop("scenario_hash")
    child["scenario_hash"] = canonical_hash(child)
    return child


def build(source: Path, parents: Path, output: Path, exclusions: tuple[str, ...]) -> dict:
    check_new_directory(output)
    original, _ = manifests(source, parents)
    excluded = set(exclusions)
    unknown = excluded.difference(EXCLUSIONS)
    if unknown:
        raise ValueError(f"Unknown exclusion: {', '.join(sorted(unknown))}")
    present = {e["activation_id"] for split in SPLITS for e in original["scenarios"][split]}
    if excluded - present:
        raise ValueError(f"Exclusion removes no cases: {', '.join(sorted(excluded - present))}")
    split_cases, affected, entries = {}, {}, {}
    excluded_counts = defaultdict(set)
    for split in SPLITS:
        parent_cases = candidates_by_parent(load_geographic_split(split, parents))
        old_entries = {e["scenario_id"]: e for e in original["scenarios"][split]}
        split_cases[split], entries[split] = [], []
        for case in load_geographic_split(split, source):
            _, candidates = matched_parent(case, parent_cases)
            area = case["activation_id"]
            ineligible = [focus["centre_row_col"] for focus in case["provenance"]["foci"]
                          if tuple(focus["centre_row_col"]) not in candidates]
            if ineligible:
                affected.setdefault(area, {})[case["scenario_id"]] = ineligible
            if area in excluded:
                excluded_counts[area].add(len(candidates))
                continue
            child = apply_correction(case, candidates)
            split_cases[split].append(child)
            entries[split].append({**old_entries[case["scenario_id"]], "hash": child["scenario_hash"]})
        if not split_cases[split]:
            raise ValueError(f"Exclusions remove all cases from {split}")
    reasons = {}
    for area, values in sorted(excluded_counts.items()):
        if min(values) >= MIN_CANDIDATES:
            raise ValueError(f"{area}: all parents meet the {MIN_CANDIDATES}-candidate minimum")
        counts = ", ".join(str(value) for value in sorted(values))
        reasons[area] = f"{counts} ignition candidate cells; below {MIN_CANDIDATES}, pending owner decision"
    manifest = deepcopy(original)
    counts = {split: len(cases) for split, cases in split_cases.items()}
    manifest.update(
        family_id=FAMILY_ID,
        description="Recorded October cases with the corrected slope distance and held-drop accounting.",
        counts={**counts, "total": sum(counts.values())},
        incidents_by_split={split: [area for area in areas if area not in excluded]
                            for split, areas in original["incidents_by_split"].items()},
        scenarios=entries,
        correction={
            "reference_family": source.name, "reference_manifest_sha256": canonical_hash(original),
            "min_candidates": MIN_CANDIDATES, "spread_distance": "along_slope", "record_held_burning_drops": True,
            "excluded_areas": reasons,
            "ineligible_october_foci": affected,
        },
    )
    write_family(output, manifest, split_cases)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "parents", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--exclude-areas", nargs="+", required=True, metavar="KEY")
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.parents, args.out, tuple(args.exclude_areas))["counts"]))


if __name__ == "__main__":
    main()
