"""Copy the development family with the heights of the displaced-height areas read again at the cell centres (D-113).

    heights.py build  --old FAMILY --images IMAGERY --out DIR
    heights.py verify --old FAMILY --images IMAGERY --out DIR

The areas come from the terrain source recorded in each case. EMSR837 and the validation, reserved and
final-test incidents are left out without opening their cases.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from importlib import import_module
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from experiments.rules.common import SELECTION
from pandion.cems_catalog import COMPARISON_AREAS
from pandion.environment_family import _assert_family_grids, _read_dem, terrain_filename
from pandion.geographic_family import canonical_hash, validate_manifest_counts, write_family
from pandion.identity import incident_group
from pandion.imagery_acquire import load_activation_image, read_imagery_manifest
from pandion.landscape import read_ascii_grid, sample_points
from pandion.policy_artifact import file_hash, local_filename, read_json_object, staged_directory
from pandion.terrain_acquire import _acquire_crops, native_cell_centres, native_dem_url

FAMILY_ID = "corrected-baseline-20261226"
NATIVE = "bilinear at cell centres from the native grid"
EXPECTED = (28, 4)  # areas to correct: training and selection
PROTECTED = import_module("experiments.corrected-family.preflight").PROTECTED
CHANGED = frozenset({"fire.elevation_m", "environment.terrain.source", "provenance.terrain_correction", "scenario_hash"})


def development(folder: Path) -> tuple[dict, list[dict], dict]:
    """Manifest, permitted development cases and their manifest entries, with every hash checked."""
    manifest_path = folder / "manifest.json"
    manifest = read_json_object(manifest_path)
    validate_manifest_counts(manifest, manifest_path)
    cases, entries = [], {}
    for entry in manifest["scenarios"]["development"]:
        area = entry["activation_id"]
        if incident_group(area) in PROTECTED:
            continue
        sid = local_filename(entry["scenario_id"], manifest_path)
        case = read_json_object(folder / "development" / f"{sid}.json")
        digest = canonical_hash({key: value for key, value in case.items() if key != "scenario_hash"})
        if (case["split"] != "development" or case["scenario_id"] != sid or case["activation_id"] != area
                or case["seed"] != entry["seed"] or case["scenario_hash"] != digest or entry["hash"] != digest
                or sid in entries):
            raise ValueError(f"{sid}: invalid case identity")
        cases.append(case)
        entries[sid] = entry
    return manifest, cases, entries


def areas_to_correct(cases: list[dict]) -> dict[str, list[dict]]:
    """Cases of each area whose IGN heights were not read at the cell centres."""
    groups = defaultdict(list)
    for case in cases:
        source = case["environment"]["terrain"]["source"]
        if source["provider"] == "IGN/CNIG":
            if source["resampling"] != NATIVE:
                groups[case["activation_id"]].append(case)
        elif source["dataset"] != "GLO-30 Public DSM":
            raise ValueError(f"{case['activation_id']}: unknown terrain source")
    selection = sum(incident_group(area) in SELECTION for area in groups)
    if (len(groups) - selection, selection) != EXPECTED:
        raise ValueError(f"expected {EXPECTED[0]} training and {EXPECTED[1]} selection areas to correct, "
                         f"found {len(groups) - selection} and {selection}")
    return dict(sorted(groups.items()))


def corrected(case: dict, heights: list, source: dict) -> dict:
    result = deepcopy(case)
    result["fire"]["elevation_m"] = heights
    result["environment"]["terrain"]["source"] = source
    result["provenance"]["terrain_correction"] = {
        "family_id": FAMILY_ID, "previous_scenario_hash": result.pop("scenario_hash"),
        "terrain_source": {key: source[key] for key in ("provider", "dataset", "resampling", "native_sha256")},
    }
    result["scenario_hash"] = canonical_hash(result)
    return result


def build(old: Path, images: Path, out: Path) -> None:
    manifest, cases, entries = development(old)
    groups = areas_to_correct(cases)
    with staged_directory(out) as stage:
        crops = stage / "terrain"
        crops.mkdir()
        sources = _acquire_crops(groups, crops)
        heights = {area: _read_dem(crops / terrain_filename(area), _assert_family_grids(group, area), area,
                                   sources[area])[0] for area, group in groups.items()}
        cases = [corrected(case, heights[area], sources[area]) if (area := case["activation_id"]) in groups else case
                 for case in cases]
        areas = sorted({case["activation_id"] for case in cases})
        source_images = read_imagery_manifest(images)
        assets = {area: source_images["activations"][area] for area in areas}
        new_images = stage / "training-images"
        new_images.mkdir()
        for asset in assets.values():
            copyfile(images / asset["array"], new_images / asset["array"])
        (new_images / "sources.json").write_text(json.dumps({**source_images, "activations": assets}, indent=2) + "\n")
        write_family(stage / "training-family", {
            **manifest, "family_id": FAMILY_ID,
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "terrain_correction": {"previous_family_manifest_sha256": file_hash(old / "manifest.json"),
                                   "terrain_sources_sha256": file_hash(crops / "sources.json"),
                                   "imagery_manifest_sha256": file_hash(new_images / "sources.json")},
            "counts": {"development": len(cases), "total": len(cases)},
            "incidents_by_split": {"development": areas},
            "scenarios": {"development": [{**entries[c["scenario_id"]], "hash": c["scenario_hash"]} for c in cases]},
        }, {"development": cases})


def differences(old: object, new: object, path: str = "") -> set[str]:
    """Dotted paths of the values that differ between two cases."""
    if path not in CHANGED and isinstance(old, dict) and isinstance(new, dict):
        return set().union(*(differences(old.get(key), new.get(key), f"{path}.{key}" if path else key)
                             for key in old.keys() | new.keys()), set())
    return set() if old == new else {path}


def verify(old: Path, images: Path, out: Path) -> None:
    _, original, _ = development(old)
    manifest, new, _ = development(out / "training-family")
    before = {case["scenario_id"]: case for case in original}
    groups = areas_to_correct(original)
    new_images = out / "training-images"
    old_assets = read_imagery_manifest(images)["activations"]
    assets = read_imagery_manifest(new_images)["activations"]
    areas = {case["activation_id"] for case in original}
    if (len(new) != len(before) or {case["scenario_id"] for case in new} != set(before)
            or set(manifest["scenarios"]) != {"development"} or manifest["family_id"] != FAMILY_ID
            or set(assets) != areas or not set(COMPARISON_AREAS) <= areas
            or any(asset != old_assets[area] for area, asset in assets.items())
            or manifest["terrain_correction"]["imagery_manifest_sha256"] != file_hash(new_images / "sources.json")):
        raise ValueError("family or imagery membership changed")
    terrain = read_json_object(out / "terrain" / "sources.json")
    heights, grids = {}, set()
    for area, group in groups.items():
        source, grid = terrain[area], _assert_family_grids(group, area)
        crop, aligned = out / "terrain" / source["native_file"], out / "terrain" / terrain_filename(area)
        xy = native_cell_centres(grid)
        values = _read_dem(aligned, grid, area, source)[0]
        if (file_hash(crop) != source["native_sha256"] or source["url"] != native_dem_url(*xy)
                or not np.allclose(values, sample_points(read_ascii_grid(crop), *xy), atol=.0051, rtol=0)):
            raise ValueError(f"{area}: terrain source mismatch")
        heights[area] = values
    for case in new:
        area, previous = case["activation_id"], before[case["scenario_id"]]
        changed = differences(previous, case)
        if area in groups:
            if (changed != CHANGED or case["fire"]["elevation_m"] != heights[area]
                    or case["environment"]["terrain"]["source"] != terrain[area]
                    or case["provenance"]["terrain_correction"]["previous_scenario_hash"] != previous["scenario_hash"]):
                raise ValueError(f"{case['scenario_id']}: unexpected case change: {sorted(changed)}")
        elif changed:
            raise ValueError(f"{case['scenario_id']}: unexpected case change: {sorted(changed)}")
        key = area, canonical_hash([case["grid"], case["crs"]])
        if key not in grids:
            load_activation_image(new_images, case)
            grids.add(key)
    changed_cases = sum(case["activation_id"] in groups for case in new)
    print(f"Verified {len(new)} cases: {changed_cases} with only {', '.join(sorted(CHANGED))} changed, "
          f"{len(new) - changed_cases} identical. {len(grids)} image grids load and match.")
    print(f"family manifest SHA-256: {file_hash(out / 'training-family' / 'manifest.json')}")
    print(f"imagery manifest SHA-256: {file_hash(new_images / 'sources.json')}\n")
    print("| Area | Mean absolute change (m) | Largest absolute change (m) | Native crop SHA-256 |")
    print("|---|---:|---:|---|")
    originals = {case["activation_id"]: case["fire"]["elevation_m"] for case in original}
    for area in groups:
        delta = np.abs(np.asarray(heights[area]) - np.asarray(originals[area]))
        print(f"| {area} | {delta.mean():.3f} | {delta.max():.2f} | {terrain[area]['native_sha256']} |")
    print(f"\nUnchanged areas ({len(areas - set(groups))}): {', '.join(sorted(areas - set(groups)))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "verify"))
    for name in ("old", "images", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    (build if args.command == "build" else verify)(args.old, args.images, args.out)


if __name__ == "__main__":
    main()
