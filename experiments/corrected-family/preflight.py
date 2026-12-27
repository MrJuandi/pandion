"""Refuse to train on anything but the corrected baseline.

    preflight.py --scenarios-dir DIR --imagery-dir DIR --maps DIR --updates N

On success it prints the comparison areas, which the training command must exclude.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

from experiments.rules.common import NEVER_FLOWN, SELECTION
from pandion.cems_catalog import COMPARISON_AREAS, incidents_for_split
from pandion.geographic_family import canonical_hash
from pandion.geographic_split import load_geographic_split
from pandion.identity import incident_group
from pandion.imagery_acquire import load_activation_image
from pandion.policy_artifact import file_hash, read_json_object

AREAS, CASES_PER_AREA = 41, 32
MAPS = ("learned_spread.npz", "learned_hold.npz", "learned_arrival.npz")
PROTECTED = frozenset(NEVER_FLOWN) | {incident_group(area) for split in ("validation", "reserved", "final_test")
                                      for area in incidents_for_split(split)}
NOT_TRAINED = frozenset(map(incident_group, (*SELECTION, *COMPARISON_AREAS)))


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_family(folder: Path) -> list[dict]:
    """The cases the command would train on, after checking every case it loads."""
    # The command trains on whatever it does not exclude: refuse protected areas before opening any case.
    listed = {entry["activation_id"] for entry in read_json_object(folder / "manifest.json")["scenarios"]["development"]}
    protected = sorted(area for area in listed if incident_group(area) in PROTECTED - NOT_TRAINED)
    require(not protected, f"protected areas in the training cases: {', '.join(protected)}")
    cases = load_geographic_split("development", folder)
    for case in cases:
        require(case["fire"].get("spread_distance") == "along_slope",
                f"{case['scenario_id']}: fire.spread_distance is not along_slope")
        require(case.get("water_model", {}).get("record_held_burning_drops") is True,
                f"{case['scenario_id']}: water_model.record_held_burning_drops is not true")
    training = [case for case in cases if incident_group(case["activation_id"]) not in NOT_TRAINED]
    counts = Counter(case["activation_id"] for case in training)
    require(len(counts) == AREAS and set(counts.values()) == {CASES_PER_AREA},
            f"expected {AREAS} training areas of {CASES_PER_AREA} cases, found {len(counts)} areas "
            f"and {len(training)} cases")
    return training


def check_images(images: Path, family: Path, cases: list[dict]) -> None:
    recorded = read_json_object(family / "manifest.json").get("terrain_correction", {}).get("imagery_manifest_sha256")
    require(recorded, f"{family}: the family does not record its images")
    require(recorded == file_hash(images / "sources.json"), f"{images}: not the images of this family")
    grids = {(case["activation_id"], canonical_hash([case["grid"], case["crs"]])): case for case in cases}
    for case in grids.values():
        load_activation_image(images, case)


def check_maps(maps: Path, family: Path, training: list[dict]) -> None:
    info = read_json_object(maps / "maps.json")
    require(info.get("sha256") == {name: file_hash(maps / name) for name in MAPS},
            f"{maps}: a map differs from the one recorded")
    collected = info.get("collected", {})
    require(collected.get("corrected") is True and collected.get("every") == 1,
            f"{maps}: not fitted on a complete corrected collection")
    require(collected.get("family_manifest_sha256") == file_hash(family / "manifest.json"),
            f"{maps}: fitted on another family")
    areas = [case["activation_id"] for case in collected["cases"]] + info["training_fires"] + info["stopping_fires"]
    apart = sorted({area for area in areas if incident_group(area) in NOT_TRAINED | PROTECTED})
    require(not apart, f"comparison, selection or protected areas in the data of the maps: {', '.join(apart)}")
    require(sorted(case["scenario_id"] for case in collected["cases"])
            == sorted(case["scenario_id"] for case in training), f"{maps}: fitted on other cases than the training ones")


def check(scenarios_dir: Path, imagery_dir: Path, maps: Path, updates: str) -> list[dict]:
    require(updates.isdigit() and int(updates) > 0, "UPDATES is not given: set it to the number of updates")
    training = check_family(scenarios_dir)
    check_images(imagery_dir, scenarios_dir, training)
    check_maps(maps, scenarios_dir, training)
    return training


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("scenarios-dir", "imagery-dir", "maps"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--updates", required=True)
    args = parser.parse_args()
    try:
        training = check(args.scenarios_dir, args.imagery_dir, args.maps, args.updates)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"refusing to train: {error}") from None
    print(f"preflight: {len(training)} training cases in {AREAS} areas; family, images and maps belong together",
          file=sys.stderr)
    print(*COMPARISON_AREAS)


if __name__ == "__main__":
    main()
