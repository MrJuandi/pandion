"""Cases of the corrected family (D-129, D-153) over the new difficult areas. No rule or network flies here.

    corrected.py build --raw DIR --terrain DIR --out DIR     the final test and the new training areas, in two folders
    corrected.py fly --out DIR                               growth of each case without aircraft
    corrected.py report --out DIR

With --training-areas JSON, build and fly only the registered development areas listed in that file.
DIR of --raw holds the packages and CORINE extracts with the names of the catalogue. Terrain can be grouped by area
or share one sources.json. Do not fly anything over final-test until the recipe and the weights are fixed.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from pandion import environment_family as environment
from pandion.cems_catalog import ACTIVATIONS, build_cems_scenario, incidents_for_split, landcover_filename, raw_package_name
from pandion.geographic_family import DEVELOPMENT_SEED_STRIDE, generate_geographic_scenario, write_family
from pandion.geographic_integrated import run_geographic_integrated
from pandion.multi_ignition_family import derive_scenario
from pandion.policy_artifact import atomic_write, check_new_directory, read_json_object

DRAWS, FOCI_DRAWS = 8, 4  # as in the development areas of the current family
MIN_CANDIDATES = 100
TRAINING = ("EMSR678_AOI01", "EMSR812_AOI01")
FAMILIES = {"final-test": ("final_test", incidents_for_split("final_test")), "training": ("development", TRAINING)}
DIFFICULT_HA = 10.0


def training_families(path: Path) -> dict:
    areas = json.loads(path.read_text())
    development = set(incidents_for_split("development"))
    if (not isinstance(areas, list) or not areas
            or any(not isinstance(key, str) or key not in development for key in areas)
            or len(areas) != len(set(areas))):
        raise ValueError(f"{path}: expected a nonempty list of distinct development areas")
    return {"training": ("development", tuple(areas))}


def area_cases(key: str, split: str, raw: Path, terrain: Path) -> list[dict]:
    """A training area gets the seeds that geographic_family gives it with every development area."""
    position = incidents_for_split(split).index(key)
    base = build_cems_scenario(key, raw / raw_package_name(key), landcover_path=raw / landcover_filename(key))
    parents = [generate_geographic_scenario(base, i, split, seed_offset=DEVELOPMENT_SEED_STRIDE * position) for i in range(DRAWS)]
    grid = environment._assert_family_grids(parents, key)
    if not (terrain / "sources.json").is_file():
        terrain = terrain / key
    elevation, source = environment._read_dem(terrain / environment.terrain_filename(key), grid, key,
                                              read_json_object(terrain / "sources.json")[key])
    parents = [environment._enrich_scenario(p, elevation, source, audit=None, pilot_scenario=None, station_wind_factor=1.0,
                                            moisture_mode="emc_lag") for p in parents]
    return [derive_scenario(p, i, min_candidates=MIN_CANDIDATES, corrected=True) for p in parents for i in range(FOCI_DRAWS)]


def build(raw: Path, terrain: Path, out: Path, families: dict = FAMILIES) -> None:
    for name, (split, areas) in families.items():
        check_new_directory(out / name)
        cases = [case for key in areas for case in area_cases(key, split, raw, terrain)]
        manifest = {
            "schema_version": "nightjar-geographic-multi-ignition-family-0.2", "family_id": f"new-fires-corrected-{name}",
            "description": "New difficult fires with the corrections of D-129 (docs/NEW_FIRES.md).", "source_kind": "copernicus_cems",
            "multi_ignition": {"experimental_seed": 0, "min_candidates": MIN_CANDIDATES, "corrected": True,
                               "parents_per_area": DRAWS, "scenarios_per_parent": FOCI_DRAWS},
            "counts": {split: len(cases), "total": len(cases)}, "incidents_by_split": {split: list(areas)},
            "scenarios": {split: [{"scenario_id": c["scenario_id"], "hash": c["scenario_hash"], "source_kind": c["source_kind"],
                                   "activation_id": c["activation_id"], "seed": c["seed"],
                                   "source_zip_sha256": c["provenance"]["source_zip_sha256"]} for c in cases]}}
        write_family(out / name, manifest, {split: cases})
        print(name, len(cases), "cases")


def grown(path: Path) -> dict:
    case = read_json_object(path)
    end = run_geographic_integrated(case, "no_intervention", _record_observations=False)["outcomes"]
    return {"scenario_id": case["scenario_id"], "scenario_hash": case["scenario_hash"], "area": case["activation_id"],
            "growth_ha": round(end["final_burned_ha"] - end["initial_burned_ha"], 4)}


def fly(out: Path, workers: int, families: dict = FAMILIES) -> None:
    paths = []
    for name, (split, areas) in families.items():
        for path in sorted((out / name / split).glob("*.json")):
            if read_json_object(path)["activation_id"] not in areas:
                raise ValueError(f"{path}: area outside the requested family")
            paths.append(path)
    if not paths:
        raise ValueError("no cases to fly")
    if workers == 1:
        rows = list(map(grown, paths))
    else:
        with get_context("spawn").Pool(workers) as pool:
            rows = pool.map(grown, paths, chunksize=4)
    target = out / "training" if families is not FAMILIES else out
    atomic_write(target / "growth.json", json.dumps(rows, indent=1))


def report(out: Path, families: dict = FAMILIES) -> None:
    target = out / "training" if families is not FAMILIES else out
    rows = json.loads((target / "growth.json").read_text())
    for name, (_, areas) in families.items():
        total = 0
        for key in areas:
            growth = np.array([row["growth_ha"] for row in rows if row["area"] == key])
            total += int((growth > DIFFICULT_HA).sum())
            print(f"{key} {ACTIVATIONS[key]['name']}: over 10 ha {int((growth > DIFFICULT_HA).sum())}/{len(growth)}, "
                  f"median {np.median(growth):.0f}, most {growth.max():.0f} ha")
        print(f"{name}: {total} of {sum(row['area'] in areas for row in rows)} cases grow over 10 ha\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("build", "fly", "report"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--terrain", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--training-areas", type=Path)
    args = parser.parse_args()
    families = training_families(args.training_areas) if args.training_areas else FAMILIES
    if args.step == "build":
        if args.raw is None or args.terrain is None:
            parser.error("--raw and --terrain are needed")
        build(args.raw, args.terrain, args.out, families)
    elif args.step == "fly":
        fly(args.out, args.workers, families)
    else:
        report(args.out, families)


if __name__ == "__main__":
    main()
