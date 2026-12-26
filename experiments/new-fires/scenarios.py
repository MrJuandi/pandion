"""Cases of the likely difficult new fires, flown without aircraft (docs/NEW_FIRES.md). No rule or network flies here.

    scenarios.py terrain --inventory DIR --out DIR      heights of every likely difficult area (network, rasterio)
    scenarios.py fly --inventory DIR --out DIR          16 cases per area and their growth without aircraft
    scenarios.py report --out DIR                       difficult areas, and the draw between test and training

DIR of --inventory is the one that inventory.py wrote. The cases follow the recipe of the current family: eight draws of
wind and moisture per area (geographic_family), sourced heights, and foci and shifting wind (multi_ignition_family), here
with two draws of foci each instead of four. They belong to no split: their identifiers start with "geographic-new".
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import random

import numpy as np

from inventory import catalog, incident, select_scooping_source
from pandion import environment_family as environment
from pandion.geographic_family import DEVELOPMENT_SEED_STRIDE, generate_geographic_scenario
from pandion.geographic_integrated import run_geographic_integrated
from pandion.ignition_family import ignition_candidates
from pandion.multi_ignition_family import derive_scenario
from pandion.policy_artifact import atomic_write, check_new_directory, read_json_object, staged_directory
from pandion.terrain_acquire import _acquire_crops

DRAWS, FOCI_DRAWS = 8, 2
DIFFICULT_HA, DIFFICULT_CASES = 10.0, 8
TEST_AREAS, DRAW_SEED = 10, 20261225


def likely(inventory: Path) -> list[dict]:
    return [row for row in read_json_object(inventory / "inventory.json")["areas"] if not row["rejected"] and row["likely_difficult"]]


def package(key: str, raw: Path) -> Path:
    """What the builder reads: the two-layer GeoJSON copy of an older package (inventory.older_layers), if there is one."""
    layers = raw / f"{key}_layers.zip"
    return layers if layers.exists() else raw / f"{key}.zip"


def register(row: dict, raw: Path) -> str:
    """Make an area known to the scenario builder in this process only."""
    key = row["id"]
    download, cover = raw / f"{key}.zip", raw / f"{key}_clc2018.geojson"
    for path, digest in ((download, row["package_sha256"]), (cover, row["landcover_sha256"])):
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path}: not the file of the inventory")
    archive = package(key, raw)
    entry = incident({"code": row["fire"], "aoi": key.split("_")[1], "place": row["place"]}, archive)
    entry["country"] = " and ".join(row["countries"])  # Spanish heights only for areas wholly in Spain
    entry["products"]["del"].update(landcover_sha256=row["landcover_sha256"], download_url=row["source_url"],
                                    vector_filename=row["source_url"].rsplit("/", 1)[-1])  # some are gradings, not delineations
    catalog.ACTIVATIONS[key] = entry
    environment.CRS_BY_ACTIVATION[key] = entry["epsg"]
    if row["water"]["name"] == "Sea":
        catalog.SCOOPING_SOURCES[key] = [row["water"]]
    return key


def base_cases(row: dict, raw: Path, position: int) -> list[dict]:
    key = register(row, raw)
    base = catalog.build_cems_scenario(key, package(key, raw), landcover_path=raw / f"{key}_clc2018.geojson")
    cases = [generate_geographic_scenario(base, i, "new", seed_offset=DEVELOPMENT_SEED_STRIDE * position) for i in range(DRAWS)]
    grid, water = cases[0]["grid"], cases[0]["provenance"]["water_source"]
    middle = tuple(grid[f"origin_utm_{axis}_m"] + 2000.0 for axis in ("easting", "northing"))
    if select_scooping_source(base, middle)["utm_easting_m"] != row["water"]["utm_easting_m"] or abs(water["distance_km"] - row["water_km"]) > 0.001:
        raise ValueError(f"{key}: the water is not the one of the inventory")
    return cases


def terrain(inventory: Path, out: Path) -> None:
    groups = {row["id"]: base_cases(row, inventory / "raw", position) for position, row in enumerate(likely(inventory))}
    check_new_directory(out / "terrain", ValueError)
    with staged_directory(out / "terrain") as stage:
        _acquire_crops(groups, stage)


def area_cases(row: dict, raw: Path, position: int, heights: Path) -> list[dict]:
    parents, key = base_cases(row, raw, position), row["id"]
    grid = environment._assert_family_grids(parents, key)
    source = read_json_object(heights / "sources.json")[key]
    elevation, source = environment._read_dem(heights / environment.terrain_filename(key), grid, key, source)
    parents = [environment._enrich_scenario(p, elevation, source, audit=None, pilot_scenario=None, station_wind_factor=1.0, moisture_mode="emc_lag")
               for p in parents]
    return [derive_scenario(parent, i) for parent in parents for i in range(FOCI_DRAWS)]


def grown(case: dict) -> tuple[float, float]:
    outcomes = run_geographic_integrated(case, "no_intervention", _record_observations=False)["outcomes"]
    return outcomes["initial_burned_ha"], outcomes["final_burned_ha"]


def fly_area(task: tuple) -> dict:
    row, raw, position, out = task
    cases = area_cases(row, raw, position, out / "terrain")
    folder = out / "cases" / row["id"]
    folder.mkdir(parents=True, exist_ok=True)
    flights = []
    for case in cases:
        atomic_write(folder / f"{case['scenario_id']}.json", json.dumps(case, indent=2, allow_nan=False) + "\n")
        slope = deepcopy(case)  # the correction of D-129, only to know whether it would change the classification
        slope["fire"]["spread_distance"] = "along_slope"
        (start, end), (_, corrected) = grown(case), grown(slope)
        flights.append({"scenario_id": case["scenario_id"], "scenario_hash": case["scenario_hash"], "initial_ha": start, "final_ha": end,
                        "growth_ha": round(end - start, 4), "growth_along_slope_ha": round(corrected - start, 4),
                        "foci": len(case["provenance"]["foci"]), "dead_1h": case["fire"]["moisture"]["dead_1h"]})
    heights = np.array(cases[0]["fire"]["elevation_m"])
    parent = {"fuel_grid": cases[0]["fire"]["fuel_grid"], "burn_mask": base_cases(row, raw, position)[0]["fire"]["burn_mask"]}
    return {"id": row["id"], "fire": row["fire"], "place": row["place"], "countries": row["countries"], "event": row["event"],
            "dry_shrub_share": row["dry_shrub_share"], "water": row["water"]["name"], "water_km": round(row["water_km"], 1),
            "elevation_range_m": [float(heights.min()), float(heights.max())], "ignition_cells": len(ignition_candidates(parent)), "flights": flights}


def fly(inventory: Path, out: Path, workers: int) -> None:
    tasks = [(row, inventory / "raw", position, out) for position, row in enumerate(likely(inventory))]
    areas = []
    with get_context("spawn").Pool(workers) as pool:
        for area in pool.imap(fly_area, tasks):
            areas.append(area)
            print(area["id"], sorted(f["growth_ha"] for f in area["flights"]), flush=True)
    atomic_write(out / "growth.json", json.dumps({"areas": areas}, indent=1, ensure_ascii=False))


def draw(areas: list[dict]) -> dict[str, list[str]]:
    """Rules 2 and 3 of docs/NEW_FIRES.md: whole fires to the test, in a fixed random order, until it has ten areas."""
    difficult = [a for a in areas if sum(f["growth_ha"] > DIFFICULT_HA for f in a["flights"]) >= DIFFICULT_CASES]
    fires = sorted({a["fire"] for a in difficult})
    random.Random(DRAW_SEED).shuffle(fires)
    test: list[str] = []
    training: list[str] = []
    for fire in fires:
        ids = [a["id"] for a in difficult if a["fire"] == fire]
        (test if len(test) < TEST_AREAS else training).extend(ids)
    return {"test": test, "training": training, "not_difficult": [a["id"] for a in areas if a not in difficult]}


def report(out: Path) -> None:
    areas = read_json_object(out / "growth.json")["areas"]
    for a in sorted(areas, key=lambda a: -np.median([f["growth_ha"] for f in a["flights"]])):
        growth, slope = (np.array([f[name] for f in a["flights"]]) for name in ("growth_ha", "growth_along_slope_ha"))
        print(f"{a['id']} {a['place']}: over 10 ha {int((growth > DIFFICULT_HA).sum())}/16 (along the slope {int((slope > DIFFICULT_HA).sum())}), "
              f"median {np.median(growth):.0f}, most {growth.max():.0f} ha, {a['ignition_cells']} ignition cells, "
              f"{a['elevation_range_m'][0]:.0f}-{a['elevation_range_m'][1]:.0f} m, {a['water']} at {a['water_km']} km")
    result = draw(areas)
    print(json.dumps(result, indent=1))
    atomic_write(out / "draw.json", json.dumps(result, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("terrain", "fly", "report"))
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.step != "report" and args.inventory is None:
        parser.error("--inventory is needed")
    if args.step == "terrain":
        terrain(args.inventory, args.out)
    elif args.step == "fly":
        fly(args.inventory, args.out, args.workers)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
