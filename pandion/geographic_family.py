"""Real-world geographic scenario family generator for Pandion.

This module builds a versioned suite of real-incident decision scenarios ('nightjar-geographic-family-0.1')
across disjoint splits to prevent benchmark overfitting and data leakage:
- 'development': Scenarios derived from Copernicus EMSR578 (Artesa de Segre, Catalonia / UTM 31N),
  plus optional registered development incidents (``cems_catalog.incidents_for_split``)
- 'validation': Scenarios derived from Copernicus EMSR590 (Las Hurdes / Sierra de Francia, Extremadura / UTM 30N)
- 'reserved': Scenarios derived from Copernicus EMSR592 (Landiras, Gironde, France / UTM 30N) and
  EMSR600 (Massarosa, Tuscany, Italy / UTM 32N)

Each scenario incorporates real Scott & Burgan 40 fuels, the nearest water body that passes the
CL-415 scooping screen (CEMS hydrography or a reviewed external source), satellite-derived initial burn perimeters, CL-415 operational parameters,
and controlled environmental ensembles (wind, moisture, observation delay).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from copy import deepcopy
from hashlib import sha256
from itertools import repeat
import json
from math import hypot, isfinite
from multiprocessing import get_context
import os
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np

from .cems_catalog import (
    ACTIVATIONS,
    SCOOPING_SOURCES,
    build_cems_scenario,
    incidents_for_split,
    landcover_filename,
    raw_package_name,
)
from .policy_artifact import check_new_directory, local_filename, staged_directory
from .geodesy import epsg_for_utm_zone

FAMILY_SCHEMA_VERSION = "nightjar-geographic-family-0.1"

# Base seeds per split for deterministic generation
SPLIT_BASE_SEEDS = {
    "development": 100000,
    "validation": 200000,
    "reserved": 300000,
}
OTHER_SPLIT_BASE_SEED = 400000
FINAL_TEST_BASE_SEED = 500000  # D-153; the cases that chose those areas used the band above
DEVELOPMENT_SEED_STRIDE = 1000

# Plausible synoptic midflame wind regimes for summer Iberian heatwaves (east, north in m/s)
WIND_ENSEMBLES = [
    (1.5, 1.5),   # moderate SW -> NE
    (0.8, 2.2),   # moderate S -> N
    (-1.5, 1.8),  # moderate SE -> NW
    (2.5, 0.5),   # brisk W -> E
    (0.0, 2.8),   # brisk S -> N
    (1.8, -1.0),  # moderate NW -> SE
]

# Fuel moisture ensemble (D-74): the four paired standard scenarios of Scott and
# Burgan (2005, RMRS-GTR-153, tables 3 and 4), from very low dead moisture with
# fully cured herbaceous fuel (D1L1) to high dead moisture with green fuel (D4L4).
# Dead herbaceous moisture follows the 1-h value. A spread of fire days, not a
# climatology of the incidents.
MOISTURE_ENSEMBLES = [
    {"dead_1h": 0.03, "dead_10h": 0.04, "dead_100h": 0.05, "dead_herbaceous": 0.03, "live_herbaceous": 0.30, "live_woody": 0.60},  # D1L1 very low
    {"dead_1h": 0.06, "dead_10h": 0.07, "dead_100h": 0.08, "dead_herbaceous": 0.06, "live_herbaceous": 0.60, "live_woody": 0.90},  # D2L2 low
    {"dead_1h": 0.09, "dead_10h": 0.10, "dead_100h": 0.11, "dead_herbaceous": 0.09, "live_herbaceous": 0.90, "live_woody": 1.20},  # D3L3 moderate
    {"dead_1h": 0.12, "dead_10h": 0.13, "dead_100h": 0.14, "dead_herbaceous": 0.12, "live_herbaceous": 1.20, "live_woody": 1.50},  # D4L4 high
]

# Satellite pass intervals and report delivery latencies (seconds)
OBSERVATION_CADENCES = [
    {"interval_s": 300.0, "delay_s": 60.0},   # 5-min UAV / fast sensor
    {"interval_s": 600.0, "delay_s": 90.0},   # 10-min surveillance
    {"interval_s": 900.0, "delay_s": 120.0},  # 15-min tactical satellite
]


def canonical_hash(value: object) -> str:
    """Return SHA-256 hex digest of a JSON-serializable object with canonical formatting."""
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_manifest_counts(manifest: dict, path: Path) -> None:
    counts = manifest.get("counts")
    if counts is None:  # Older manifests only record membership.
        return
    splits = manifest.get("scenarios")
    if (not isinstance(splits, dict) or not isinstance(counts, dict)
            or set(counts) != set(splits) | {"total"}
            or any(not isinstance(entries, list) for entries in splits.values())
            or any(type(counts.get(split)) is not int or counts[split] != len(entries) for split, entries in splits.items())
            or type(counts.get("total")) is not int or counts["total"] != sum(map(len, splits.values()))):
        raise ValueError(f"{path}: manifest counts disagree with scenario membership")


def write_family(output: Path, manifest: dict, splits: dict, *, final_newline: bool = True) -> None:
    newline = "\n" if final_newline else ""
    with staged_directory(output) as stage:
        for split, scenarios in splits.items():
            split_path = stage / local_filename(split, output)
            split_path.mkdir()
            for scenario in scenarios:
                name = local_filename(scenario["scenario_id"], output)
                with (split_path / f"{name}.json").open("x", encoding="utf-8") as file:
                    file.write(json.dumps(scenario, indent=2, allow_nan=False) + newline)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + newline, encoding="utf-8")


def slice_tactical_aoi(
    cems_scenario: dict[str, Any],
    center_row: int | None = None,
    center_col: int | None = None,
    window_rows: int = 50,
    window_cols: int = 50,
) -> dict[str, Any]:
    """Slice a tactical sub-window from a large CEMS scenario centered on active perimeter.

    Ensures the sub-window preserves fuels, burn perimeter, water mask, and updates origins.
    """
    label = cems_scenario.get("scenario_id", "CEMS scenario")
    try:
        grid_meta = cems_scenario["grid"]
        rows, cols = grid_meta["rows"], grid_meta["cols"]
        shape = (rows, cols)
        size = float(grid_meta["cell_size_m"])
        origins = (grid_meta["origin_utm_easting_m"], grid_meta["origin_utm_northing_m"])
        fuel_grid, water_mask, burn_mask = (np.asarray(cems_scenario[k]) for k in ("fuel_grid", "water_mask", "burn_mask"))
        if (min(rows, cols, window_rows, window_cols, size) <= 0 or not all(isfinite(v) for v in (size, *origins))
                or any(a.shape != shape or a.dtype.kind not in "biuf" or not np.isfinite(a).all()
                       for a in (fuel_grid, water_mask, burn_mask))):
            raise ValueError("invalid grid metadata, non-finite cells or inconsistent grid shapes")
        if (np.any(fuel_grid < 0) or np.any(fuel_grid > np.iinfo(np.int32).max)
                or np.any(fuel_grid != np.trunc(fuel_grid))
                or any(not np.isin(mask, (0, 1)).all() for mask in (water_mask, burn_mask))):
            raise ValueError("fuel codes must be nonnegative integers and masks must be boolean")
        fuel_grid = fuel_grid.astype(np.int32)
        water_mask, burn_mask = water_mask.astype(bool), burn_mask.astype(bool)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label}: {exc}") from exc
    cell_size = size

    if center_row is None or center_col is None:
        # Find centroid of burned cells
        burned_indices = np.argwhere(burn_mask)
        if len(burned_indices) > 0:
            center_row = int(np.mean(burned_indices[:, 0]))
            center_col = int(np.mean(burned_indices[:, 1]))
        else:
            center_row = rows // 2
            center_col = cols // 2

    # Clamp window boundaries
    r0 = max(0, min(rows - window_rows, center_row - window_rows // 2))
    c0 = max(0, min(cols - window_cols, center_col - window_cols // 2))
    r1 = min(rows, r0 + window_rows)
    c1 = min(cols, c0 + window_cols)

    sub_fuel = fuel_grid[r0:r1, c0:c1].tolist()
    sub_water = water_mask[r0:r1, c0:c1].tolist()
    sub_burn = burn_mask[r0:r1, c0:c1].tolist()

    sub_origin_x = grid_meta["origin_utm_easting_m"] + c0 * cell_size
    sub_origin_y = grid_meta["origin_utm_northing_m"] + r0 * cell_size
    cell_area_ha = (cell_size**2) / 10000.0

    return {
        "rows": r1 - r0,
        "cols": c1 - c0,
        "cell_size_m": cell_size,
        "origin_utm_easting_m": round(sub_origin_x, 2),
        "origin_utm_northing_m": round(sub_origin_y, 2),
        "extent_ha": round((r1 - r0) * (c1 - c0) * cell_area_ha, 2),
        "fuel_grid": sub_fuel,
        "water_mask": sub_water,
        "burn_mask": sub_burn,
        "r0": r0,
        "c0": c0,
    }


def select_scooping_source(cems_scenario: dict[str, Any], centre_utm: tuple[float, float]) -> dict[str, Any]:
    """Nearest water body a CL-415 can scoop from, measured from the tactical window centre.

    Candidates are the CEMS hydrography bodies that pass the scooping screen
    (``cems_catalog.SCOOPING_MIN_*``) and, for real CEMS incidents, the reviewed
    external sources in ``cems_catalog.SCOOPING_SOURCES``. There is no silent
    fallback: an incident without an eligible source is rejected.
    """
    activation = cems_scenario.get("activation_id", "EMSR578")
    candidates = [dict(wp, origin="cems_hydrography") for wp in cems_scenario.get("water_scooping_waypoints", [])
                  if wp.get("eligible_for_scooping") is True]
    if cems_scenario.get("source_kind") != "synthetic_fixture":
        candidates += [dict(src, origin="registered_external") for src in SCOOPING_SOURCES.get(activation, [])]
    if not candidates:
        raise ValueError(f"{activation}: no water body suitable for CL-415 scooping in the CEMS hydrography; "
                         "register a reviewed source in cems_catalog.SCOOPING_SOURCES")
    for candidate in candidates:
        candidate["distance_km"] = round(hypot(candidate["utm_easting_m"] - centre_utm[0],
                                               candidate["utm_northing_m"] - centre_utm[1]) / 1000.0, 3)
    chosen = min(candidates, key=lambda c: (c["distance_km"], c.get("name", "")))
    return {key: chosen.get(key) for key in ("name", "origin", "utm_easting_m", "utm_northing_m", "area_ha",
                                             "extent_m", "shore_clearance_m", "distance_km", "reference")}


def generate_geographic_scenario(
    cems_scenario: dict[str, Any],
    index: int,
    split: str,
    window_rows: int = 40,
    window_cols: int = 40,
    horizon_s: float = 3600.0,
    seed_offset: int = 0,
) -> dict[str, Any]:
    """Generate a single deterministic decision scenario from a CEMS base scenario."""
    base_seed = FINAL_TEST_BASE_SEED if split == "final_test" else SPLIT_BASE_SEEDS.get(split, OTHER_SPLIT_BASE_SEED)
    seed = base_seed + seed_offset + index
    rng = random.Random(seed)

    # 1. Slice tactical window around burn perimeter
    tactical = slice_tactical_aoi(
        cems_scenario,
        window_rows=window_rows,
        window_cols=window_cols,
    )

    # 2. Select environmental variations
    wind_to = list(rng.choice(WIND_ENSEMBLES))
    moisture = deepcopy(rng.choice(MOISTURE_ENSEMBLES))
    cadence = rng.choice(OBSERVATION_CADENCES)

    # 3. Build observation schedule
    obs_schedule = []
    t = 0.0
    while t <= horizon_s:
        delivered_t = min(horizon_s, t + cadence["delay_s"])
        obs_schedule.append({
            "source_id": f"survey-{int(t)}s",
            "observed_at_s": round(t, 1),
            "available_at_s": round(delivered_t, 1),
            "delivered_at_s": round(delivered_t, 1),
            "coverage": "all",
        })
        t += cadence["interval_s"]

    # 4. Configure aircraft initial position and water sources
    waypoints = cems_scenario.get("water_scooping_waypoints", [])
    centre_utm = (tactical["origin_utm_easting_m"] + tactical["cols"] * tactical["cell_size_m"] / 2,
                  tactical["origin_utm_northing_m"] + tactical["rows"] * tactical["cell_size_m"] / 2)
    water_source = select_scooping_source(cems_scenario, centre_utm)
    refill_utm = [water_source["utm_easting_m"], water_source["utm_northing_m"]]

    # Aircraft initial position: patrol point offset from fire
    ac_x = tactical["origin_utm_easting_m"] + (tactical["cols"] * 0.8) * tactical["cell_size_m"]
    ac_y = tactical["origin_utm_northing_m"] + (tactical["rows"] * 0.8) * tactical["cell_size_m"]

    act_id = cems_scenario.get("activation_id", "EMSR578")
    scenario_id = f"geographic-{split[:3]}-{act_id.lower()}-{index:02d}"
    base_provenance = deepcopy(cems_scenario.get("provenance", {}))
    source_kind = cems_scenario.get("source_kind") or (
        "copernicus_cems" if base_provenance.get("source_zip_sha256") else "synthetic_fixture"
    )
    source_grid = cems_scenario["grid"]
    crop = {"r0": tactical["r0"], "c0": tactical["c0"], "rows": tactical["rows"], "cols": tactical["cols"],
            "origin_utm_easting_m": tactical["origin_utm_easting_m"],
            "origin_utm_northing_m": tactical["origin_utm_northing_m"], "crs": deepcopy(cems_scenario.get("crs", {}))}

    scenario = {
        "schema_version": "nightjar-geographic-scenario-0.1",
        "source_kind": source_kind,
        "scenario_id": scenario_id,
        "split": split,
        "seed": seed,
        "activation_id": act_id,
        "name": f"{cems_scenario.get('name', 'Wildfire')} Tactical Scenario {index:02d}",
        "provenance": {
            **base_provenance,
            "family": FAMILY_SCHEMA_VERSION,
            "source_activation": act_id,
            "source_kind": source_kind,
            "parent_scenario_hash": canonical_hash(cems_scenario),
            "base_grid": {"rows": source_grid["rows"], "cols": source_grid["cols"],
                          "origin_utm_easting_m": source_grid["origin_utm_easting_m"],
                          "origin_utm_northing_m": source_grid["origin_utm_northing_m"],
                          "cell_size_m": source_grid["cell_size_m"]},
            "crop": crop,
            "coordinate_contract": {
                "grid_origin": "southwest cell boundary in projected CRS meters",
                "array_axes": "row increases north; column increases east",
                "source_sampling": "cell centers at origin + (index + 0.5) * resolution",
                "drop_targets": "discrete cell-anchor proxies at local (column * resolution, row * resolution); not measured physical drop centers",
                "terrain_coverage": "fuel code 0 combines water, nonburnable, unmapped, and unavailable coverage; no independent source-coverage mask",
            },
            "water_source": water_source,
            "assumptions": {"fuel_crosswalk": "inferred", "wind": "synthetic", "moisture": "synthetic",
                            "survey_schedule": "synthetic", "topography": "flat"},
        },
        "crs": cems_scenario.get("crs", {}),
        "grid": {
            "rows": tactical["rows"],
            "cols": tactical["cols"],
            "cell_size_m": tactical["cell_size_m"],
            "origin_utm_easting_m": tactical["origin_utm_easting_m"],
            "origin_utm_northing_m": tactical["origin_utm_northing_m"],
            "origin_semantics": "southwest cell boundary",
            "extent_ha": tactical["extent_ha"],
        },
        "fire": {
            "fuel_grid": tactical["fuel_grid"],
            "water_mask": tactical["water_mask"],
            "burn_mask": tactical["burn_mask"],
            "wind_to_m_s": wind_to,
            "moisture": moisture,
            "horizon_s": horizon_s,
        },
        "aircraft": {
            "model": "CL-415",
            "tank_capacity_l": 6137,
            "initial_water_l": 6137,
            "cruise_speed_m_s": 80.0,
            "drop_speed_m_s": 55.0,
            "initial_position_utm": [round(ac_x, 2), round(ac_y, 2)],
            "water_scooping_utm": refill_utm,
            "refill_service_time_s": 180.0,
            "water_waypoints": waypoints,
        },
        "observation_schedule": obs_schedule,
    }
    scenario["scenario_hash"] = canonical_hash(scenario)
    return scenario


def build_synthetic_cems_fixture(
    activation_id: str = "EMSR578",
    utm_zone: int = 31,
    rows: int = 50,
    cols: int = 50,
) -> dict[str, Any]:
    """Generate a valid in-memory CEMS scenario fixture for offline testing."""
    rng = random.Random(42)
    # Heterogeneous fuels: 101 (GR1), 145 (SH5), 165 (TU5), 186 (TL6), 0 (NB)
    fuel_choices = [101, 145, 165, 186, 0]
    fuel_grid = [[rng.choice(fuel_choices) for _ in range(cols)] for _ in range(rows)]
    water_mask = [[False] * cols for _ in range(rows)]
    # Mark water reservoir at bottom-left corner
    for r in range(5):
        for c in range(5):
            fuel_grid[r][c] = 0
            water_mask[r][c] = True

    burn_mask = [[False] * cols for _ in range(rows)]
    # Initial burn cluster in center
    cr, cc = rows // 2, cols // 2
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            if abs(dr) + abs(dc) <= 3:
                burn_mask[cr + dr][cc + dc] = True

    origin_x, origin_y = 400000.0, 4600000.0
    return {
        "schema_version": "nightjar-cems-scenario-0.1",
        "scenario_id": f"fixture-{activation_id.lower()}",
        "activation_id": activation_id,
        "name": f"{activation_id} Test Fixture",
        "region": "Test Region",
        "default_split": "development",
        "crs": {
            "authority": "EPSG",
            "code": epsg_for_utm_zone(utm_zone),
            "utm_zone": utm_zone,
            "horizontal_datum": "ETRS89",
        },
        "grid": {
            "rows": rows,
            "cols": cols,
            "cell_size_m": 100.0,
            "origin_utm_easting_m": origin_x,
            "origin_utm_northing_m": origin_y,
            "extent_ha": rows * cols,
        },
        "fuel_grid": fuel_grid,
        "water_mask": water_mask,
        "burn_mask": burn_mask,
        "source_kind": "synthetic_fixture",
        "provenance": {"source": "Nightjar generated offline fixture", "source_kind": "synthetic_fixture"},
        "water_scooping_waypoints": [
            {
                "name": "Reservoir Waypoint",
                "obj_type": "Lake",
                "lon_deg": 1.0,
                "lat_deg": 41.5,
                "utm_easting_m": origin_x + 250.0,
                "utm_northing_m": origin_y + 250.0,
                "eligible_for_scooping": True,
            }
        ],
    }


def build_geographic_family(
    cems_scenarios: dict[str, dict[str, Any]] | None = None,
    num_dev: int = 8,
    num_val: int = 8,
    num_res: int = 8,
    *,
    synthetic: bool = False,
    extra_development: Sequence[str] = (),
) -> dict[str, Any]:
    """Build an incident-separated family; fixtures require explicit synthetic=True.

    ``extra_development`` names additional registered development incidents
    whose bases must be supplied; each contributes ``num_dev`` scenarios.
    Validation and reserved incidents are fixed.
    """
    if min(num_dev, num_val, num_res) <= 0:
        raise ValueError("num_dev, num_val, and num_res must all be positive")
    if num_res < 2:
        raise ValueError("num_res must be at least 2 to include EMSR592 and EMSR600")

    duplicates = sorted(activation for activation, count in Counter(extra_development).items() if count > 1)
    if duplicates:
        raise ValueError("Duplicate extra development incidents: " + ", ".join(duplicates))
    if extra_development and num_dev > DEVELOPMENT_SEED_STRIDE:
        raise ValueError(f"Development seed bands allow at most {DEVELOPMENT_SEED_STRIDE} scenarios per incident")
    split_ends = {
        "development": SPLIT_BASE_SEEDS["development"] + len(extra_development) * DEVELOPMENT_SEED_STRIDE + num_dev,
        "validation": SPLIT_BASE_SEEDS["validation"] + num_val,
        "reserved": SPLIT_BASE_SEEDS["reserved"] + num_res,
    }
    next_bases = (SPLIT_BASE_SEEDS["validation"], SPLIT_BASE_SEEDS["reserved"], OTHER_SPLIT_BASE_SEED)
    for (split, end), next_base in zip(split_ends.items(), next_bases):
        if end > next_base:
            raise ValueError(f"{split} scenario count would overlap the next seed band starting at {next_base}")

    allowed_extra = set(incidents_for_split("development")) - {"EMSR578"}
    unknown_extra = set(extra_development) - allowed_extra
    if unknown_extra:
        raise ValueError("Not registered development incidents: " + ", ".join(sorted(unknown_extra)))
    required = ("EMSR578", "EMSR590", "EMSR592", "EMSR600") + tuple(extra_development)
    bases = dict(cems_scenarios or {})
    for key, value in bases.items():
        if not isinstance(value, dict):
            raise ValueError(f"{key}: expected a CEMS scenario object")
        if key not in required:
            raise ValueError(f"Unexpected CEMS scenario base key: {key}")
        if value.get("activation_id") != key:
            raise ValueError(
                f"CEMS scenario base key {key} does not match activation_id "
                f"{value.get('activation_id')!r}"
            )

    if synthetic:
        for key, value in bases.items():
            if value.get("source_kind") != "synthetic_fixture":
                raise ValueError("synthetic=True accepts only explicitly labeled synthetic fixture bases")
            if value.get("provenance", {}).get("source_zip_sha256") is not None:
                raise ValueError(
                    f"Synthetic fixture base {key} must not have source_zip_sha256 provenance"
                )
        for activation_id in required:
            if activation_id not in bases:
                zone = ACTIVATIONS[activation_id]["utm_zone"]
                bases[activation_id] = build_synthetic_cems_fixture(activation_id, utm_zone=zone)
    else:
        missing = [activation_id for activation_id in required if activation_id not in bases]
        if missing:
            raise ValueError("Missing real CEMS scenario bases: " + ", ".join(missing) +
                             ". Provide all four verified products or use synthetic=True explicitly.")

    if not synthetic:
        for key, value in bases.items():
            source_kind = value.get("source_kind")
            if source_kind not in (None, "copernicus_cems"):
                raise ValueError(f"Real CEMS scenario base {key} has conflicting source_kind {source_kind!r}")

    fixture_ids = [key for key, value in bases.items()
                   if value.get("source_kind") == "synthetic_fixture" or str(value.get("scenario_id", "")).startswith("fixture-")]
    if fixture_ids and not synthetic:
        raise ValueError("Synthetic fixture bases require synthetic=True: " + ", ".join(sorted(fixture_ids)))
    if not synthetic:
        for key, value in bases.items():
            provenance = value.get("provenance", {})
            stage = provenance.get("source_stage")
            product = ACTIVATIONS.get(key, {}).get("products", {}).get(stage)
            if (value.get("activation_id") != key or product is None
                    or provenance.get("source_zip_sha256") != product["sha256"]
                    or provenance.get("source_product_code") != product["product_code"]
                    or provenance.get("source_product_filename") != product["vector_filename"]
                    or provenance.get("image_acquired_at_utc") != product["acquired_at_utc"]):
                raise ValueError(f"{key} is missing verified Copernicus source provenance")
    # Preserve the exact base object used by its canonical hash. Source kind is
    # inferred from provenance in generate_geographic_scenario.
    dev_base, val_base = bases["EMSR578"], bases["EMSR590"]
    reserved_bases = [bases["EMSR592"], bases["EMSR600"]]
    dev_scenarios = [generate_geographic_scenario(dev_base, i, "development") for i in range(num_dev)]
    for position, activation_id in enumerate(extra_development, start=1):
        # Distinct seeds per incident so weather/cadence draws differ between maps.
        dev_scenarios.extend(generate_geographic_scenario(bases[activation_id], i, "development",
                                                          seed_offset=DEVELOPMENT_SEED_STRIDE * position) for i in range(num_dev))
    val_scenarios = [generate_geographic_scenario(val_base, i, "validation") for i in range(num_val)]
    res_scenarios = [
        generate_geographic_scenario(reserved_bases[i % 2], i, "reserved") for i in range(num_res)
    ]

    all_scenarios = {
        "development": dev_scenarios,
        "validation": val_scenarios,
        "reserved": res_scenarios,
    }
    ids = Counter(s["scenario_id"] for scenarios in all_scenarios.values() for s in scenarios)
    duplicate_ids = sorted(scenario_id for scenario_id, count in ids.items() if count > 1)
    if duplicate_ids:
        raise ValueError("Duplicate scenario IDs in geographic family: " + ", ".join(duplicate_ids))

    manifest = {
        "schema_version": FAMILY_SCHEMA_VERSION,
        "family_id": "geographic-family-0.1",
        "description": "Multi-incident geographic decision scenarios for wildfire aerial response.",
        "source_kind": "synthetic_fixture" if synthetic else "copernicus_cems",
        "counts": {
            "development": len(dev_scenarios),
            "validation": len(val_scenarios),
            "reserved": len(res_scenarios),
            "total": len(dev_scenarios) + len(val_scenarios) + len(res_scenarios),
        },
        "incidents_by_split": {
            split: sorted({s["activation_id"] for s in scens})
            for split, scens in all_scenarios.items()
        },
        "scenarios": {
            split: [
                {
                    "scenario_id": s["scenario_id"],
                    "activation_id": s["activation_id"],
                    "seed": s["seed"],
                    "source_kind": s["source_kind"],
                    "source_zip_sha256": s["provenance"].get("source_zip_sha256"),
                    "hash": s["scenario_hash"],
                }
                for s in scens
            ]
            for split, scens in all_scenarios.items()
        },
    }

    return {
        "manifest": manifest,
        "scenarios": all_scenarios,
    }


def _default_workers() -> int:
    """One process per 4 GiB of memory, at most 4: a build can take 1.4 GiB. 1 where memory cannot be read."""
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return 1
    return max(1, min(4, os.cpu_count() or 1, memory // (4 * 1024**3)))


def _build_bases(zip_paths: dict[str, Path], raw_dir: Path, workers: int) -> dict[str, dict]:
    """``build_cems_scenario`` of every activation, in ``workers`` processes.

    Results and the first error come in the order of ``zip_paths``, as with one process.
    """
    landcovers = [raw_dir / landcover_filename(activation_id) for activation_id in zip_paths]
    arguments = (list(zip_paths), list(zip_paths.values()), repeat(100.0), repeat("del"), landcovers)
    workers = min(workers, len(zip_paths))
    if workers == 1:
        return dict(zip(zip_paths, map(build_cems_scenario, *arguments)))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        return dict(zip(zip_paths, pool.map(build_cems_scenario, *arguments)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/geographic-family-real-v2"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/cems"))
    parser.add_argument("--synthetic", action="store_true", help="explicitly generate labeled synthetic fixtures")
    parser.add_argument("--num-dev", type=int, default=8)
    parser.add_argument("--num-val", type=int, default=8)
    parser.add_argument("--num-res", type=int, default=8)
    parser.add_argument("--extra-development", nargs="*", default=[],
                        help="Additional registered development incidents (or 'all'); packages must be cached in --raw-dir")
    parser.add_argument("--workers", type=int, default=_default_workers(),
                        help="processes that build the fires, up to 1.4 GiB each (default here: %(default)s)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    extra = [a for a in incidents_for_split("development") if a != "EMSR578"] if args.extra_development == ["all"] else args.extra_development

    try:
        check_new_directory(args.output_dir)
        cems_scenarios = {}
        if not args.synthetic:
            zip_paths = {activation_id: args.raw_dir / raw_package_name(activation_id)
                         for activation_id in ("EMSR578", "EMSR590", "EMSR592", "EMSR600", *extra)}
            missing = [str(path) for path in zip_paths.values() if not path.is_file()]
            if missing:
                raise FileNotFoundError("Missing required local CEMS products: " + ", ".join(missing) +
                                        ". Place all four verified _del.zip files in --raw-dir; no download is attempted.")
            cems_scenarios = _build_bases(zip_paths, args.raw_dir, args.workers)
        result = build_geographic_family(
            cems_scenarios=cems_scenarios,
            num_dev=args.num_dev,
            num_val=args.num_val,
            num_res=args.num_res,
            synthetic=args.synthetic,
            extra_development=extra,
        )
        write_family(args.output_dir, result["manifest"], result["scenarios"], final_newline=False)
    except BrokenProcessPool as exc:
        parser.error(f"{args.raw_dir}: a build process stopped, perhaps for lack of memory; try --workers 1 ({exc})")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(f"{args.raw_dir} / {args.output_dir}: {exc}")

    print(f"Wrote manifest -> {args.output_dir / 'manifest.json'}")
    print(f"Generated {result['manifest']['counts']['total']} geographic scenarios across splits:")
    print(f"  Development: {result['manifest']['counts']['development']} scenarios")
    print(f"  Validation:  {result['manifest']['counts']['validation']} scenarios")
    print(f"  Reserved:    {result['manifest']['counts']['reserved']} scenarios")


if __name__ == "__main__":
    main()
