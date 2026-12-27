"""Derive an initial-attack family: small ignitions inside each CEMS burned area.

The geographic families start every episode from the Copernicus delineation
polygon, which already covers most of the tactical window (EMSR578: 1146 of
1600 cells), so the aircraft can change only a few percent of the outcome and
all variants of one incident share the same map. This module keeps each parent
scenario's fuels, terrain, water, weather forcing and observation schedule and
replaces the initial burn with a small square ignition (5x5 or 7x7 cells,
burnable cells only). Ignition centres are sampled among burnable cells inside
the CEMS mapped burned area, so they lie where fire actually spread; they are
*not* reported ignition origins, and the CEMS polygon is no longer a state.

Each parent yields several ignitions, so one incident provides many distinct
tactical problems. Splits and incidents are inherited unchanged from the parent
family, and reserved scenarios are written but must stay unopened.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any

import numpy as np

from .identity import content_hash, without_generation_times
from .geographic_family import canonical_hash, validate_manifest_counts, write_family
from .policy_artifact import check_new_directory, read_json_object
from .geographic_split import load_geographic_split
from .policies import _is_burnable_fuel

SCHEMA_VERSION = "nightjar-geographic-ignition-family-0.2"
SPLITS = ("development", "validation", "reserved")
IGNITION_RADII_CELLS = (2, 3)
EDGE_MARGIN_CELLS = 8
DEFAULT_IGNITIONS = {"development": 6, "validation": 3, "reserved": 3}
IGNITION_SEED_BAND_SIZE = 50


def ignition_candidates(fire: dict[str, Any], margin: int = EDGE_MARGIN_CELLS) -> list[tuple[int, int]]:
    """Cells inside the CEMS burned area whose 3x3 neighbourhood is burnable, away from window edges."""
    fuel, burned = fire["fuel_grid"], fire["burn_mask"]
    fuel_values, mask = np.asarray(fuel), np.asarray(burned)
    if (fuel_values.ndim != 2 or not fuel_values.size or fuel_values.shape != mask.shape
            or any(a.dtype.kind not in "biuf" or not np.isfinite(a).all() for a in (fuel_values, mask))):
        raise ValueError("fuel_grid and burn_mask must be finite grids of the same nonempty shape")
    if margin < 1:
        raise ValueError("ignition margin must be at least one cell")
    rows, cols = fuel_values.shape
    return [
        (r, c)
        for r in range(margin, rows - margin)
        for c in range(margin, cols - margin)
        if burned[r][c] and all(_is_burnable_fuel(fuel[r + dr][c + dc]) for dr in (-1, 0, 1) for dc in (-1, 0, 1))
    ]


def ignite(parent: dict[str, Any], index: int, centre: tuple[int, int], radius: int) -> dict[str, Any]:
    """Return a child scenario whose initial burn is a square ignition around ``centre``."""
    child = without_generation_times(parent)
    fire = child["fire"]
    fuel = fire["fuel_grid"]
    r0, c0 = centre
    if radius < 0 or r0 < 0 or r0 >= len(fuel) or c0 < 0 or c0 >= len(fuel[r0]) or not _is_burnable_fuel(fuel[r0][c0]):
        raise ValueError(f"{parent['scenario_id']}: ignition must have a nonnegative radius and a burnable centre inside the grid")
    fire["burn_mask"] = [
        [abs(r - r0) <= radius and abs(c - c0) <= radius and _is_burnable_fuel(fuel[r][c]) for c in range(len(fuel[0]))]
        for r in range(len(fuel))
    ]
    child["scenario_id"] = f"{parent['scenario_id']}-ig{index:02d}"
    child["seed"] = int(parent["seed"]) * 100 + index
    child["name"] = f"{parent.get('name', 'Wildfire')} ignition {index:02d}"
    provenance = child["provenance"]
    provenance["ignition_family"] = SCHEMA_VERSION
    provenance["ignition_parent_scenario_hash"] = parent["scenario_hash"]
    provenance["cems_burn_mask_sha256"] = canonical_hash(parent["fire"]["burn_mask"])
    provenance["ignition"] = {
        "centre_row_col": [r0, c0],
        "radius_cells": radius,
        "initial_burned_cells": sum(map(sum, fire["burn_mask"])),
        "sampling": "burnable cell inside the CEMS mapped burned area; not a reported ignition origin",
    }
    provenance.setdefault("assumptions", {})["initial_state"] = "synthetic_ignition_inside_cems_burned_area"
    child.pop("scenario_hash", None)
    child["scenario_hash"] = canonical_hash(child)
    return child


def derive_split(parents: list[dict[str, Any]], ignitions_per_parent: int, *, seed: int = 0) -> list[dict[str, Any]]:
    if ignitions_per_parent <= 0:
        raise ValueError("ignitions per parent must be positive")
    if ignitions_per_parent > IGNITION_SEED_BAND_SIZE:
        raise ValueError(f"At most {IGNITION_SEED_BAND_SIZE} ignitions per parent fit in the ignition seed band")
    children = []
    for parent in parents:
        try:
            candidates = ignition_candidates(parent["fire"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{parent.get('scenario_id', 'scenario')}: {exc}") from exc
        if len(candidates) < ignitions_per_parent:
            raise ValueError(f"{parent['scenario_id']}: only {len(candidates)} ignition candidates")
        rng = random.Random(f"{content_hash(parent)}:ignitions:{seed}")
        for index, centre in enumerate(rng.sample(candidates, ignitions_per_parent)):
            child = ignite(parent, index, centre, rng.choice(IGNITION_RADII_CELLS))
            child["provenance"]["experimental_seed"] = seed
            child["provenance"]["parent_content_sha256"] = content_hash(parent)
            child.pop("scenario_hash")
            child["scenario_hash"] = canonical_hash(child)
            children.append(child)
    return children


def build_ignition_family(
    scenarios_dir: Path | str,
    output_dir: Path | str,
    ignitions: dict[str, int] | None = None,
    *,
    synthetic: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Derive and save the ignition family from a manifest-verified geographic family."""
    scenarios_dir, output_dir = Path(scenarios_dir), Path(output_dir)
    check_new_directory(output_dir)
    counts = {**DEFAULT_IGNITIONS, **(ignitions or {})}
    if any(counts[split] <= 0 for split in SPLITS):
        raise ValueError("ignitions per parent must be positive for every split")
    if any(counts[split] > IGNITION_SEED_BAND_SIZE for split in SPLITS):
        raise ValueError(f"At most {IGNITION_SEED_BAND_SIZE} ignitions per parent fit in the ignition seed band")

    manifest_path = scenarios_dir / "manifest.json"
    parent_manifest = read_json_object(manifest_path)
    validate_manifest_counts(parent_manifest, manifest_path)
    derived = {split: derive_split(load_geographic_split(split, scenarios_dir, synthetic=synthetic), counts[split], seed=seed) for split in SPLITS}

    manifest = deepcopy(parent_manifest)
    manifest.update({
        "schema_version": SCHEMA_VERSION,
        "family_id": "geographic-ignition-family-0.2",
        "description": "Initial-attack scenarios: small ignitions inside CEMS burned areas on the parent family's maps.",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "parent_family": {"scenarios_dir": str(scenarios_dir), "schema_version": parent_manifest.get("schema_version"),
                          "manifest_sha256": canonical_hash(parent_manifest)},
        "ignition": {"experimental_seed": seed, "radii_cells": list(IGNITION_RADII_CELLS), "edge_margin_cells": EDGE_MARGIN_CELLS,
                     "ignitions_per_parent": counts},
        "counts": {**{split: len(items) for split, items in derived.items()},
                   "total": sum(len(items) for items in derived.values())},
        "scenarios": {
            split: [{"scenario_id": s["scenario_id"], "hash": s["scenario_hash"], "source_kind": s["source_kind"],
                     "activation_id": s["activation_id"], "seed": s["seed"],
                     "source_zip_sha256": s["provenance"].get("source_zip_sha256")} for s in items]
            for split, items in derived.items()
        },
    })

    write_family(output_dir, manifest, derived)
    return {"manifest": manifest, "scenarios": derived}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenarios-dir", type=Path, required=True, help="Parent geographic family directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="New or empty output directory")
    for split in SPLITS:
        parser.add_argument(f"--{split}-ignitions", type=int, default=DEFAULT_IGNITIONS[split],
                            help=f"Ignitions per {split} parent scenario")
    parser.add_argument("--seed", type=int, default=0, help="Explicit experimental seed")
    parser.add_argument("--synthetic", action="store_true", help="Parent is an explicitly generated synthetic family")
    args = parser.parse_args()
    try:
        result = build_ignition_family(args.scenarios_dir, args.output_dir,
                                       {split: getattr(args, f"{split}_ignitions") for split in SPLITS}, synthetic=args.synthetic, seed=args.seed)
    except (ValueError, OSError, KeyError, TypeError, RecursionError) as exc:
        parser.error(f"{args.scenarios_dir}: {exc}")
    print(json.dumps(result["manifest"]["counts"]))


if __name__ == "__main__":
    main()
