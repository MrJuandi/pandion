"""Load a geographic scenario family and copy its scenarios for a fleet or water settings.

Kept apart from ``geographic_ppo``, which imports PyTorch: commands that only read scenarios or fly rules start without
it.

The cases that these functions return share their large equal parts. Everything below the top level of a loaded case
refuses writes (``pandion.read_only``): ``deepcopy`` a case before changing it.
"""
from __future__ import annotations

from copy import deepcopy
import json
import marshal
from pathlib import Path
import sys
from typing import Any

from .cems_catalog import ACTIVATIONS, incidents_for_split
from .geographic_family import canonical_hash
from .read_only import read_only

# What the cases of one area usually repeat: (dict that holds it, or None for the scenario itself; key).
_REPEATED = (("fire", "fuel_grid"), ("fire", "water_mask"), ("fire", "elevation_m"),
             ("aircraft", "water_waypoints"), (None, "observation_schedule"))


def _interned_keys(found: dict) -> dict:
    """One string object per key name in every case, so that a part taken from another case pickles no larger."""
    return dict(zip(map(sys.intern, found), found.values()))


def _share_repeated(scenario: dict, pool: dict) -> None:
    """Make the parts of ``scenario`` read only and keep one object for every value of ``_REPEATED`` that an earlier case
    of ``pool`` already holds.

    Equal means equal ``marshal`` bytes, which tell 1 from 1.0 and from true. A value is only shared with the same key,
    so no two parts of one case become one object, which ``deepcopy`` would keep.
    """
    for holder, key in _REPEATED:
        part = scenario if holder is None else scenario.get(holder)
        if isinstance(part, dict) and key in part:
            found = (key, marshal.dumps(part[key], 2))
            if found not in pool:
                pool[found] = read_only(part[key])
            part[key] = pool[found]
    for key, value in scenario.items():  # the rest is shared by the copies that with_fleet and with_water_model make
        scenario[key] = read_only(value)


def load_geographic_split(
    split: str, scenarios_dir: Path | str = "runs/geographic-family-real-v2", *, synthetic: bool = False
) -> list[dict]:
    """Load a manifest-verified split; synthetic fixtures must already exist and be explicitly selected.

    Cases with equal grids, water points or observation schedule hold the same objects."""
    if split not in ("development", "validation", "reserved"):
        raise ValueError(f"Unknown geographic split: {split}")
    scenarios_dir = Path(scenarios_dir)
    split_dir = scenarios_dir / split
    manifest_path = scenarios_dir / "manifest.json"
    if not split_dir.is_dir():
        if synthetic:
            raise FileNotFoundError(f"Synthetic mode requires an existing explicitly generated split directory: {split_dir}")
        raise FileNotFoundError(f"Geographic split directory not found: {split_dir}")
    paths = sorted(split_dir.glob("*.json"))
    if not paths:
        raise ValueError(f"Geographic split contains no scenario JSON files: {split_dir}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Geographic family manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid geographic family manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid geographic family manifest object: {manifest_path}")
    manifest_scenarios = manifest.get("scenarios")
    if not isinstance(manifest_scenarios, dict):
        raise ValueError(f"Manifest has no valid scenario split mapping: {manifest_path}")
    split_entries = manifest_scenarios.get(split)
    if not isinstance(split_entries, list) or any(not isinstance(entry, dict) or "scenario_id" not in entry for entry in split_entries):
        raise ValueError(f"Invalid or missing manifest entries for split '{split}' in {manifest_path}")
    expected = {entry["scenario_id"]: entry for entry in split_entries}
    if len(expected) != len(split_entries):
        raise ValueError(f"Duplicate scenario IDs in manifest split '{split}': {manifest_path}")
    designated = set(incidents_for_split(split))
    scenarios = []
    seen_ids = set()
    pool: dict = {}
    for path in paths:
        try:
            scenario = json.loads(path.read_text(), object_hook=_interned_keys)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid scenario JSON {path}: {exc}") from exc
        if not isinstance(scenario, dict):
            raise ValueError(f"Scenario JSON must contain an object: {path}")
        sid = scenario.get("scenario_id")
        entry = expected.get(sid)
        if entry is None:
            raise ValueError(f"Scenario is absent from manifest: {path}")
        if sid in seen_ids:
            raise ValueError(f"Duplicate scenario ID in split directory: {sid!r} ({path})")
        seen_ids.add(sid)
        activation_id = scenario.get("activation_id")
        if (not isinstance(activation_id, str) or scenario.get("split") != split
                or activation_id != entry.get("activation_id")
                or activation_id not in designated or entry.get("activation_id") not in designated):
            raise ValueError(f"Scenario split/activation does not match requested '{split}' partition: {path}")
        actual_hash = canonical_hash({k: v for k, v in scenario.items() if k != "scenario_hash"})
        if scenario.get("scenario_hash") != actual_hash or entry.get("hash") != actual_hash:
            raise ValueError(f"Scenario embedded or manifest hash mismatch: {path}")
        kind = scenario.get("source_kind")
        provenance = scenario.get("provenance")
        if not isinstance(provenance, dict):
            raise ValueError(f"Scenario has invalid provenance object: {path}")
        source_hash = provenance.get("source_zip_sha256")
        stage = provenance.get("source_stage")
        product = ACTIVATIONS[activation_id]["products"].get(stage) if isinstance(stage, str) else None
        valid_source = (kind == "synthetic_fixture" and source_hash is None) or (
            kind == "copernicus_cems" and product is not None
            and source_hash == product["sha256"]
            and provenance.get("source_product_code") == product["product_code"]
            and provenance.get("source_product_filename") == product["vector_filename"]
            and provenance.get("image_acquired_at_utc") == product["acquired_at_utc"]
        )
        if (kind != manifest.get("source_kind") or kind != entry.get("source_kind")
                or source_hash != entry.get("source_zip_sha256") or not valid_source
                or kind not in (("synthetic_fixture",) if synthetic else ("copernicus_cems",))):
            raise ValueError(f"Unexpected or unregistered source provenance in {path}: {kind!r}")
        _share_repeated(scenario, pool)
        scenarios.append(scenario)
    if set(expected) != {scenario["scenario_id"] for scenario in scenarios}:
        raise ValueError(f"Scenario membership does not match manifest for {split_dir}")
    return scenarios


def with_fleet(scenarios: list[dict[str, Any]], fleet_size: int) -> list[dict[str, Any]]:
    """Copies of ``scenarios`` flown by ``fleet_size`` identical aircraft (rehashed).

    A copy has its own ``aircraft`` and ``provenance`` entries; everything inside them and the rest of the case is the
    input's (read only).

    Additional aircraft start at the water source unless the scenario lists
    ``aircraft.fleet_initial_positions_utm``. Size 1 returns the scenarios unchanged.
    """
    if fleet_size == 1:
        return scenarios
    if fleet_size < 1:
        raise ValueError("fleet_size must be at least 1")
    out = []
    for scenario in scenarios:
        copy = {**scenario, "aircraft": {**scenario["aircraft"], "fleet_size": fleet_size},
                "provenance": {**scenario.get("provenance", {}), "fleet_override": {
                    "fleet_size": fleet_size, "original_scenario_hash": scenario.get("scenario_hash")}}}
        copy.pop("scenario_hash", None)
        copy["scenario_hash"] = canonical_hash(copy)
        out.append(copy)
    return out


def with_water_model(scenarios: list[dict[str, Any]], overrides: dict) -> list[dict[str, Any]]:
    """Apply explicit water settings, preserving other settings and the input scenarios.

    A copy has its own ``water_model`` and ``provenance`` entries; the rest of the case is the input's (read only)."""
    if not overrides:
        return scenarios
    out = []
    for scenario in scenarios:
        copy = {**scenario, "water_model": {**scenario.get("water_model", {}), **deepcopy(overrides)},
                "provenance": {**scenario.get("provenance", {}), "water_model_override": {
                    "water_model": deepcopy(overrides), "original_scenario_hash": scenario.get("scenario_hash")}}}
        copy.pop("scenario_hash", None)
        copy["scenario_hash"] = canonical_hash(copy)
        out.append(copy)
    return out
