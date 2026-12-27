"""Join corrected scenario families and their 4 px/cell imagery for training."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from shutil import copyfile

from pandion.cems_catalog import incidents_for_split
from pandion.geographic_family import validate_manifest_counts, write_family
from pandion.geographic_split import load_geographic_split
from pandion.identity import incident_group
from pandion.ignition_family import SPLITS
from pandion.imagery_acquire import SCHEMA_VERSION as IMAGERY_SCHEMA, read_imagery_manifest, validate_activation_images
from pandion.multi_ignition_family import SCHEMA_VERSION
from pandion.policy_artifact import file_hash, read_json_object, staged_directory


def assemble(inputs: list[tuple[Path, Path]], family: Path, images: Path) -> dict:
    family_path, images_path = family.resolve(), images.resolve()
    for path in (family, images):
        if path.exists() or path.is_symlink():
            raise ValueError(f"{path}: output must be a new directory")
    if family_path == images_path or family_path in images_path.parents or images_path in family_path.parents:
        raise ValueError("the family and imagery outputs must be separate directories")

    final_fires = {incident_group(area) for area in incidents_for_split("final_test")}
    cases, entries, incidents = {}, {}, {}
    ids, seeds, areas_seen, arrays = set(), set(), set(), set()
    assets, lineage = {}, []
    for folder, imagery in inputs:
        manifest_path = folder / "manifest.json"
        manifest = read_json_object(manifest_path)
        split_entries = manifest["scenarios"]
        declared_areas = manifest["incidents_by_split"]
        if (set(split_entries) - set(SPLITS) or set(declared_areas) != set(split_entries)
                or any((folder / name).exists() or (folder / name).is_symlink() for name in ("final_test", "final-test"))
                or any(incident_group(area) in final_fires for areas in declared_areas.values() for area in areas)
                or any(incident_group(entry["activation_id"]) in final_fires
                       for rows in split_entries.values() for entry in rows)):
            raise ValueError(f"{folder}: unsupported split or final_test area")
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"{folder}: expected a multi-ignition family")
        if any((folder / split).exists() and split not in split_entries for split in SPLITS):
            raise ValueError(f"{folder}: split folder is absent from the manifest")
        validate_manifest_counts(manifest, manifest_path)
        sources = read_imagery_manifest(imagery)["activations"]
        lineage.append({"family_id": manifest["family_id"], "family_manifest_sha256": file_hash(manifest_path),
                        "imagery_manifest_sha256": file_hash(imagery / "sources.json")})

        for split in SPLITS:
            if split not in split_entries:
                continue
            loaded = load_geographic_split(split, folder)
            area_set = {case["activation_id"] for case in loaded}
            if set(declared_areas[split]) != area_set:
                raise ValueError(f"{folder}/{split}: area metadata disagrees with cases")
            for area in declared_areas[split]:
                if area in areas_seen:
                    raise ValueError(f"{area}: duplicate area across families or splits")
                areas_seen.add(area)
                source = sources.get(area)
                if source is None or source["px_per_cell"] != 4 or source["array"] in arrays:
                    raise ValueError(f"{area}: missing, duplicate or non-px4 imagery")
                assets[area] = (imagery / source["array"], source)
                arrays.add(source["array"])
            by_id = {entry["scenario_id"]: entry for entry in split_entries[split]}
            for case in loaded:
                sid, seed = case["scenario_id"], case["seed"]
                if sid in ids or type(seed) is not int or seed in seeds:
                    raise ValueError(f"{sid}: duplicate scenario ID or invalid or duplicate seed")
                if by_id[sid].get("seed", seed) != seed:
                    raise ValueError(f"{sid}: seed disagrees with manifest")
                if (case["fire"].get("spread_distance") != "along_slope"
                        or case.get("water_model", {}).get("record_held_burning_drops") is not True
                        or case["provenance"].get("ignition_candidate_count", 0) < 100):
                    raise ValueError(f"{sid}: scenario lacks the corrected physics or minimum starting cells")
                ids.add(sid)
                seeds.add(seed)
            validate_activation_images(imagery, sources, loaded)
            cases.setdefault(split, []).extend(loaded)
            entries.setdefault(split, []).extend(by_id[case["scenario_id"]] for case in loaded)
            incidents.setdefault(split, []).extend(declared_areas[split])

    if not cases.get("development"):
        raise ValueError("no development cases")
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest = {
        "schema_version": SCHEMA_VERSION, "family_id": family.name, "source_kind": "copernicus_cems",
        "created_at_utc": created, "assembled_from": lineage,
        "counts": {**{split: len(rows) for split, rows in cases.items()}, "total": len(ids)},
        "incidents_by_split": incidents, "scenarios": entries,
    }
    source_manifest = {
        "schema_version": IMAGERY_SCHEMA, "seed": None, "created_at_utc": created,
        "units": {"coordinates": "m", "pixel_size": "m", "time": "UTC"},
        "activations": {area: source for area, (_, source) in assets.items()},
    }
    with staged_directory(images) as stage:
        for path, source in assets.values():
            copyfile(path, stage / source["array"])
            if file_hash(stage / source["array"]) != source["array_sha256"]:
                raise ValueError(f"{path}: copied imagery hash mismatch")
        (stage / "sources.json").write_text(json.dumps(source_manifest, indent=2, ensure_ascii=False) + "\n")
        write_family(family, manifest, cases)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--extra", nargs=2, action="append", default=[], type=Path, metavar=("FAMILY", "IMAGES"))
    parser.add_argument("--out-family", required=True, type=Path)
    parser.add_argument("--out-images", required=True, type=Path)
    args = parser.parse_args()
    try:
        manifest = assemble([(args.family, args.images), *args.extra], args.out_family, args.out_images)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(manifest["counts"]))


if __name__ == "__main__":
    main()
