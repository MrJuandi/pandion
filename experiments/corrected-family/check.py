"""Check the new family against the original parents, cases and images."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from pandion.geographic_family import canonical_hash
from pandion.geographic_split import load_geographic_split
from pandion.ignition_family import SPLITS, ignition_candidates
from pandion.imagery_acquire import load_activation_image
from pandion.multi_ignition_family import SCHEMA_VERSION
from pandion.policy_artifact import atomic_write, read_json_object

from build import CORRECTION_FIELDS, EXCLUSIONS, FAMILY_ID, OLD_FAMILY, read_manifest
from fly import NEW_AREAS, NEW_FAMILY, TRAINING_AREAS, old_physics


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def indexed(folder: Path, manifest: dict, split: str) -> dict:
    entries = manifest["scenarios"][split]
    result = {e["scenario_id"]: e for e in entries}
    require(len(entries) == len(result) and set(result) == {p.stem for p in (folder / split).glob("*.json")},
            f"{folder.name}/{split}: duplicate or mismatched membership")
    return result


def checked_case(folder: Path, split: str, entry: dict) -> dict:
    path = folder / split / f"{entry['scenario_id']}.json"
    case = read_json_object(path)
    require(all(case[key] == entry[key] for key in ("scenario_id", "activation_id", "source_kind"))
            and ("seed" not in entry or case["seed"] == entry["seed"])
            and case["provenance"].get("source_zip_sha256") == entry.get("source_zip_sha256")
            and case["split"] == split, f"{path}: metadata mismatch")
    digest = canonical_hash({k: v for k, v in case.items() if k != "scenario_hash"})
    require(digest == case["scenario_hash"] == entry["hash"], f"{path}: hash mismatch")
    return case


def check(runs: Path, family: Path, images: Path, new_images: Path) -> dict:
    old_folder = runs / OLD_FAMILY
    old, corrected = read_manifest(old_folder), read_manifest(family)
    parent_folder = runs / Path(old["parent_family"]["scenarios_dir"]).name
    parents = read_manifest(parent_folder)
    parent_hash = canonical_hash(parents)
    require(parent_hash == old["parent_family"]["manifest_sha256"] == corrected["parent_family"]["manifest_sha256"],
            "Parent manifest hash differs")
    config = corrected["correction"]
    require(set(config["excluded_areas"]) == set(EXCLUSIONS) and all(config["excluded_areas"].values())
            and config["spread_distance"] == "along_slope" and config["record_held_burning_drops"] is True
            and config["min_candidates"] == 100 and config["reference_manifest_sha256"] == canonical_hash(old)
            and corrected["multi_ignition"] == old["multi_ignition"],
            "Corrected build settings differ")
    counts, candidates = {}, defaultdict(set)
    affected = {}
    october_focus_counts = Counter()
    verified_images = set()
    scenario_schemas = set()
    retained_ids, retained_seeds = set(), set()
    for split in SPLITS:
        old_entries = indexed(old_folder, old, split)
        corrected_entries = indexed(family, corrected, split)
        parent_entries = indexed(parent_folder, parents, split)
        require(set(corrected_entries) == {sid for sid, e in old_entries.items()
                                          if e["activation_id"] not in EXCLUSIONS}, f"{split}: changed membership")
        counts[split] = Counter(e["activation_id"] for e in corrected_entries.values())
        require(set(counts[split]) == set(corrected["incidents_by_split"][split]), f"{split}: area metadata mismatch")
        parent_counts = {}
        for sid, entry in parent_entries.items():
            parent = checked_case(parent_folder, split, entry)
            area = parent["activation_id"]
            eligible = set(ignition_candidates(parent["fire"]))
            count = len(eligible)
            candidates[area].add(count)
            if area not in EXCLUSIONS and count < 100:
                raise ValueError(f"{area}: {count} ignition candidates")
            parent_counts[sid] = (eligible, parent["scenario_hash"])
        for sid, old_entry in old_entries.items():
            original = checked_case(old_folder, split, old_entry)
            eligible, parent_digest = parent_counts[sid.rsplit("-mf", 1)[0]]
            original_foci = original["provenance"]["foci"]
            require(original["provenance"]["multi_ignition_parent_scenario_hash"] == parent_digest,
                    f"{sid}: original parent provenance mismatch")
            october_focus_counts[original["activation_id"]] += len(original_foci)
            rejected = [f["centre_row_col"] for f in original_foci if tuple(f["centre_row_col"]) not in eligible]
            if rejected:
                affected.setdefault(original["activation_id"], {})[sid] = rejected
            if sid not in corrected_entries:
                continue
            entry = corrected_entries[sid]
            case = checked_case(family, split, entry)
            provenance = case["provenance"]
            require(provenance["ignition_candidate_count"] == len(eligible)
                    and provenance["corrected_family"] == FAMILY_ID
                    and provenance["original_scenario_hash"] == original["scenario_hash"]
                    and provenance["multi_ignition_parent_scenario_hash"] == parent_digest,
                    f"{sid}: parent provenance mismatch")
            require(old_physics(case)["scenario_hash"] == original["scenario_hash"], f"{sid}: unexpected field changes")
            require(entry["hash"] != old_entries[sid]["hash"], f"{sid}: hash did not change")
            scenario_schemas.add(case["schema_version"])
            retained_ids.add(sid)
            retained_seeds.add(case["seed"])
            grid_key = (case["activation_id"], canonical_hash([case["grid"], case["crs"]]))
            if grid_key not in verified_images:
                load_activation_image(images, case)
                verified_images.add(grid_key)
    require(affected == config["ineligible_october_foci"], "Ineligible October foci differ from manifest")
    fresh_folder = runs / NEW_FAMILY
    fresh_manifest = read_manifest(fresh_folder)
    fresh = load_geographic_split("development", fresh_folder)
    require(old["schema_version"] == corrected["schema_version"] == fresh_manifest["schema_version"] == SCHEMA_VERSION
            and {s["schema_version"] for s in fresh} == scenario_schemas
            and new_area_counts(fresh) == dict.fromkeys(NEW_AREAS, 32)
            and retained_ids.isdisjoint(s["scenario_id"] for s in fresh)
            and retained_seeds.isdisjoint(s["seed"] for s in fresh), "The two families cannot share a development split")
    for case in fresh:
        old_physics(case)  # Verify the corrections, with no simulation.
        candidates[case["activation_id"]].add(case["provenance"]["ignition_candidate_count"])
        load_activation_image(new_images, case)
    return {
        "counts_by_split_and_area": counts, "new_training_counts": new_area_counts(fresh),
        "flight_cases_by_area": {**{k: n for k, n in counts["development"].items() if k in TRAINING_AREAS},
                                 **new_area_counts(fresh)},
        "ignition_candidates_by_area": {area: sorted(values) for area, values in sorted(candidates.items())},
        "changed_fields": CORRECTION_FIELDS, "parent_manifest_sha256": parent_hash, "old_manifest_sha256": canonical_hash(old),
        "corrected_manifest_sha256": canonical_hash(corrected), "new_training_manifest_sha256": canonical_hash(fresh_manifest),
        "ineligible_october_foci": affected, "october_focus_counts_by_area": october_focus_counts,
        "legacy_image_grids_verified": len(verified_images),
        "family_schema": SCHEMA_VERSION, "scenario_schemas": sorted(scenario_schemas),
    }


def new_area_counts(cases: list[dict]) -> Counter:
    return Counter(s["activation_id"] for s in cases)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "family", "images", "new-images", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.runs, args.family, args.images, args.new_images)
    atomic_write(args.out, json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"Checked {sum(sum(split.values()) for split in result['counts_by_split_and_area'].values())} corrected cases, "
          f"and {sum(result['new_training_counts'].values())} new cases")


if __name__ == "__main__":
    main()
