"""Paired October cases and the training-only flight boundary."""
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pandion.cems_catalog import ACTIVATIONS, incidents_for_split
from pandion.geographic_family import canonical_hash, write_family

builder = import_module("experiments.corrected-family.build")
flights = import_module("experiments.corrected-family.fly")
new_fires = import_module("experiments.new-fires.corrected")


def scenario(area, split, sid):
    product = ACTIVATIONS[area]["products"]["del"]
    return {
        "scenario_id": sid, "activation_id": area, "split": split, "seed": 1, "source_kind": "copernicus_cems",
        "fire": {"fuel_grid": [[102] * 30 for _ in range(30)], "burn_mask": [[True] * 30 for _ in range(30)]},
        "provenance": {"source_stage": "del", "source_zip_sha256": product["sha256"],
                       "source_product_code": product["product_code"], "source_product_filename": product["vector_filename"],
                       "image_acquired_at_utc": product["acquired_at_utc"]},
    }


def write_fixture(path, splits, **metadata):
    counts = {split: len(cases) for split, cases in splits.items()}
    manifest = {
        "source_kind": "copernicus_cems", "counts": {**counts, "total": sum(counts.values())},
        "incidents_by_split": {split: [s["activation_id"] for s in cases] for split, cases in splits.items()},
        "scenarios": {split: [
            {"scenario_id": s["scenario_id"], "hash": s["scenario_hash"], "source_kind": s["source_kind"],
             "activation_id": s["activation_id"], "source_zip_sha256": s["provenance"]["source_zip_sha256"]}
            for s in cases] for split, cases in splits.items()}, **metadata,
    }
    write_family(path, manifest, splits)
    return manifest


class CorrectedFamilyTests(unittest.TestCase):
    def test_explicit_training_areas_refuse_final_test_and_duplicates(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "chosen.json"
            for areas in (["EMSR673_AOI01"], ["EMSR678_AOI01", "EMSR678_AOI01"]):
                with self.subTest(areas=areas):
                    path.write_text(json.dumps(areas))
                    with self.assertRaisesRegex(ValueError, "distinct development areas"):
                        new_fires.training_families(path)
            path.write_text(json.dumps(["EMSR678_AOI01"]))
            self.assertEqual(new_fires.training_families(path), {"training": ("development", ("EMSR678_AOI01",))})

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.source, self.parents, self.out = (root / name for name in ("source", "parents", "out"))
        parent_cases, old_cases = {}, {}
        for split, areas in (
            ("development", ("EMSR365", "EMSR837_AOI17", "EMSR881")),
            ("validation", ("EMSR590",)), ("reserved", ("EMSR592",)),
        ):
            parent_cases[split], old_cases[split] = [], []
            for area in areas:
                parent = scenario(area, split, area.lower())
                if area in builder.EXCLUSIONS:
                    parent["fire"]["burn_mask"] = [[False] * 30 for _ in range(30)]
                parent["scenario_hash"] = canonical_hash(parent)
                old = {**parent, "scenario_id": f"{parent['scenario_id']}-mf00", "provenance": {
                    **parent["provenance"], "multi_ignition_parent_scenario_hash": parent["scenario_hash"],
                    "foci": [{"centre_row_col": [0, 0], "radius_cells": 0}],
                }}
                old.pop("scenario_hash")
                old["scenario_hash"] = canonical_hash(old)
                parent_cases[split].append(parent)
                old_cases[split].append(old)
        parent_manifest = write_fixture(self.parents, parent_cases)
        write_fixture(self.source, old_cases, parent_family={"manifest_sha256": canonical_hash(parent_manifest)})
        self.old = old_cases["development"][0]

    def test_build_only_changes_correction_fields_and_records_exclusions(self):
        manifest = builder.build(self.source, self.parents, self.out, tuple(builder.EXCLUSIONS))
        self.assertEqual(set(manifest["correction"]["excluded_areas"]), set(builder.EXCLUSIONS))
        self.assertIn("0 ignition candidate cells", manifest["correction"]["excluded_areas"]["EMSR881"])
        self.assertEqual(manifest["counts"], {"development": 1, "validation": 1, "reserved": 1, "total": 3})
        self.assertEqual(manifest["incidents_by_split"]["development"], ["EMSR365"])
        self.assertEqual(manifest["correction"]["ineligible_october_foci"]["EMSR881"], {"emsr881-mf00": [[0, 0]]})
        self.assertEqual(manifest["correction"]["ineligible_october_foci"]["EMSR365"], {"emsr365-mf00": [[0, 0]]})
        corrected = builder.read_json_object(self.out / "development" / "emsr365-mf00.json")
        self.assertEqual(corrected["fire"]["spread_distance"], "along_slope")
        self.assertIs(corrected["water_model"]["record_held_burning_drops"], True)
        self.assertEqual(corrected["provenance"]["original_scenario_hash"], self.old["scenario_hash"])
        self.assertEqual(flights.old_physics(corrected), self.old)
        self.assertNotEqual(corrected["scenario_hash"], self.old["scenario_hash"])

    def test_changed_case_or_parent_hash_is_refused(self):
        for folder, sid in ((self.source, "emsr365-mf00"), (self.parents, "emsr365")):
            with self.subTest(folder=folder.name):
                path = folder / "development" / (sid + ".json")
                original = path.read_text()
                path.write_text(original.replace('"seed": 1', '"seed": 2'))
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    builder.build(self.source, self.parents, self.out, tuple(builder.EXCLUSIONS))
                self.assertFalse(self.out.exists())
                path.write_text(original)

    def test_unknown_exclusion_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Unknown exclusion"):
            builder.build(self.source, self.parents, self.out, ("UNKNOWN",))
        self.assertFalse(self.out.exists())

    def test_unexcluded_area_with_too_few_candidates_is_refused(self):
        with self.assertRaisesRegex(ValueError, "EMSR881: 0 ignition candidate cells"):
            builder.build(self.source, self.parents, self.out, ("EMSR837_AOI17",))
        self.assertFalse(self.out.exists())

    def test_nontraining_fires_are_refused_at_the_flight_boundary(self):
        forbidden = ("EMSR837", "EMSR837_AOI03", "EMSR837_AOI17", "EMSR590", "EMSR592", "EMSR600",
                     "EMSR719", "EMSR632", "EMSR892", "EMSR457", "EMSR881", "UNKNOWN",
                     *incidents_for_split("final_test"))
        with patch.object(flights, "run_geographic_integrated") as simulator:
            for area in forbidden:
                with self.subTest(area=area), self.assertRaisesRegex(ValueError, "Refusing non-training fire"):
                    flights.fly_one({"split": "development", "activation_id": area}, "no_intervention")
            for split in ("validation", "reserved", "final_test"):
                with self.subTest(split=split), self.assertRaisesRegex(ValueError, "Refusing non-training fire"):
                    flights.fly_one({"split": split, "activation_id": "EMSR365"}, "no_intervention")
            simulator.assert_not_called()


if __name__ == "__main__":
    unittest.main()
