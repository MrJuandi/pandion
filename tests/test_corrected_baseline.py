"""The check before training, on invented cases."""
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pandion.cems_catalog import ACTIVATIONS, COMPARISON_AREAS
from pandion.geographic_family import canonical_hash
from pandion.imagery_acquire import SCHEMA_VERSION as IMAGERY_SCHEMA
from pandion.multi_ignition_family import SCHEMA_VERSION
from pandion.policy_artifact import file_hash, read_json_object
from test_corrected_family import scenario, write_fixture

preflight = import_module("experiments.corrected-family.preflight")

GRID = {"rows": 30, "cols": 30, "cell_size_m": 100,
        "origin_utm_easting_m": 500000, "origin_utm_northing_m": 4500000}
SERVICE = {"provider": "IGN/CNIG", "dataset": "Elevacion25830_25", "resampling": "WCS service default"}
DSM = {"provider": "Copernicus DEM", "dataset": "GLO-30 Public DSM", "resampling": "nearest-neighbor"}


def case(area, index=0, terrain=SERVICE):
    result = scenario(area, "development", f"{area.lower()}-{index}")
    result.update(grid=dict(GRID), crs={"code": ACTIVATIONS[area]["epsg"]}, seed=index,
                  water_model={"record_held_burning_drops": True},
                  environment={"terrain": {"source": dict(terrain)}})
    result["fire"].update(spread_distance="along_slope", elevation_m=[[7.0] * 30 for _ in range(30)])
    result["scenario_hash"] = canonical_hash(result)
    return result


def family(folder, cases, **metadata):
    manifest = write_fixture(folder, {"development": cases}, schema_version=SCHEMA_VERSION, **metadata)
    for entry, scenario_ in zip(manifest["scenarios"]["development"], cases):
        entry["seed"] = scenario_["seed"]
    (folder / "manifest.json").write_text(json.dumps(manifest))


def imagery(folder, cases):
    folder.mkdir()
    sources = {}
    for scenario_ in cases:
        area = scenario_["activation_id"]
        array = folder / f"{area.lower()}.npy"
        np.save(array, np.zeros((120, 120, 3), dtype=np.uint8))
        sources[area] = {"array": array.name, "array_sha256": file_hash(array), "px_per_cell": 4,
                         "grid": dict(GRID), "crs": scenario_["crs"]["code"]}
    (folder / "sources.json").write_text(json.dumps({"schema_version": IMAGERY_SCHEMA, "activations": sources}))


class Folder(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)


class PreflightTests(Folder):
    def setUp(self):
        super().setUp()
        for name in ("AREAS", "CASES_PER_AREA"):
            patcher = patch.object(preflight, name, 2)
            self.addCleanup(patcher.stop)
            patcher.start()
        self.training = [case(area, index) for area in ("EMSR365", "EMSR375") for index in (0, 1)]
        # Selection and comparison areas stay in the family and are excluded by the command.
        self.apart = [case("EMSR719"), case("EMSR747_AOI01", terrain=DSM)]
        self.number = 0
        self.make()

    def make(self, cases=None, record=True):
        """A family with its images and its maps, all recorded."""
        self.number += 1
        folder = self.root / str(self.number)
        folder.mkdir()
        cases = self.training + self.apart if cases is None else cases
        self.family, self.images, self.maps = (folder / name for name in ("family", "images", "maps"))
        imagery(self.images, cases)
        correction = {"terrain_correction": {"imagery_manifest_sha256": file_hash(self.images / "sources.json")}}
        family(self.family, cases, **(correction if record else {}))
        self.maps.mkdir()
        for name in preflight.MAPS:
            (self.maps / name).write_bytes(name.encode())
        self.info = {
            "sha256": {name: file_hash(self.maps / name) for name in preflight.MAPS},
            "training_fires": ["EMSR365"], "stopping_fires": ["EMSR375"],
            "collected": {"corrected": True, "every": 1,
                          "family_manifest_sha256": file_hash(self.family / "manifest.json"),
                          "cases": [{key: c[key] for key in ("scenario_id", "activation_id")} for c in self.training]},
        }
        self.write_info()

    def write_info(self):
        (self.maps / "maps.json").write_text(json.dumps(self.info))

    def check(self, updates="500"):
        return preflight.check(self.family, self.images, self.maps, updates)

    def assert_refused(self, message, **kwargs):
        with self.assertRaisesRegex(ValueError, message):
            self.check(**kwargs)

    def test_matching_inputs_pass(self):
        self.assertEqual([c["scenario_id"] for c in self.check()], sorted(c["scenario_id"] for c in self.training))

    def test_updates_must_be_given(self):
        for updates in ("", "0", "-5", "many"):
            with self.subTest(updates=updates):
                self.assert_refused("UPDATES", updates=updates)

    def test_every_case_needs_the_corrected_physics(self):
        for field, key, message in [("fire", "spread_distance", "along_slope"),
                                    ("water_model", "record_held_burning_drops", "record_held_burning_drops")]:
            for index in (0, -1):  # a training case and a comparison one
                with self.subTest(key=key, index=index):
                    cases = [json.loads(json.dumps(c)) for c in self.training + self.apart]
                    cases[index][field].pop(key)
                    cases[index]["scenario_hash"] = canonical_hash(
                        {k: v for k, v in cases[index].items() if k != "scenario_hash"})
                    self.make(cases)
                    self.assert_refused(message)

    def test_protected_areas_and_wrong_counts_are_refused(self):
        self.make(self.training + self.apart + [case("EMSR837_AOI06"), case("EMSR837_AOI06", 1)])
        self.assert_refused("protected areas in the training cases: EMSR837_AOI06")
        for cases in (self.training[:-1] + self.apart, self.training[:2] + self.apart,
                      self.training + self.apart + [case("EMSR458"), case("EMSR458", 1)]):
            with self.subTest(cases=len(cases)):
                self.make(cases)
                self.assert_refused("expected 2 training areas of 2 cases")

    def test_images_must_be_the_ones_of_the_family(self):
        self.make(record=False)
        self.assert_refused("does not record its images")
        self.make()
        sources = self.images / "sources.json"
        sources.write_text(sources.read_text() + " ")
        self.assert_refused("not the images of this family")
        self.make()
        np.save(self.images / "emsr365.npy", np.ones((120, 120, 3), dtype=np.uint8))
        self.assert_refused("emsr365")

    def test_maps_must_belong_to_the_family_and_its_training_cases(self):
        (self.maps / "learned_hold.npz").write_bytes(b"another")
        self.assert_refused("a map differs")
        for key, value, message in [("family_manifest_sha256", "another", "another family"),
                                    ("corrected", False, "complete corrected collection"),
                                    ("every", 7, "complete corrected collection"),
                                    ("cases", [{"scenario_id": "x", "activation_id": "EMSR365"}], "other cases")]:
            with self.subTest(key=key):
                self.make()
                self.info["collected"][key] = value
                self.write_info()
                self.assert_refused(message)
        self.make()
        del self.info["collected"]
        self.write_info()
        self.assert_refused("complete corrected collection")

    def test_maps_must_not_have_seen_areas_set_apart_or_protected(self):
        for area in (COMPARISON_AREAS[0], "EMSR719", "EMSR837_AOI06", "EMSR590", "EMSR592"):
            for where in ("cases", "training_fires", "stopping_fires"):
                with self.subTest(area=area, where=where):
                    self.make()
                    if where == "cases":
                        self.info["collected"]["cases"].append({"scenario_id": "extra", "activation_id": area})
                    else:
                        self.info[where].append(area)
                    self.write_info()
                    self.assert_refused(f"data of the maps: {area}")


if __name__ == "__main__":
    unittest.main()
