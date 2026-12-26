"""Offline tests for the classification and the draw of the new fires."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

FOLDER = Path(__file__).resolve().parents[1] / "experiments" / "new-fires"


def load_scenarios():
    with patch.object(sys, "path", [str(FOLDER), *sys.path]):
        spec = spec_from_file_location("new_fires_scenarios", FOLDER / "scenarios.py")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def area(name, over, growth=10.01):
    return {"id": name, "fire": name.split("_")[0], "flights": [{"growth_ha": growth if i < over else 10.0} for i in range(16)]}


class DrawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenarios = load_scenarios()

    def test_an_area_is_difficult_with_half_of_its_cases_over_ten_hectares(self):
        result = self.scenarios.draw([area("A_1", 8), area("B_1", 7), area("C_1", 16)])
        self.assertEqual(sorted(result["test"]), ["A_1", "C_1"])
        self.assertEqual((result["training"], result["not_difficult"]), ([], ["B_1"]))

    def test_whole_fires_go_to_the_test_until_it_has_ten_areas(self):
        areas = [area(f"F{i:02d}_{k}", 16) for i in range(9) for k in (1, 2)]
        result = self.scenarios.draw(areas)
        self.assertEqual(len(result["test"]), 10)
        self.assertEqual(len(result["training"]), 8)
        self.assertFalse({a[:3] for a in result["test"]} & {a[:3] for a in result["training"]})
        self.assertEqual(self.scenarios.draw(areas[::-1])["test"][0][:3], result["test"][0][:3])  # the order of the file does not matter


class PackageTests(unittest.TestCase):
    def test_an_older_activation_is_built_from_its_two_layer_copy(self):
        scenarios = load_scenarios()
        square = {"type": "Polygon", "coordinates": [[[2.0, 41.0], [2.1, 41.0], [2.1, 41.1], [2.0, 41.1], [2.0, 41.0]]]}
        layer = json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": square}]})
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            (raw / "A_AOI01.zip").write_bytes(b"the download, shapefiles only")
            (raw / "A_AOI01_clc2018.geojson").write_bytes(b"cover")
            with ZipFile(raw / "A_AOI01_layers.zip", "w") as small:
                for name in ("areaOfInterestA.json", "observedEventA.json"):
                    small.writestr(name, layer)
            row = {"id": "A_AOI01", "fire": "A", "place": "P", "countries": ["Spain"], "source_url": "https://example.org/a.zip",
                   "water": {"name": "Lake"}, "package_sha256": sha256(b"the download, shapefiles only").hexdigest(),
                   "landcover_sha256": sha256(b"cover").hexdigest()}
            with patch.dict(scenarios.catalog.ACTIVATIONS), patch.dict(scenarios.environment.CRS_BY_ACTIVATION):
                scenarios.register(row, raw)
                entry = scenarios.catalog.ACTIVATIONS["A_AOI01"]
                self.assertEqual(entry["products"]["del"]["sha256"], sha256((raw / "A_AOI01_layers.zip").read_bytes()).hexdigest())
                with self.assertRaisesRegex(ValueError, "not the file of the inventory"):
                    scenarios.register({**row, "package_sha256": "0" * 64}, raw)
            self.assertEqual(scenarios.package("B_AOI01", raw), raw / "B_AOI01.zip")


class FinalTestTests(unittest.TestCase):
    def test_no_loader_accepts_the_final_test(self):
        from pandion.geographic_ppo import load_geographic_split
        with self.assertRaisesRegex(ValueError, "Unknown geographic split: final_test"):
            load_geographic_split("final_test", FOLDER)

    def test_its_seeds_are_not_those_that_chose_the_areas(self):
        from pandion.geographic_family import build_synthetic_cems_fixture, generate_geographic_scenario
        base = build_synthetic_cems_fixture()
        seeds = {split: generate_geographic_scenario(base, 0, split, window_rows=40, window_cols=40)["seed"]
                 for split in ("new", "final_test", "development")}
        self.assertEqual(seeds, {"new": 400000, "final_test": 500000, "development": 100000})


class TileTests(unittest.TestCase):
    def test_a_window_between_two_tiles_asks_for_both(self):
        from pandion.geodesy import wgs84_to_utm
        from pandion.terrain_acquire import dsm_tiles

        def names(lon, lat):
            x, y = wgs84_to_utm(lon, lat, zone=35)
            return dsm_tiles((40, 40, 100.0, x - 2000, y - 2000, "EPSG:25835"))
        self.assertEqual(names(24.5, 38.5), ["Copernicus_DSM_COG_10_N38_00_E024_00_DEM"])
        self.assertEqual(len(names(24.5, 38.001)), 2)
        self.assertEqual(len(names(24.999, 38.001)), 4)


if __name__ == "__main__":
    unittest.main()
