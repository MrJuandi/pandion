"""Offline tests for the classification and the draw of the new fires."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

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
