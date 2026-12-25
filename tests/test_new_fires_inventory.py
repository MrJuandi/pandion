"""Offline tests for the new-fire inventory."""
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO, StringIO
from http.client import IncompleteRead
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from zipfile import ZipFile


def load_inventory():
    path = Path(__file__).resolve().parents[1] / "experiments" / "new-fires" / "inventory.py"
    spec = spec_from_file_location("new_fires_inventory", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.inventory = load_inventory()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.act = {"code": "EMSR999", "category": "Wildfire", "centroid": "POINT (15.5 45.5)",
                    "countries": ["Croatia"], "eventTime": "2026-01-01T00:00:00Z"}
        self.area = {"code": "EMSR999", "aoi": "AOI01", "place": "Fixture", "product": {"type": "DEL", "downloadPath": "fixture"}}
        (self.raw / "EMSR999_AOI01.zip").write_bytes(b"fixture")
        self.first = {"initial_perimeter": {"burned_cells_count": 400, "rasterized_area_ha": 400}}
        self.window = {"rows": 40, "cols": 40, "origin_utm_easting_m": 500000, "origin_utm_northing_m": 5000000,
                       "burn_mask": [[True] * 40 for _ in range(40)]}

    def test_leaves_no_stand_in_of_the_trainer(self):
        code = ("import sys, types; sys.modules['pyretechnics'] = None; from runpy import run_path; "
                f"run_path({str(Path(self.inventory.__file__))!r}); "
                "sys.exit(isinstance(sys.modules.get('pandion.geographic_ppo'), types.SimpleNamespace))")
        self.assertEqual(subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1]).returncode, 0)

    def run_inventory(self, *activations):
        (self.raw / "activations.json").write_text(json.dumps({"results": activations}))
        with patch("sys.argv", ["inventory.py", "--out", str(self.root)]), redirect_stdout(StringIO()):
            self.inventory.main()

    def build_patches(self, distance):
        from contextlib import ExitStack

        inv = self.inventory
        stack = ExitStack()
        stack.enter_context(patch.object(inv, "bounds_of", return_value=(15, 45, 16, 46)))
        stack.enter_context(patch.object(inv.catalog, "build_cems_scenario", return_value=self.first))
        stack.enter_context(patch.object(inv, "slice_tactical_aoi", return_value=self.window))
        stack.enter_context(patch.object(inv, "distance_km", return_value=distance))
        return stack

    def test_aoi_zip_rejects_nonfinite_coordinates(self):
        archive = self.raw / "EMSR999_AOI01.zip"
        for number in ("2", "NaN"):
            with ZipFile(archive, "w") as package:
                package.writestr("observedEventA.json", '{"features": []}')
                layer = '{"features":[{"geometry":{"coordinates":[[%s, 41], [3, 42]]}}]}' % number
                package.writestr("areaOfInterestA.json", layer)
            if number == "2":
                self.assertEqual(self.inventory.bounds_of(archive), (2, 41, 3, 42))
            else:
                with self.assertRaisesRegex(ValueError, "areaOfInterestA.json: non-finite"):
                    self.inventory.bounds_of(archive)

    def test_polygon_outage_requests_retry_after_successful_probe(self):
        inv = self.inventory
        for failure in (HTTPError("fixture", 503, "unavailable", {}, None), ValueError("invalid CORINE feature page")):
            with (self.subTest(failure=failure), self.build_patches(100), patch.object(inv, "products", return_value=[self.area]),
                  patch.object(inv, "cover_service_answers", return_value=True),
                  patch.object(inv.catalog, "_clc2018_query", side_effect=[[], failure])):
                with self.assertRaises(SystemExit) as result:
                    self.run_inventory(self.act)
                self.assertEqual(result.exception.code, 75)
                self.assertFalse((self.raw / "EMSR999_AOI01_clc2018.geojson").exists())
                record = json.loads((self.root / "inventory.json").read_text())
                self.assertEqual(record["areas"][0]["rejected"], [inv.PENDING])

    def test_a_download_cut_short_is_asked_again_and_leaves_no_file(self):
        inv = self.inventory
        listing = {"results": [{"aois": [{"number": 1, "name": "x", "products": [
            {"monitoring": False, "downloadPath": "http://fixture/p.zip", "type": "DEL", "version": {"statusCode": "F"}}]}]}]}
        asked = []

        class Reply:
            def __init__(self, url): self.url = url
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def read(self):
                asked.append(self.url)
                if self.url.endswith(".zip"):
                    raise IncompleteRead(b"PK", 1000)
                return json.dumps(listing).encode()
        archive = self.raw / "EMSR999_AOI01.zip"
        archive.unlink()
        with (patch.object(inv, "urlopen", lambda url, timeout: Reply(url)), patch.object(inv.time, "sleep"),
              patch.object(inv, "cover_service_answers", return_value=True), self.assertRaises(SystemExit) as result):
            self.run_inventory(self.act)
        self.assertEqual(result.exception.code, 75)
        self.assertEqual(sum(url.endswith(".zip") for url in asked), 5)
        self.assertEqual(sorted(path.name for path in self.raw.iterdir()), ["EMSR999.json", "activations.json"])
        self.assertEqual(json.loads((self.root / "inventory.json").read_text())["areas"][0]["rejected"], ["pending: a download did not finish"])

    def test_a_cut_that_the_server_does_not_announce_is_not_kept(self):
        """Without a length in the reply, Python reads what arrived and raises nothing."""
        inv = self.inventory
        store = BytesIO()
        with ZipFile(store, "w") as archive:
            archive.writestr("a.txt", "x" * 1000)
        for whole, check in ((b'{"results": []}', json.loads), (store.getvalue(), inv.whole_zip)):
            for replies, complete in (([whole[:-5], whole], True), ([whole[:-5]] * 5, False)):
                with (self.subTest(check=check, complete=complete), patch.object(inv.time, "sleep"),
                      patch.object(inv, "urlopen", side_effect=[BytesIO(reply) for reply in replies])):
                    if complete:
                        self.assertEqual(inv.get("http://fixture", check), whole)
                    else:
                        with self.assertRaises(inv.Pending):
                            inv.get("http://fixture", check)

    def test_one_page_that_does_not_answer_does_not_stop_the_others(self):
        inv = self.inventory
        other = {**self.act, "code": "EMSR998"}
        with (self.build_patches(100), patch.object(inv, "products", side_effect=[inv.Pending("pending: a download did not finish"), [self.area]]),
              patch.object(inv, "cover_service_answers", return_value=False), self.assertRaises(SystemExit) as result):
            self.run_inventory(other, self.act)
        self.assertEqual(result.exception.code, 75)
        areas = json.loads((self.root / "inventory.json").read_text())["areas"]
        self.assertEqual([row["id"] for row in areas], ["EMSR998", "EMSR999_AOI01"])
        self.assertEqual(areas[0]["rejected"], ["pending: a download did not finish"])

    def test_refused_polygon_request_is_not_retried(self):
        inv = self.inventory
        with (self.build_patches(100), patch.object(inv, "products", return_value=[self.area]),
              patch.object(inv, "cover_service_answers", return_value=True),
              patch.object(inv.catalog, "_clc2018_query", side_effect=HTTPError("fixture", 400, "bad request", {}, None))):
            self.run_inventory(self.act)
        record = json.loads((self.root / "inventory.json").read_text())
        self.assertEqual(record["areas"][0]["rejected"], ["could not be built"])

    def test_local_file_is_read_instead_of_the_service(self):
        inv = self.inventory
        window = {**self.window, "fuel_grid": [[145] * 40 for _ in range(40)]}
        source = {"file": "clc.gpkg", "md5": "0" * 32, "record": None}
        row = {}
        with (self.build_patches(100), patch.object(inv, "slice_tactical_aoi", return_value=window),
              patch.object(inv.catalog, "read_clc2018", side_effect=[[{}], [{}], []]) as read,
              patch.object(inv.catalog, "file_source", return_value=source),
              patch.object(inv.catalog, "_clc2018_query", side_effect=AssertionError("service asked")),
              patch.object(inv, "ignition_candidates", return_value=[]),
              patch.object(inv, "select_scooping_source", side_effect=ValueError)):
            inv.build(self.area, self.raw, row, cover_ready=True, clc2018=Path("clc.gpkg"))
        self.assertEqual([call.args[2:] for call in read.call_args_list], [(), ("512",), ("523",)])
        cover = json.loads((self.raw / "EMSR999_AOI01_clc2018.geojson").read_text())
        self.assertEqual(cover["file_source"], source)

    def test_water_just_beyond_thirty_km_is_not_rounded_in(self):
        inv = self.inventory
        window = {**self.window, "fuel_grid": [[145] * 40 for _ in range(40)]}
        water = {"utm_easting_m": 502000 + 30000.4, "utm_northing_m": 5002000, "distance_km": 30.0}
        row = {}
        with (self.build_patches(100), patch.object(inv, "slice_tactical_aoi", return_value=window),
              patch.object(inv.catalog, "_clc2018_query", side_effect=[[{}], [{}], []]), patch.object(inv, "ignition_candidates", return_value=[]),
              patch.object(inv, "sample_foci", return_value=[0] * inv.FOCI_RANGE[0]),
              patch.object(inv, "select_scooping_source", return_value=water)):
            inv.build(self.area, self.raw, row, cover_ready=True)
        self.assertEqual(inv.reasons(row), ["no water to scoop within 30 km"])

    def test_the_closest_of_fresh_water_and_sea_is_used(self):
        inv = self.inventory
        window = {**self.window, "fuel_grid": [[145] * 40 for _ in range(40)]}
        lake, sea = ({"name": name, "utm_easting_m": 502000 + metres, "utm_northing_m": 5002000} for name, metres in (("lake", 20000), ("sea", 8000)))
        for fresh, salt, expected in ((lake, sea, ("sea", 8.0)), (lake, None, ("lake", 20.0)), (None, sea, ("sea", 8.0))):
            row = {}
            with (self.subTest(expected=expected), self.build_patches(100), patch.object(inv, "slice_tactical_aoi", return_value=window),
                  patch.object(inv.catalog, "_clc2018_query", return_value=[{}]), patch.object(inv, "ignition_candidates", return_value=[]),
                  patch.object(inv, "sample_foci", return_value=[0] * inv.FOCI_RANGE[0]),
                  patch.object(inv.catalog, "nearest_sea_point", return_value=salt),
                  patch.object(inv, "select_scooping_source", **({"return_value": fresh} if fresh else {"side_effect": ValueError}))):
                inv.build(self.area, self.raw, row, cover_ready=True)
            self.assertEqual((row["water"]["name"], row["water_km"]), expected)
            self.assertEqual(inv.reasons(row), [])

    def test_distance_inside_ten_km_is_rejected_without_rounding(self):
        row = {}
        with self.build_patches(9.96):
            self.inventory.build(self.area, self.raw, row, cover_ready=False)
        self.assertEqual(row["nearest_km"], 9.96)
        self.assertEqual(self.inventory.reasons(row), ["within 10 km of a fire already used"])

    def test_tunisian_activation_inside_rectangle_is_excluded(self):
        inv = self.inventory
        tunisia = {**self.act, "code": "EMSR903", "countries": ["Tunisia"], "centroid": "POINT (8.5142 36.2542)"}
        cross_border = {**self.act, "countries": ["Spain", "Portugal"], "centroid": "POINT (-6.3032 41.3507)"}
        with patch.object(inv, "cover_service_answers", return_value=False), patch.object(inv, "products", return_value=[]) as products:
            self.run_inventory(tunisia, cross_border)
        products.assert_called_once_with("EMSR999", self.raw)
        record = json.loads((self.root / "inventory.json").read_text())
        self.assertEqual(record["summary"]["skipped"], {"outside Europe": 1})
