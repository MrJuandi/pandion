"""Offline tests for the new-fire inventory."""
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO, StringIO
from http.client import IncompleteRead
import json
from pathlib import Path
import struct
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


def shapefile(rows, fields=("grading",)):
    """Bytes of the .shp and .dbf of polygons given as (rings, attributes)."""
    shp = bytearray(100)
    for number, (rings, _) in enumerate(rows, 1):
        points = [point for ring in rings for point in ring]
        starts = [sum(map(len, rings[:index])) for index in range(len(rings))]
        record = struct.pack("<I4d2I", 5, 0, 0, 0, 0, len(rings), len(points))
        record += struct.pack(f"<{len(starts)}I", *starts) + b"".join(struct.pack("<2d", *point) for point in points)
        shp += struct.pack(">2I", number, len(record) // 2) + record
    head = 33 + 32 * len(fields)
    dbf = bytearray(struct.pack("<4xIHH20x", len(rows), head, 1 + 20 * len(fields)))
    for name in fields:
        dbf += struct.pack("<11sc4xB15x", name.encode(), b"C", 20)
    dbf += b"\r" + b"".join(b" " + b"".join(row[name].encode().ljust(20) for name in fields) for _, row in rows)
    return bytes(shp), bytes(dbf)


def square(west, south, side, clockwise=True):
    ring = [(west, south), (west, south + side), (west + side, south + side), (west + side, south), (west, south)]
    return ring if clockwise else ring[::-1]


class OlderActivationTests(unittest.TestCase):
    def setUp(self):
        self.inventory = load_inventory()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def package(self, layer, rows, prj='GEOGCS["GCS_WGS_1984"]'):
        archive = self.root / "EMSR207_AOI01.zip"
        with ZipFile(archive, "w") as package:
            for name, content in (("X_area_of_interest", shapefile([([square(0, 40, 1)], {"grading": ""})])), (layer, shapefile(rows))):
                package.writestr(f"{name}.shp", content[0])
                package.writestr(f"{name}.dbf", content[1])
                package.writestr(f"{name}.prj", prj)
        return archive

    def burnt(self, archive):
        with ZipFile(self.inventory.older_layers(archive)) as small:
            self.assertEqual(sorted(small.namelist()), ["areaOfInterestA.json", "observedEventA.json"])
            return [f["geometry"]["coordinates"] for f in json.loads(small.read("observedEventA.json"))["features"]]

    def test_shapefile_polygons_keep_their_holes_and_only_a_grading_drops_the_unaffected(self):
        rows = [([square(0, 40, 0.5), square(0.1, 40.1, 0.1, clockwise=False), square(0.6, 40, 0.1)], {"grading": "Highly Damaged"}),
                ([square(0.8, 40, 0.1)], {"grading": "Not Affected"})]
        for layer, count in (("X_crisis_information_poly", 2), ("X_crisis_information_poly_grading", 1)):
            with self.subTest(layer=layer):
                features = self.burnt(self.package(layer, rows))
                self.assertEqual([len(polygon) for polygon in features[0]], [2, 1])
                self.assertEqual(len(features), count)
                (self.root / "EMSR207_AOI01_layers.zip").unlink()

    def test_projected_shapefile_comes_out_in_longitude_and_latitude(self):
        archive = self.package("X_observed_event_a", [([square(500000, 4500000, 1000)], {"grading": ""})],
                               prj='PROJCS["WGS_1984_UTM_Zone_30N",GEOGCS["GCS_WGS_1984"]]')
        lon, lat = self.burnt(archive)[0][0][0][0]
        self.assertAlmostEqual(lon, -3, places=6)
        self.assertTrue(40 < lat < 41)

    def test_esri_json_is_passed_over_for_the_shapefile(self):
        archive = self.package("X_observedEventA_r1_v2", [([square(0, 40, 0.5)], {"grading": ""})])
        with ZipFile(archive, "a") as package:
            package.writestr("X_observedEventA_r1_v2.json", '{"features": [{"geometry": {"rings": []}}]}')
        self.assertEqual(self.burnt(archive)[0][0][0][0], [0, 40])

    def test_package_without_a_burnt_layer_is_refused(self):
        with self.assertRaisesRegex(ValueError, "without burnt area"):
            self.inventory.older_layers(self.package("X_general_information_poly", [([square(0, 40, 1)], {"grading": ""})]))

    def test_page_gives_the_delineation_or_the_grading_of_each_area(self):
        def tab(number, name):
            return f'aria-controls="aoi-{number}"\n aria-selected="false">\n AOI{number:02d} {name}\n </a>'

        names = ["EMSR207_01A_02GRADING_MAP_v1", "EMSR207_01A_01DELINEATION_MAP_v1", "EMSR207_01A_01DELINEATION_MAP_v2",
                 "EMSR207_01A_01DELINEATION_MONIT01_v3", "EMSR207_AOI02_GRA_PRODUCT_r1_RTP01_v1", "EMSR207_AOI03_FEP_PRODUCT_r1_RTP01_v1"]
        page = tab(1, "Torre de l&#039;Espanyol") + tab(2, "B") + tab(3, "C") + "".join(
            f'<a href="https://fixture/{name}_vector.zip">' for name in names) + "</html>"
        (self.root / "EMSR207.html").write_text(page)
        areas = self.inventory.older_products("EMSR207", self.root)
        self.assertEqual([(a["aoi"], a["place"], a["product"] and a["product"]["type"]) for a in areas],
                         [("AOI01", "Torre de l'Espanyol", "DEL"), ("AOI02", "B", "GRA"), ("AOI03", "C", None)])
        self.assertTrue(areas[0]["product"]["downloadPath"].endswith("01DELINEATION_MAP_v2_vector.zip"))

    def test_period_reads_the_older_list_and_earlier_candidates_count_as_used(self):
        inv = self.inventory
        raw = self.root / "raw"
        raw.mkdir()

        def activation(code, date, category="fire"):
            return {"code": code, "activationTime": f"{date}T10:00:00", "category": {"slug": category},
                    "centroid": "POINT (15.5 45.5)", "countries": [{"short_name": "Croatia"}]}

        listed = [activation("EMSR207", "2017-06-18"), activation("EMSN041", "2017-10-30"), activation("EMSR208", "2017-06-20", "flood"),
                  activation("EMSR100", "2016-07-01"), activation("EMSR633", "2022-09-14")]
        (raw / "activations-older.json").write_text(json.dumps({"next": None, "results": listed}))
        earlier = self.root / "earlier.json"
        earlier.write_text(json.dumps({"areas": [
            {"id": "kept", "rejected": [], "centre_lon_lat": [1, 41]},
            {"id": "shrub", "rejected": ["x"], "dry_shrub_share": 0.4, "centre_lon_lat": [2, 41]},
            {"id": "other", "rejected": ["x"], "dry_shrub_share": 0.1, "centre_lon_lat": [3, 41]},
            {"id": "unread", "rejected": ["x"]}]}))
        argv = ["inventory.py", "--out", str(self.root), "--period", "2017-01-01", "2022-12-31", "--also-used", str(earlier)]
        with (patch("sys.argv", argv), redirect_stdout(StringIO()), patch.object(inv, "cover_service_answers", return_value=False),
              patch.object(inv, "older_products", return_value=[]) as pages):
            inv.main()
        self.assertEqual([call.args[0] for call in pages.call_args_list], ["EMSR207", "EMSR633"])
        self.assertEqual({"kept", "shrub", "other", "unread"} & set(inv.KNOWN), {"kept", "shrub"})
        summary = json.loads((self.root / "inventory.json").read_text())["summary"]
        self.assertEqual(summary["fires_without_a_listed_area"], ["EMSR207", "EMSR633"])

    def test_period_reaching_the_newer_catalogue_is_refused(self):
        argv = ["inventory.py", "--out", str(self.root), "--period", "2022-01-01", "2023-06-01"]
        with patch("sys.argv", argv), patch("sys.stderr", StringIO()), self.assertRaises(SystemExit) as result:
            self.inventory.main()
        self.assertEqual(result.exception.code, 2)
