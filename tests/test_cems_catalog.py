"""Unit tests for the CEMS multi-incident catalog and scenario builder."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from pandion import cems_catalog
from pandion.cems_catalog import (
    ACTIVATIONS,
    UNIVERSAL_CORINE_CROSSWALK,
    build_cems_scenario,
    cems_product_url,
    landcover_bytes,
    landcover_filename,
    universal_clc_to_scott_burgan,
)


class TestCemsCatalog(unittest.TestCase):
    def test_build_cli_uses_cached_package_and_corine_paths(self):
        for activation, filename, landcover in (
            ("eMsR625_aOi01", "emsr625-aoi01_del.zip", None),
            ("eMsR656", "emsr656_del.zip", "emsr656_clc2018.geojson"),
        ):
            with self.subTest(activation=activation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                args = ["cems_catalog", "build", "--activation", activation, "--directory", directory]
                with patch("sys.argv", args), patch.object(
                    cems_catalog, "build_cems_scenario", return_value={}
                ) as build, redirect_stdout(StringIO()):
                    cems_catalog.main()
                self.assertEqual(build.call_args.args[0].upper(), activation.upper())
                self.assertEqual(build.call_args.args[1], root / filename)
                self.assertEqual(build.call_args.kwargs.get("landcover_path"), root / landcover if landcover else None)

    def test_report_is_not_a_catalog_action(self):
        with patch("sys.argv", ["cems_catalog", "report"]), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as result:
                cems_catalog.main()
        self.assertEqual(result.exception.code, 2)

    def test_universal_crosswalk_completeness(self):
        expected_classes = {
            "211", "212", "221", "222", "223", "231", "242", "243",
            "311", "312", "313", "321", "322", "323", "324", "333",
            "411", "998",
        }
        self.assertEqual(set(UNIVERSAL_CORINE_CROSSWALK.keys()), expected_classes)
        for code, entry in UNIVERSAL_CORINE_CROSSWALK.items():
            self.assertIn("sb_code", entry)
            self.assertIn("sb_model", entry)
            self.assertIn("rationale", entry)

    def test_universal_clc_mapping(self):
        self.assertEqual(universal_clc_to_scott_burgan("323-Sclerophyllous"), 145)  # SH5
        self.assertEqual(universal_clc_to_scott_burgan("223-Olive groves"), 0)       # NB
        self.assertEqual(universal_clc_to_scott_burgan("231-Pastures"), 102)        # GR2
        self.assertEqual(universal_clc_to_scott_burgan("322-Heathland"), 146)       # SH6
        self.assertEqual(universal_clc_to_scott_burgan("333-Sparse"), 101)          # GR1
        self.assertEqual(universal_clc_to_scott_burgan("411-Marshes"), 0)           # NB
        self.assertEqual(universal_clc_to_scott_burgan("unknown"), 0)

    def test_activation_registry_structure(self):
        for act_id in ("EMSR578", "EMSR590", "EMSR592", "EMSR600"):
            self.assertIn(act_id, ACTIVATIONS)
            act = ACTIVATIONS[act_id]
            self.assertIn(act["utm_zone"], (29, 30, 31, 32))
            self.assertTrue(act["epsg"].startswith("EPSG:"))
            self.assertIn(act["default_split"], ("development", "validation", "reserved"))
            self.assertIn("del", act["products"])
            url = cems_product_url(act_id, "del")
            self.assertTrue(url.startswith("https://"))
            self.assertTrue(url.endswith(".zip"))

    def test_additional_development_incidents_are_development_only(self):
        from pandion.cems_catalog import incidents_for_split, raw_package_name
        development = incidents_for_split("development")
        self.assertEqual(development, (
            "EMSR578", "EMSR583", "EMSR625_AOI01", "EMSR625_AOI02", "EMSR602_AOI02",
            "EMSR602_AOI04", "EMSR365", "EMSR375", "EMSR457", "EMSR458",
            "EMSR522", "EMSR538", "EMSR545", "EMSR581", "EMSR597",
            "EMSR599_AOI01", "EMSR599_AOI02", "EMSR620", "EMSR623", "EMSR632",
            "EMSR656", "EMSR704", "EMSR719", "EMSR837_AOI03", "EMSR837_AOI05",
            "EMSR837_AOI06", "EMSR837_AOI07", "EMSR837_AOI08", "EMSR837_AOI14", "EMSR837_AOI15",
            "EMSR837_AOI16", "EMSR837_AOI17", "EMSR881", "EMSR888", "EMSR892",
            "EMSR896", "EMSR898_AOI01", "EMSR900_AOI01", "EMSR900_AOI02", "EMSR900_AOI03",
            "EMSR913", "EMSR921", "EMSR678_AOI01", "EMSR812_AOI01",
            "EMSR672_AOI01", "EMSR674_AOI01", "EMSR690_AOI01", "EMSR740_AOI02", "EMSR747_AOI01",
            "EMSR749_AOI01", "EMSR806_AOI01", "EMSR809_AOI01", "EMSR815_AOI01", "EMSR824_AOI02",
            "EMSR824_AOI03", "EMSR825_AOI01", "EMSR831_AOI01", "EMSR833_AOI01", "EMSR833_AOI02",
            "EMSR895_AOI01", "EMSR906_AOI02", "EMSR907_AOI01", "EMSR923_AOI01", "EMSR925_AOI01",
            "EMSR931_AOI01",
        ))
        self.assertEqual(len(incidents_for_split("final_test")), 22)
        self.assertFalse({a[:7] for a in incidents_for_split("final_test")} & {a[:7] for a in ACTIVATIONS
                                                                               if ACTIVATIONS[a]["default_split"] != "final_test"})
        self.assertEqual(incidents_for_split("validation"), ("EMSR590",))
        self.assertEqual(incidents_for_split("reserved"), ("EMSR592", "EMSR600"))
        self.assertEqual(raw_package_name("EMSR578"), "emsr578_del.zip")
        self.assertEqual(raw_package_name("EMSR625_AOI02"), "emsr625-aoi02_del.zip")
        self.assertTrue(cems_product_url("EMSR457").endswith("EMSR457_AOI01_DEL_PRODUCT_r1_RTP01_v2_vector.zip"))
        self.assertEqual(
            cems_product_url("EMSR625_AOI02"),
            "https://cems-mapping-website.s3.eu-west-1.amazonaws.com/static/activations/EMSR625/"
            "EMSR625_AOI02_DEL_PRODUCT_r1_RTP01_v1_vector.zip",
        )
        self.assertEqual(ACTIVATIONS["EMSR602_AOI02"]["epsg"], "EPSG:25829")
        self.assertIsNone(ACTIVATIONS["EMSR583"]["products"]["del"]["acquired_at_utc"])

    def test_registry_geography_and_crs_match_registered_activations(self):
        self.assertEqual(
            (ACTIVATIONS["EMSR590"]["name"], ACTIVATIONS["EMSR590"]["country"]),
            ("Las Hurdes / Sierra de Francia", "Spain"),
        )
        self.assertEqual(
            (ACTIVATIONS["EMSR592"]["name"], ACTIVATIONS["EMSR592"]["country"]),
            ("Landiras / La Teste-de-Buch", "France"),
        )
        self.assertEqual(
            (ACTIVATIONS["EMSR600"]["name"], ACTIVATIONS["EMSR600"]["country"],
             ACTIVATIONS["EMSR600"]["utm_zone"], ACTIVATIONS["EMSR600"]["epsg"]),
            ("Massarosa", "Italy", 32, "EPSG:25832"),
        )

    def test_correct_hash_does_not_bypass_geographic_bounds(self):
        from hashlib import sha256

        wrong_place = [[[-4.6, 36.6], [-4.5, 36.6], [-4.5, 36.7],
                        [-4.6, 36.7], [-4.6, 36.6]]]
        feature_collection = {"type": "FeatureCollection", "features": [{
            "type": "Feature", "geometry": {"type": "Polygon", "coordinates": wrong_place},
            "properties": {},
        }]}
        empty_collection = {"type": "FeatureCollection", "features": []}
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "mislabeled_emsr590.zip"
            with ZipFile(zip_path, "w") as zf:
                zf.writestr("areaOfInterestA.json", json.dumps(feature_collection))
                zf.writestr("naturalLandUseA.json", json.dumps(empty_collection))
                zf.writestr("observedEventA.json", json.dumps(empty_collection))
            digest = sha256(zip_path.read_bytes()).hexdigest()
            with patch.dict(ACTIVATIONS["EMSR590"]["products"]["del"], {"sha256": digest}):
                with self.assertRaisesRegex(ValueError, "outside registered WGS84 bounds"):
                    build_cems_scenario("EMSR590", zip_path)

    def test_rapid_mapping_package_takes_fuel_and_water_from_a_verified_corine_extract(self):
        """D-75: packages without naturalLandUseA use the pinned CORINE 2018 extract."""
        from hashlib import sha256
        self.assertTrue(cems_product_url("EMSR921").startswith("https://rapidmapping.emergency.copernicus.eu/backend/"))
        self.assertEqual(landcover_filename("EMSR837_AOI05"), "emsr837-aoi05_clc2018.geojson")

        def polygon(w, s, e, n):
            return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}

        aoi = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
                                                         "geometry": polygon(-0.80, 42.40, -0.60, 42.50)}]}
        burnt = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"area": 300.0},
                                                           "geometry": polygon(-0.72, 42.43, -0.68, 42.46)}]}
        land = [{"type": "Feature", "properties": {"OBJECTID": 1, "Code_18": "322"},
                 "geometry": polygon(-0.80, 42.40, -0.60, 42.50)}]
        # About 2.5 km by 0.45 km of open water: passes the D-70 scooping screen.
        water = [{"type": "Feature", "properties": {"OBJECTID": 2, "Code_18": "512"},
                  "geometry": polygon(-0.58, 42.40, -0.55, 42.404)}]
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path, extract = Path(tmpdir) / "emsr921_del.zip", Path(tmpdir) / landcover_filename("EMSR921")
            with ZipFile(zip_path, "w") as zf:
                zf.writestr("EMSR921_AOI01_DEL_PRODUCT_areaOfInterestA_v1.json", json.dumps(aoi))
                zf.writestr("EMSR921_AOI01_DEL_PRODUCT_observedEventA_v1.json", json.dumps(burnt))
            extract.write_bytes(landcover_bytes(land, water))
            hashes = {"sha256": sha256(zip_path.read_bytes()).hexdigest(),
                      "landcover_sha256": sha256(extract.read_bytes()).hexdigest()}
            with patch.dict(ACTIVATIONS["EMSR921"]["products"]["del"], hashes):
                with self.assertRaises(FileNotFoundError):
                    build_cems_scenario("EMSR921", zip_path, cell_size_m=200.0)
                scenario = build_cems_scenario("EMSR921", zip_path, cell_size_m=200.0, landcover_path=extract)
            with patch.dict(ACTIVATIONS["EMSR921"]["products"]["del"],
                            {**hashes, "layers_sha256": hashes["sha256"], "sha256": "0" * 64}):
                layers_scenario = build_cems_scenario("EMSR921", zip_path, cell_size_m=200.0, landcover_path=extract)
            self.assertEqual(layers_scenario, scenario)
            with patch.dict(ACTIVATIONS["EMSR921"]["products"]["del"], {**hashes, "landcover_sha256": "0" * 64}):
                with self.assertRaisesRegex(ValueError, "CORINE extract SHA-256"):
                    build_cems_scenario("EMSR921", zip_path, cell_size_m=200.0, landcover_path=extract)
        self.assertTrue(any(146 in row for row in scenario["fuel_grid"]))  # CORINE 322 -> SH6
        self.assertGreater(scenario["initial_perimeter"]["burned_cells_count"], 0)
        self.assertEqual(scenario["provenance"]["fuel_source"]["extract_sha256"], hashes["landcover_sha256"])
        eligible = [w for w in scenario["water_scooping_waypoints"] if w["eligible_for_scooping"]]
        self.assertEqual([w["name"] for w in eligible], ["CORINE 512 water body"])

    def test_build_cems_scenario_with_mock_zip_zone30(self):
        """Test building a scenario for Zone 30N (EMSR590) with synthetic GeoJSON."""
        aoi_poly = [[[-6.3, 40.43], [-6.1, 40.43], [-6.1, 40.52], [-6.3, 40.52], [-6.3, 40.43]]]
        burn_poly = [[[-6.25, 40.45], [-6.20, 40.45], [-6.20, 40.48], [-6.25, 40.48], [-6.25, 40.45]]]
        landuse_poly = [[[-6.28, 40.44], [-6.15, 40.44], [-6.15, 40.50], [-6.28, 40.50], [-6.28, 40.44]]]

        mock_aoi = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": aoi_poly}, "properties": {}}]}
        mock_landuse = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": landuse_poly}, "properties": {"info": "322-Heathland"}}]}
        mock_hydro = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-6.22, 40.47]}, "properties": {"name": "Piscina Natural", "obj_type": "BH080-Lake"}}]}
        mock_obs = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": burn_poly}, "properties": {"notation": "Burnt area", "area": 250.0}}]}

        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "emsr590_mock.zip"
            with ZipFile(zip_path, "w") as zf:
                zf.writestr("EMSR590_AOI01_DEL_PRODUCT_areaOfInterestA_r1_v1.json", json.dumps(mock_aoi))
                zf.writestr("EMSR590_AOI01_DEL_PRODUCT_naturalLandUseA_r1_v1.json", json.dumps(mock_landuse))
                zf.writestr("EMSR590_AOI01_DEL_PRODUCT_hydrographyA_r1_v1.json", json.dumps(mock_hydro))
                zf.writestr("EMSR590_AOI01_DEL_PRODUCT_observedEventA_r1_v1.json", json.dumps(mock_obs))

            with self.assertRaisesRegex(ValueError, "differs from registered hash"):
                build_cems_scenario("EMSR590", zip_path, cell_size_m=500.0, stage="del")
            from hashlib import sha256
            fixture_hash = sha256(zip_path.read_bytes()).hexdigest()
            with patch.dict(ACTIVATIONS["EMSR590"]["products"]["del"], {"sha256": fixture_hash}):
                scenario = build_cems_scenario("EMSR590", zip_path, cell_size_m=500.0, stage="del")
            self.assertEqual(scenario["schema_version"], "nightjar-cems-scenario-0.1")
            self.assertEqual(scenario["activation_id"], "EMSR590")
            self.assertEqual(scenario["crs"]["utm_zone"], 30)
            self.assertEqual(scenario["crs"]["code"], "EPSG:25830")
            self.assertEqual(scenario["default_split"], "validation")
            self.assertEqual(scenario["provenance"]["source_zip_sha256"], fixture_hash)
            self.assertEqual(scenario["provenance"]["source_stage"], "del")
            self.assertGreater(scenario["initial_perimeter"]["burned_cells_count"], 0)
            # Check fuel code 146 (SH6 from 322) was rasterized
            fuel_grid = scenario["fuel_grid"]
            self.assertTrue(any(146 in row for row in fuel_grid))
            self.assertEqual(scenario["position_semantics"]["source_raster_samples"], "cell centers")
            self.assertEqual(scenario["grid"]["origin_semantics"], "southwest cell boundary")
            self.assertIn("unavailable coverage", scenario["provenance"]["coordinate_contract"]["fuel_coverage"])

    def test_asymmetric_projected_layers_use_north_rows_east_columns(self):
        from hashlib import sha256
        from pandion.geodesy import utm_to_wgs84

        zone, size = 30, 100.0
        x0, y0 = 500000.25, 4400000.25

        def lonlat(x, y):
            return list(utm_to_wgs84(x, y, zone=zone))

        def polygon(col0, row0, col1, row1):
            return [[lonlat(x0 + col0 * size, y0 + row0 * size),
                     lonlat(x0 + col1 * size, y0 + row0 * size),
                     lonlat(x0 + col1 * size, y0 + row1 * size),
                     lonlat(x0 + col0 * size, y0 + row1 * size),
                     lonlat(x0 + col0 * size, y0 + row0 * size)]]

        def feature(coords, properties=None):
            return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": coords},
                    "properties": properties or {}}

        aoi = feature(polygon(0, 0, 4, 2))
        land = feature(polygon(2, 0, 3, 1), {"info": "231-Pastures"})
        water = feature(polygon(0, 1, 1, 2), {"name": "water"})
        burn = feature(polygon(3, 1, 4, 2))
        payloads = {
            "areaOfInterestA": {"type": "FeatureCollection", "features": [aoi]},
            "naturalLandUseA": {"type": "FeatureCollection", "features": [land]},
            "hydrographyA": {"type": "FeatureCollection", "features": [water]},
            "observedEventA": {"type": "FeatureCollection", "features": [burn]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "asymmetric.zip"
            with ZipFile(path, "w") as archive:
                for layer, data in payloads.items():
                    archive.writestr(f"{layer}.json", json.dumps(data))
            digest = sha256(path.read_bytes()).hexdigest()
            with patch.dict(ACTIVATIONS["EMSR590"]["products"]["del"], {"sha256": digest}), patch.dict(
                ACTIVATIONS["EMSR590"], {"aoi_bounds_wgs84": (-4.0, 39.0, -2.0, 41.0)}
            ):
                scenario = build_cems_scenario("EMSR590", path, cell_size_m=size)

        self.assertEqual((scenario["grid"]["rows"], scenario["grid"]["cols"]), (3, 4))
        self.assertEqual(scenario["fuel_grid"], [[0, 0, 102, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(scenario["water_mask"], [[False, False, False, False],
                                                     [True, False, False, False],
                                                     [False, False, False, False]])
        self.assertEqual(scenario["fuel_grid"][1][0], 0)
        self.assertEqual(scenario["burn_mask"], [[False, False, False, False],
                                                   [False, False, False, True],
                                                   [False, False, False, False]])
        self.assertAlmostEqual(scenario["grid"]["origin_utm_easting_m"], x0, places=2)
        self.assertAlmostEqual(scenario["grid"]["origin_utm_northing_m"], y0, places=2)

    def test_build_cems_scenario_with_real_emsr578_if_available(self):
        real_zip = Path("data/raw/emsr578/del.zip")
        if not real_zip.exists():
            self.skipTest("data/raw/emsr578/del.zip not present")

        scenario = build_cems_scenario("EMSR578", real_zip, cell_size_m=100.0, stage="del")
        self.assertEqual(scenario["schema_version"], "nightjar-cems-scenario-0.1")
        self.assertEqual(scenario["activation_id"], "EMSR578")
        self.assertEqual(scenario["crs"]["utm_zone"], 31)
        self.assertEqual(scenario["crs"]["code"], "EPSG:25831")
        self.assertEqual(scenario["default_split"], "development")
        # 1500 cells burned at 100m resolution = 1500.0 ha
        self.assertEqual(scenario["initial_perimeter"]["burned_cells_count"], 1500)
        self.assertEqual(scenario["initial_perimeter"]["rasterized_area_ha"], 1500.0)
        self.assertGreater(len(scenario["water_scooping_waypoints"]), 0)


if __name__ == "__main__":
    unittest.main()
