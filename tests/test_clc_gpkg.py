"""Offline tests of the CORINE GeoPackage reader, on a tiny GeoPackage built here."""
from hashlib import md5, sha256
import json
from pathlib import Path
import sqlite3
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from pandion import cems_catalog as catalog
from pandion.clc_gpkg import LAYER, _meets, file_source, read_clc2018
from pandion.geodesy import laea_to_wgs84, wgs84_to_laea

BOX = (-1.0, 42.0, -0.9, 42.1)


def square(w, s, e, n):
    return [(w, s), (e, s), (e, n), (w, n), (w, s)]


def blob(polygons, envelope=True):
    """GeoPackage geometry in EPSG:3035 of polygons given as lists of lon/lat rings."""
    projected = [[np.column_stack(wgs84_to_laea(*np.array(ring, float).T)) for ring in p] for p in polygons]

    def polygon(rings):
        return struct.pack("<BII", 1, 3, len(rings)) + b"".join(
            struct.pack("<I", len(r)) + r.astype("<f8").tobytes() for r in rings)

    body = (polygon(projected[0]) if len(projected) == 1
            else struct.pack("<BII", 1, 6, len(projected)) + b"".join(map(polygon, projected)))
    every = np.vstack([r for p in projected for r in p])
    bounds = (every[:, 0].min(), every[:, 0].max(), every[:, 1].min(), every[:, 1].max())
    header = b"GP\x00" + bytes([3 if envelope else 1]) + struct.pack("<i", 3035)
    return header + (struct.pack("<4d", *bounds) if envelope else b"") + body, bounds


def geopackage(path, features, layer=LAYER):
    """``features``: (OBJECTID, Code_18, polygons)."""
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE gpkg_spatial_ref_sys (srs_id INTEGER PRIMARY KEY, organization_coordsys_id INTEGER, definition TEXT)")
    db.execute("INSERT INTO gpkg_spatial_ref_sys VALUES (3035, 3035, 'LAEA')")
    db.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, srs_id INTEGER)")
    db.execute("INSERT INTO gpkg_geometry_columns VALUES (?, 'Shape', 3035)", (layer,))
    db.execute(f'CREATE TABLE "{layer}" (OBJECTID INTEGER PRIMARY KEY, Shape BLOB, Code_18 TEXT)')
    db.execute(f'CREATE VIRTUAL TABLE "rtree_{layer}_Shape" USING rtree(id, minx, maxx, miny, maxy)')
    for object_id, code, polygons in features:
        geometry, bounds = blob(polygons)
        db.execute(f'INSERT INTO "{layer}" VALUES (?, ?, ?)', (object_id, geometry, code))
        db.execute(f'INSERT INTO "rtree_{layer}_Shape" VALUES (?, ?, ?, ?, ?)', (object_id, *bounds))
    db.commit()
    db.close()


FEATURES = [
    (7, "311", [[square(-0.97, 42.02, -0.95, 42.04)]]),
    # Its bounding box covers the north-east corner of BOX; the triangle itself passes outside it.
    (2, "312", [[[(-0.95, 42.2), (-0.8, 42.2), (-0.8, 42.05), (-0.95, 42.2)]]]),
    # A hole that contains the whole box.
    (3, "313", [[square(-1.3, 41.8, -0.6, 42.3), square(-1.1, 41.9, -0.8, 42.2)]]),
    # A hole inside the box.
    (4, "321", [[square(-1.05, 42.05, -0.99, 42.09), square(-0.995, 42.06, -0.992, 42.07)]]),
    (5, "322", [[square(-2.0, 43.0, -1.9, 43.1)], [square(-0.93, 42.02, -0.92, 42.03)]]),
    (6, "512", [[square(-0.91, 42.08, -0.89, 42.11)]]),
    (1, "323", [[square(-1.2, 41.9, -0.7, 42.2)]]),  # contains the box, no vertex in it
    (8, "324", [[square(-0.951, 42.1 + 1e-5, -0.949, 42.11)]]),  # about 1 m north of the box
    (9, "324", [[square(-0.951, 42.1 - 1e-5, -0.949, 42.11)]]),  # about 1 m inside it
]


class LaeaTests(unittest.TestCase):
    def test_published_control_point_and_centre(self):
        # EPSG Guidance Note 7-2, ETRS89-extended / LAEA Europe example.
        x, y = wgs84_to_laea(5.0, 50.0)
        self.assertAlmostEqual(float(x), 3962799.45, delta=0.01)
        self.assertAlmostEqual(float(y), 2999718.85, delta=0.01)
        lon, lat = laea_to_wgs84(3962799.45, 2999718.85)
        self.assertAlmostEqual(float(lon), 5.0, delta=2e-7)
        self.assertAlmostEqual(float(lat), 50.0, delta=2e-7)
        np.testing.assert_allclose(laea_to_wgs84(4321000.0, 3210000.0), (10.0, 52.0), atol=1e-12)

    def test_round_trip_over_europe_is_below_a_tenth_of_a_millimetre(self):
        lon, lat = np.meshgrid(np.linspace(-32, 45, 78), np.linspace(27, 72, 46))
        x, y = wgs84_to_laea(lon, lat)
        x2, y2 = wgs84_to_laea(*laea_to_wgs84(x, y))
        self.assertLess(float(np.hypot(x2 - x, y2 - y).max()), 1e-4)
        back = laea_to_wgs84(x, y)
        np.testing.assert_allclose(back[0], lon, atol=1e-9)
        np.testing.assert_allclose(back[1], lat, atol=1e-9)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "clc.gpkg"
        geopackage(self.path, FEATURES)

    def test_only_polygons_that_meet_the_box_ordered_by_objectid(self):
        found = read_clc2018(self.path, BOX)
        self.assertEqual([f["properties"]["OBJECTID"] for f in found], [1, 4, 5, 6, 7, 9])
        self.assertEqual(found[0]["properties"], {"OBJECTID": 1, "Code_18": "323"})
        holed, multi = found[1]["geometry"], found[2]["geometry"]
        self.assertEqual((holed["type"], len(holed["coordinates"])), ("Polygon", 2))
        self.assertEqual((multi["type"], len(multi["coordinates"])), ("MultiPolygon", 2))
        np.testing.assert_allclose(holed["coordinates"][1], FEATURES[3][2][0][1], atol=1e-9)
        json.dumps(found, allow_nan=False)

    def test_class_filter(self):
        found = read_clc2018(self.path, BOX, "512")
        self.assertEqual([f["properties"]["OBJECTID"] for f in found], [6])
        self.assertEqual(read_clc2018(self.path, BOX, "111"), [])

    def test_touching_the_box_counts(self):
        ring = np.array(square(1.0, 0.0, 2.0, 1.0), float)
        self.assertTrue(_meets([[ring]], (0.0, 0.0, 1.0, 1.0)))
        self.assertTrue(_meets([[ring]], (0.0, 1.0, 1.0, 2.0)))  # one shared corner
        self.assertFalse(_meets([[ring]], (0.0, 0.0, 0.999, 1.0)))

    def test_broken_files(self):
        with self.assertRaisesRegex(FileNotFoundError, "not found"):
            read_clc2018(self.root / "none.gpkg", BOX)
        other = self.root / "other"
        other.write_text("no database here" * 20)
        with self.assertRaisesRegex(ValueError, "not a GeoPackage"):
            read_clc2018(other, BOX)
        cut = self.root / "cut.gpkg"
        cut.write_bytes(self.path.read_bytes()[:-2000])
        with self.assertRaisesRegex(ValueError, "truncated"):
            read_clc2018(cut, BOX)
        wrong = self.root / "wrong.gpkg"
        geopackage(wrong, [], layer="roads")
        with self.assertRaisesRegex(ValueError, "not the CORINE 2018 GeoPackage"):
            read_clc2018(wrong, BOX)
        plain = self.root / "plain.sqlite"
        sqlite3.connect(plain).execute("CREATE TABLE t(a)").connection.close()
        with self.assertRaisesRegex(ValueError, "cannot read"):
            read_clc2018(plain, BOX)
        db = sqlite3.connect(self.path)
        db.execute(f'UPDATE "{LAYER}" SET Shape = substr(Shape, 1, 60) WHERE OBJECTID = 7')
        db.commit()
        db.close()
        with self.assertRaisesRegex(ValueError, "bad geometry in OBJECTID 7"):
            read_clc2018(self.path, BOX)


class ExtractTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "clc.gpkg"
        geopackage(self.path, [(1, "322", [[square(-0.80, 42.40, -0.60, 42.50)]]),
                               (2, "512", [[square(-0.58, 42.40, -0.55, 42.404)]])])
        self.product = catalog.ACTIVATIONS["EMSR921"]["products"]["del"]
        self.target = self.root / catalog.landcover_filename("EMSR921")

    def fetch(self, pinned):
        bounds = {"aoi_bounds_wgs84": (-0.80, 42.40, -0.60, 42.50)}
        with patch.dict(catalog.ACTIVATIONS["EMSR921"], bounds), patch.dict(self.product, {"landcover_sha256": pinned}), \
                patch.object(catalog, "urlopen", side_effect=AssertionError("no network")):
            return catalog.fetch_clc2018("EMSR921", self.target, self.path)

    def test_extract_records_the_file_and_the_scenario_names_it(self):
        digest = self.fetch("")
        self.assertEqual(digest, sha256(self.target.read_bytes()).hexdigest())
        source = {"file": "clc.gpkg", "md5": md5(self.path.read_bytes()).hexdigest(), "record": None}
        self.assertEqual(file_source(self.path), source)
        extract = json.loads(self.target.read_text())
        self.assertEqual(extract["file_source"], source)
        self.assertEqual([f["properties"]["OBJECTID"] for f in extract["water_bodies"]], [2])
        archive = self.root / "emsr921_del.zip"
        with ZipFile(archive, "w") as package:
            for name, ring in (("areaOfInterestA", square(-0.80, 42.40, -0.60, 42.50)),
                               ("observedEventA", square(-0.72, 42.43, -0.68, 42.46))):
                package.writestr(f"{name}.json", json.dumps({"type": "FeatureCollection", "features": [
                    {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}))
        hashes = {"sha256": sha256(archive.read_bytes()).hexdigest(), "landcover_sha256": digest}
        with patch.dict(self.product, hashes):
            scenario = catalog.build_cems_scenario("EMSR921", archive, 200.0, landcover_path=self.target)
        self.assertEqual(scenario["provenance"]["fuel_source"],
                         {"dataset": "CORINE Land Cover 2018 (EEA)", **source, "extract_sha256": digest})

    def test_pinned_digest_and_existing_extracts_are_respected(self):
        with self.assertRaisesRegex(ValueError, "rounded differently"):
            self.fetch("0" * 64)
        self.assertFalse(self.target.exists())
        self.target.write_bytes(b"the service's extract")
        with self.assertRaisesRegex(ValueError, "is not replaced"):
            self.fetch("")
        self.assertEqual(self.target.read_bytes(), b"the service's extract")
        self.target.unlink()
        land = read_clc2018(self.path, (-0.80, 42.40, -0.60, 42.50))
        water = read_clc2018(self.path, (-1.1, 42.1, -0.3, 42.8), "512")
        plain = catalog.landcover_bytes(land, water)
        self.fetch(sha256(plain).hexdigest())  # if the pinned bytes are reproduced, they are what is written
        self.assertEqual(self.target.read_bytes(), plain)


if __name__ == "__main__":
    unittest.main()
