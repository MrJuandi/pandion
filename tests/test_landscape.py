"""Offline tests for the real surroundings drawn by the 3D viewer."""
import base64
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock
from urllib.parse import parse_qs, urlsplit

import numpy as np

from pandion.geodesy import utm_to_wgs84, wgs84_to_utm
from pandion.landscape import (SCHEMA_VERSION, TERRAIN_CRS, _boxes, _fetch, _terrain_subset, acquire_landscape, landscape_payload,
                               read_ascii_grid, reproject_axes, sample_grid)
from pandion.viewer import build_viewer_html

JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAASABIAAD/4QBMRXhpZgAATU0AKgAAAAgAAYdpAAQAAAABAAAAGgAAAAAAA6ABAAMAAAABAAEAAKACAAQAAAABAAAAQK"
    "ADAAQAAAABAAAAQAAAAAD/7QA4UGhvdG9zaG9wIDMuMAA4QklNBAQAAAAAAAA4QklNBCUAAAAAABDUHYzZjwCyBOmACZjs+EJ+/8AAEQgAQABA"
    "AwEiAAIRAQMRAf/EAB8AAAEFAQEBAQEBAAAAAAAAAAABAgMEBQYHCAkKC//EALUQAAIBAwMCBAMFBQQEAAABfQECAwAEEQUSITFBBhNRYQcicR"
    "QygZGhCCNCscEVUtHwJDNicoIJChYXGBkaJSYnKCkqNDU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6g4SFhoeIiYqSk5SV"
    "lpeYmZqio6Slpqeoqaqys7S1tre4ubrCw8TFxsfIycrS09TV1tfY2drh4uPk5ebn6Onq8fLz9PX29/j5+v/EAB8BAAMBAQEBAQEBAQEAAAAAAA"
    "ABAgMEBQYHCAkKC//EALURAAIBAgQEAwQHBQQEAAECdwABAgMRBAUhMQYSQVEHYXETIjKBCBRCkaGxwQkjM1LwFWJy0QoWJDThJfEXGBkaJico"
    "KSo1Njc4OTpDREVGR0hJSlNUVVZXWFlaY2RlZmdoaWpzdHV2d3h5eoKDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8"
    "jJytLT1NXW19jZ2uLj5OXm5+jp6vLz9PX29/j5+v/bAEMACQkJCQkJEAkJEBYQEBAWHhYWFhYeJh4eHh4eJi4mJiYmJiYuLi4uLi4uLjc3Nzc3"
    "N0BAQEBASEhISEhISEhISP/bAEMBCwwMEhESHxERH0szKjNLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0"
    "tLS//dAAQABP/aAAwDAQACEQMRAD8A5QAAYHSgAAYHSgAAYHSgAAYHSuIyAAAYHSgAAYHSgAAYHSgAAYHSgAAAGB0oAAGB0oAAGB0oAAGB0oAA"
    "ABgdKAABgdKAABgdKAABgdKAP//Q5QAAYHSgAAYHSgAAYHSgAAYHSuIyAAAYHSgAAYHSgAAYHSgAAYHSgAAAGB0oAAGB0oAAGB0oAAGB0oAAAB"
    "gdKAABgdKAABgdKAABgdKAP//R5QAAYHSgAAYHSgAAYHSgAAYHSuIyAAAYHSgAAYHSgAAYHSgAAYHSgAAAGB0oAAGB0oAAGB0oAAGB0oAAABgd"
    "KAABgdKAABgdKAABgdKAP//S5QAAYHSgAAYHSgAAYHSgAAYHSuIyAAAYHSgAAYHSgAAYHSgAAYHSgAAAGB0oAAGB0oAAGB0oAAGB0oAAABgdKA"
    "ABgdKAABgdKAABgdKAP//Z")
GRID = {"rows": 5, "cols": 5, "cell_size_m": 100.0, "origin_utm_easting_m": 300000.0, "origin_utm_northing_m": 4600000.0}


def write_landscape(directory: Path, height=lambda x, y: 500 + 0.1 * (x - 300000) + 0.05 * (y - 4600000), grid=GRID) -> dict:
    """A small landscape directory whose files have the shape the IGN services return."""
    directory.mkdir(parents=True, exist_ok=True)
    near, far = _boxes(grid)
    files = {"near_photo": "x-near.jpg", "far_photo": "x-far.jpg", "near_terrain": "x-near.asc", "far_terrain": "x-far.asc"}
    for kind, (x, y, side), size in (("near", near, 50.0), ("far", far, 400.0)):
        (directory / files[f"{kind}_photo"]).write_bytes(JPEG)
        n = int(side / size) + 2
        x0, y0 = x - size, y - size
        rows = [[height(x0 + (j + .5) * size, y0 + (i + .5) * size) for j in range(n)] for i in reversed(range(n))]
        body = "\n".join(" ".join(f"{v:.3f}" for v in row) for row in rows)
        (directory / files[f"{kind}_terrain"]).write_text(
            "\r\n--wcs\r\nContent-Type: application/asc\r\nContent-ID: coverage/out.asc\r\n\r\n"
            f"ncols        {n}\nnrows        {n}\nxllcorner    {x0}\nyllcorner    {y0}\ncellsize     {size}\n{body}\n"
            "\r\n--wcs\r\nContent-Type: application/octet-stream\r\n\r\n9 9 9\r\n--wcs--\r\n", newline="")
    manifest = {"schema_version": SCHEMA_VERSION, "name": "x", "crs": "EPSG:25831", "grid": grid, "near_box_m": near, "far_box_m": far,
                "files": files, "sha256": {k: hashlib.sha256((directory / f).read_bytes()).hexdigest() for k, f in files.items()},
                "photo_dates": ["2025-05"], "attribution": "IGN, CC BY 4.0", "license": "CC BY 4.0"}
    (directory / "landscape.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def replay(**changes) -> dict:
    return {"scenario_id": "land", "policy": "heuristic", "horizon_s": 120, "grid": {"rows": 5, "cols": 5, "cell_size_m": 100},
            "origin_m": [300000, 4600000], "crs": "EPSG:25831", "arrival_time_s": [[None] * 5 for _ in range(5)],
            "fuel_grid": [[101] * 5 for _ in range(5)], "water_mask": [[False] * 5 for _ in range(5)],
            "elevation_m": [[500.0] * 5 for _ in range(5)], **changes}


def heights(part: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(part["heights_dm"]), "<u2").reshape(part["n"], part["n"]) / 10


class LandscapeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "x"
        self.manifest = write_landscape(self.directory)

    def test_reads_the_grid_inside_a_multipart_response_south_row_first(self):
        values, west, south, size = read_ascii_grid(self.directory / "x-near.asc")
        self.assertEqual((west, south, size), (298950.0, 4598950.0, 50.0))
        self.assertGreater(values[-1, 0], values[0, 0])
        self.assertAlmostEqual(float(sample_grid((values, west, south, size), np.array([300100.0]), np.array([4600200.0]))[0, 0]), 520.0, places=2)

    def test_incomplete_terrain_is_rejected(self):
        path = self.directory / "short.asc"
        path.write_text("ncols 2\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 5\n1 2 3\n")
        with self.assertRaisesRegex(ValueError, "expected 4 heights"):
            read_ascii_grid(path)
        path.write_text("ncols 2\nnrows 1\nxllcorner 0\nyllcorner 0\ncellsize 5\nnodata_value -999\n1 -999\n")
        with self.assertRaisesRegex(ValueError, "gaps"):
            read_ascii_grid(path)

    def test_payload_places_heights_in_grid_metres(self):
        payload = landscape_payload(self.directory, self.manifest)
        near, far = payload["near"], payload["far"]
        self.assertEqual((near["x0"], near["y0"], near["side_m"]), (-1000.0, -1000.0, 2500.0))
        self.assertEqual((far["x0"], far["side_m"]), (-11750.0, 24000.0))
        # Node (row 120, col 110) of the detailed part lies 100 m east and 200 m north of the grid origin.
        self.assertAlmostEqual(heights(near)[120, 110], 520.0, delta=0.11)

    def test_detailed_and_surrounding_ground_meet_at_the_rim(self):
        bumpy = Path(self.directory.parent / "bumpy")
        manifest = write_landscape(bumpy, lambda x, y: 900 + 60 * np.sin(x / 90) * np.cos(y / 70))
        payload = landscape_payload(bumpy, manifest)
        near, far = heights(payload["near"]), heights(payload["far"])
        first = int((payload["near"]["x0"] - payload["far"]["x0"]) / payload["far"]["step_m"])
        np.testing.assert_allclose(near[0, ::5], far[first, first:first + 51], atol=0.11)

    def test_zones_29_and_31_read_zone_30_heights_at_the_right_place(self):
        for zone, grid in ((29, {**GRID, "origin_utm_easting_m": 642233.21, "origin_utm_northing_m": 4713606.66}), (31, GRID)):
            crs, requests = f"EPSG:258{zone}", []
            # The service holds a slope defined in zone 30 coordinates.
            cx, cy = wgs84_to_utm(*utm_to_wgs84(grid["origin_utm_easting_m"], grid["origin_utm_northing_m"], zone=zone), zone=30)
            plane = lambda x, y: 900 + 0.02 * (x - cx) + 0.01 * (y - cy)

            def service(url):
                query = parse_qs(urlsplit(url).query)
                if query["REQUEST"][0] == "GetMap":
                    self.assertEqual(query["CRS"], [crs])
                    return JPEG
                if query["REQUEST"][0] == "GetFeatureInfo":
                    return b"FECHA = '2024-06'"
                requests.append(query["COVERAGEID"][0])
                west, east, south, north = (float(v) for part in query["SUBSET"] for v in part[2:-1].split(","))
                size = 50.0 if requests[-1].endswith("_5") else 200.0
                cols, rows = int((east - west) / size) + 1, int((north - south) / size) + 1
                xs, ys = west + (np.arange(cols) + .5) * size, south + (np.arange(rows) + .5) * size
                body = "\n".join(" ".join(f"{v:.3f}" for v in row) for row in plane(xs[None, :], ys[:, None])[::-1])
                return f"ncols {cols}\nnrows {rows}\nxllcorner {west}\nyllcorner {south}\ncellsize {size}\n{body}\n".encode()

            directory = self.directory.parent / str(zone)
            with self.subTest(zone=zone), mock.patch("pandion.landscape._get", service), \
                    mock.patch("pandion.landscape._terrain_subset", lambda box, crs, step: _terrain_subset(box, crs, 200)):
                manifest = acquire_landscape({"grid": grid, "crs": {"code": crs}}, directory, "z")
                self.assertEqual((requests, manifest["terrain_crs"]), (["Elevacion25830_5", "Elevacion25830_25"], TERRAIN_CRS))
                payload = landscape_payload(directory, manifest)
                for part in (payload["near"], payload["far"]):
                    drawn = heights(part)
                    for row, col in ((0, 0), (0, part["n"] - 1), (part["n"] // 2, part["n"] // 3), (part["n"] - 1, part["n"] - 1)):
                        x = grid["origin_utm_easting_m"] + part["x0"] + col * part["step_m"]
                        y = grid["origin_utm_northing_m"] + part["y0"] + row * part["step_m"]
                        expected = plane(*wgs84_to_utm(*utm_to_wgs84(x, y, zone=zone), zone=30))
                        self.assertAlmostEqual(drawn[row, col], expected, delta=0.11)

    def test_reprojected_nodes_match_the_exact_conversion(self):
        xs, ys = 630000 + np.arange(0, 24001, 370.0), 4700000 + np.arange(0, 24001, 410.0)
        east, north = reproject_axes(xs, ys, "EPSG:25829", TERRAIN_CRS)
        for i, j in ((0, 0), (17, 23), (40, 51), (len(ys) - 1, len(xs) - 1)):
            exact = wgs84_to_utm(*utm_to_wgs84(xs[j], ys[i], zone=29), zone=30)
            np.testing.assert_allclose((east[i, j], north[i, j]), exact, atol=0.05)

    def test_an_error_reply_is_never_kept_as_a_file(self):
        good = {".asc": (self.directory / "x-near.asc").read_bytes(), ".jpg": JPEG}
        short = b"ncols 2\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 5\n1 2 3\n"
        for suffix, bad in ((".asc", b"<ExceptionReport>busy</ExceptionReport>"), (".asc", short), (".jpg", b"<ServiceException/>")):
            path = self.directory / f"new{suffix}"
            with self.subTest(suffix=suffix, bad=bad):
                path.unlink(missing_ok=True)
                with mock.patch("pandion.landscape._get", return_value=bad), self.assertRaisesRegex(RuntimeError, "no usable file"):
                    _fetch("url", path)
                self.assertEqual(list(self.directory.glob(f"new{suffix}*")), [])
                # A bad file left by an earlier version is replaced; a good one is kept without a request.
                path.write_bytes(bad)
                with mock.patch("pandion.landscape._get", return_value=good[suffix]) as get, redirect_stdout(StringIO()):
                    _fetch("url", path)
                    _fetch("url", path)
                self.assertEqual((get.call_count, path.read_bytes()), (1, good[suffix]))

    def test_changed_files_are_rejected(self):
        (self.directory / "x-near.jpg").write_bytes(JPEG + b"x")
        with self.assertRaisesRegex(ValueError, "does not match"):
            landscape_payload(self.directory, self.manifest)

    def test_only_the_same_grid_receives_the_landscape(self):
        page = build_viewer_html([replay(), replay(scenario_id="elsewhere", origin_m=[300100, 4600000])], landscape_dirs=[self.directory])
        replays = json.loads(re.search(r"const REPLAYS = (.*?); const IMAGERY", page, re.S)[1])
        self.assertTrue(replays[0]["display_landscape_id"].startswith("x:"))
        self.assertNotIn("display_landscape_id", replays[1])
        self.assertEqual(replays[0]["elevation_m"], [[500.0] * 5 for _ in range(5)])
        self.assertIn("const LANDSCAPE = {};", build_viewer_html([replay()]))

    def test_surroundings_come_after_the_replays_and_the_code(self):
        page = build_viewer_html([replay()], landscape_dirs=[self.directory])
        last = page.rindex("<script>PandionSurroundings(")
        data = json.loads(page[last + len("<script>PandionSurroundings("):page.index(");</script>", last)])
        self.assertEqual(data[next(iter(data))], landscape_payload(self.directory, self.manifest))
        # Everything the page needs to be used comes first.
        for needed in ("const REPLAYS = ", "const LANDSCAPE = {};", "window.PandionViewer = ", "window.PandionSurroundings = "):
            self.assertLess(page.index(needed), last, needed)
        self.assertLess(page.index("window.PandionSurroundings = "), page.index("window.PandionViewer = "))
        self.assertNotIn(data[next(iter(data))]["near"]["photo"], page[:last])
        plain = build_viewer_html([replay()])
        self.assertNotIn("window.PandionSurroundings = ", plain)
        self.assertIn("</script>\n</body>", plain)


if __name__ == "__main__":
    unittest.main()
