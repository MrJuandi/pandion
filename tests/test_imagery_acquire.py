"""Offline tests for Sentinel-2 imagery selection, compositing and loading."""

from contextlib import redirect_stdout
from hashlib import sha256
from http.client import IncompleteRead
from importlib.util import find_spec
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import numpy as np

from pandion import imagery_acquire
from pandion.imagery_acquire import (
    SCHEMA_VERSION,
    acquire_imagery,
    best_available_pixel,
    buffer_pixels,
    cems_code,
    downsample_imagery,
    family_grid,
    match_to_reference,
    load_activation_image,
    north_up_to_grid,
    obscured_mask,
    obscured_fraction,
    rank_scenes,
    search_window,
    target_grid,
    with_margin,
)


def scenario(activation="EMSR578", rows=2, cols=3, x0=1000.0, y0=2000.0):
    return {"activation_id": activation, "scenario_id": f"{activation}-x",
            "crs": {"code": "EPSG:25831", "utm_zone": 31},
            "grid": {"rows": rows, "cols": cols, "cell_size_m": 100.0,
                     "origin_utm_easting_m": x0, "origin_utm_northing_m": y0}}


def item(item_id, date, cloud=10.0):
    return {"id": item_id, "properties": {"datetime": date, "eo:cloud_cover": cloud}}


class ImageryAcquireTests(unittest.TestCase):
    def test_cems_code_strips_aoi_suffix(self):
        self.assertEqual(cems_code("EMSR602_AOI02"), "EMSR602")
        self.assertEqual(cems_code("EMSR578"), "EMSR578")

    def test_search_window_ends_margin_before_activation(self):
        start, end = search_window("2022-06-16T13:04:00", 14, 75)
        self.assertEqual(end.isoformat(), "2022-06-02T13:04:00+00:00")
        self.assertEqual((end - start).days, 75)
        with self.assertRaises(ValueError):
            search_window("2022-06-16T13:04:00", -1, 75)

    def test_target_grid_is_north_up_and_covers_cells(self):
        grid = target_grid(40, 30, 100.0, 5000.0, 7000.0, 8)
        self.assertEqual((grid["height"], grid["width"]), (320, 240))
        self.assertEqual(grid["pixel_size_m"], 12.5)
        self.assertEqual(grid["transform"], [12.5, 0.0, 5000.0, 0.0, -12.5, 11000.0])

    def test_obscured_fraction_counts_cloud_shadow_cirrus_and_nodata(self):
        scl = np.array([[4, 5, 3, 8], [9, 10, 0, 7]])
        self.assertAlmostEqual(obscured_fraction(scl), 5 / 8)

    def test_obscured_mask_buffers_cloud_edges(self):
        scl = np.full((5, 5), 4)
        scl[2, 2] = 9
        self.assertEqual(obscured_mask(scl).sum(), 1)
        buffered = obscured_mask(scl, 1)
        self.assertEqual(buffered.sum(), 9)
        self.assertTrue(buffered[1:4, 1:4].all())
        self.assertEqual(buffer_pixels(12.5), 8)
        self.assertEqual(buffer_pixels(100.0), 1)

    def test_margin_grid_keeps_the_crop_pixels_in_place(self):
        grid = target_grid(2, 3, 100.0, 1000.0, 2000.0, 8)
        wide = with_margin(grid, 8)
        self.assertEqual((wide["width"], wide["height"]), (24 + 16, 16 + 16))
        self.assertEqual(wide["transform"], [12.5, 0.0, 900.0, 0.0, -12.5, 2300.0])

    def test_cloud_outside_the_crop_hides_its_edge(self):
        """DATA-02: ranking and compositing must buffer before cutting to the crop."""
        west = 1000.0
        scenes = [{**item(name, date), "assets": {"visual": {"href": f"{name}/visual"}, "scl": {"href": f"{name}/scl"}}}
                  for name, date in (("filler", "2022-04-01T10:00:00Z"), ("edge", "2022-05-01T10:00:00Z"))]

        def read(href, crs, grid, resampling):
            shape = (grid["height"], grid["width"])
            name, layer = href.split("/")
            if layer == "visual":
                return np.full((3, *shape), 50 if name == "filler" else 200, dtype=np.uint8)
            xs = grid["transform"][2] + (np.arange(grid["width"]) + .5) * grid["pixel_size_m"]
            # "edge" has a cloud touching the crop from outside; "filler" has one over the east.
            hidden = xs < west if name == "edge" else xs > west + 300
            return np.where(hidden, 9, 4)[None].repeat(shape[0], axis=0)[None]

        def service(url, payload=None):
            return {"features": scenes} if payload else {"activationTime": "2022-06-16T13:04:00"}

        with tempfile.TemporaryDirectory() as tmp:
            family = Path(tmp) / "family"
            (family / "development").mkdir(parents=True)
            case = scenario(rows=4, cols=4, x0=west, y0=2000.0)
            (family / "development" / "a.json").write_text(json.dumps(case))
            with patch.object(imagery_acquire, "_read_aligned", read), patch.object(imagery_acquire, "_http_json", service), \
                    redirect_stdout(StringIO()):
                source = acquire_imagery(family, Path(tmp) / "out")["EMSR578"]
            image = load_activation_image(Path(tmp) / "out", case)[..., 0]
        self.assertEqual([(s["id"], s["crop_obscured_fraction"]) for s in source["candidates_screened"]],
                         [("edge", 0.25), ("filler", 0.5)])
        self.assertTrue((image[:, :8] == 50).all())
        self.assertTrue((image[:, 8:] == 200).all())

    def test_rank_scenes_uses_crop_screening_not_tile_cloud(self):
        cloudy_tile = item("a", "2022-05-01T10:00:00Z", cloud=80.0)
        clear_tile = item("b", "2022-05-06T10:00:00Z", cloud=5.0)
        crops = {"a": np.full((4, 4), 4), "b": np.full((4, 4), 9)}
        ranked = rank_scenes([clear_tile, cloudy_tile], lambda it: crops[it["id"]])
        self.assertEqual([it["id"] for it, _ in ranked], ["a", "b"])
        self.assertEqual([f for _, f in ranked], [0.0, 1.0])

    def test_rank_scenes_prefers_newest_on_ties(self):
        old, new = item("old", "2022-04-01T10:00:00Z"), item("new", "2022-05-01T10:00:00Z")
        ranked = rank_scenes([old, new], lambda it: np.full((2, 2), 4))
        self.assertEqual(ranked[0][0]["id"], "new")

    def test_rank_scenes_reads_several_at_once_and_keeps_the_order(self):
        lock, running, most = threading.Lock(), [0], [0]
        together = threading.Barrier(imagery_acquire.SCREENING_WORKERS)
        items = [item(f"S{i:02d}", f"2022-05-{1 + i:02d}T10:00:00Z") for i in range(24)]

        def reader(scene):
            with lock:
                running[0] += 1
                most[0] = max(most[0], running[0])
            together.wait(timeout=10)  # passes only if as many reads as workers run at once
            time.sleep(0.001 * (int(scene["id"][1:]) % 3))
            with lock:
                running[0] -= 1
            cloud = np.full((4, 4), 4)  # 4 is vegetation, 9 is cloud
            cloud.flat[:int(scene["id"][1:]) % 4] = 9
            return cloud

        ranked = rank_scenes(items, reader)
        expected = sorted(items, key=lambda s: ((int(s["id"][1:]) % 4) / 16, -int(s["id"][1:])))
        self.assertEqual([scene["id"] for scene, _ in ranked], [scene["id"] for scene in expected])
        self.assertEqual(most[0], imagery_acquire.SCREENING_WORKERS)

    def test_rank_scenes_raises_the_error_of_the_first_failed_scene_and_stops(self):
        items = [item(f"S{i:02d}", f"2022-05-{1 + i % 28:02d}T10:00:00Z") for i in range(64)]
        read = []

        def reader(scene):
            number = int(scene["id"][1:])
            read.append(number)
            time.sleep(0.2 if number == 2 else 0.01)  # scene 5 fails before scene 2 does
            if number in (2, 5):
                raise OSError(f"scene {number} is not there")
            return np.zeros((4, 4))

        with self.assertRaisesRegex(OSError, "scene 2 "):
            rank_scenes(items, reader)
        self.assertEqual(threading.active_count(), 1)

    def test_http_json_asks_again_only_after_a_temporary_failure(self):
        def answer(*failures):
            replies = [*failures, BytesIO(b'{"a": 1}')]

            def urlopen(*_args, **_kwargs):
                reply = replies.pop(0)
                if isinstance(reply, Exception):
                    raise reply
                return reply
            return urlopen, replies

        def refusal(code):
            return HTTPError("http://x", code, "no", {}, None)

        for failure in (refusal(503), refusal(429), URLError("reset"), IncompleteRead(b"{"), TimeoutError()):
            urlopen, _ = answer(failure, failure)
            with patch.object(imagery_acquire, "urlopen", urlopen), patch.object(imagery_acquire.time, "sleep") as sleep:
                self.assertEqual(imagery_acquire._http_json("http://x"), {"a": 1})
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2])
        for reply in (refusal(404), refusal(403), BytesIO(b"<html>"), BytesIO(b"[]")):
            urlopen, left = answer(reply)
            with patch.object(imagery_acquire, "urlopen", urlopen), patch.object(imagery_acquire.time, "sleep") as sleep:
                with self.assertRaisesRegex(ValueError, "http://x: "):
                    imagery_acquire._http_json("http://x")
            sleep.assert_not_called()
            self.assertEqual(len(left), 1)
        urlopen, left = answer(*[refusal(503)] * 9)
        with patch.object(imagery_acquire, "urlopen", urlopen), patch.object(imagery_acquire.time, "sleep"):
            with self.assertRaisesRegex(ValueError, "503"):
                imagery_acquire._http_json("http://x")
        self.assertEqual(len(left), 10 - 5)

    def test_a_broken_read_is_repeated_and_an_answered_one_is_not(self):
        def read(*failures):
            replies = [*failures, "pixels"]
            vrt = MagicMock()
            vrt.WarpedVRT.return_value.__enter__.return_value.read.side_effect = replies
            names = {"rasterio": MagicMock(), "rasterio.enums": MagicMock(), "rasterio.transform": MagicMock(),
                     "rasterio.vrt": vrt}
            grid = target_grid(2, 2, 100.0, 0.0, 0.0, 1)
            used = vrt.WarpedVRT.return_value.__enter__.return_value.read
            with patch.dict(sys.modules, names), patch.object(imagery_acquire.time, "sleep") as sleep:
                try:
                    result = imagery_acquire._read_aligned("x", "EPSG:25831", grid, "nearest")
                except OSError as exc:
                    result = str(exc)
            # NON_CACHED, on every attempt but the first: without it GDAL gives the cached short reply again.
            drops = ["CPL_VSIL_CURL_NON_CACHED" in call.kwargs for call in names["rasterio"].Env.call_args_list]
            self.assertEqual(drops, [False] + [True] * (len(drops) - 1))
            return result, used.call_count, [call.args[0] for call in sleep.call_args_list]

        cut = OSError("Read failed")
        self.assertEqual(read(cut, cut), ("pixels", 3, [1, 2]))
        self.assertEqual(read(*[cut] * 9), ("Read failed", 5, [1, 2, 4, 8]))
        for message in ("HTTP response code: 404", "HTTP response code: 503"):
            self.assertEqual(read(OSError(message)), (message, 1, []))

    @unittest.skipUnless(find_spec("rasterio"), "needs the terrain extra")
    def test_gdal_options_hold_in_the_threads_that_read_and_only_there(self):
        import rasterio
        from rasterio._env import get_gdal_config

        names = ("GDAL_DISABLE_READDIR_ON_OPEN", "GDAL_HTTP_MAX_RETRY", "GDAL_HTTP_RETRY_DELAY", "GDAL_HTTP_RETRY_CODES",
                 "CPL_VSIL_CURL_NON_CACHED", "GDAL_HTTP_TIMEOUT")
        seen = []

        def opened(_href):
            seen.append((threading.current_thread() is threading.main_thread(), [str(get_gdal_config(n)) for n in names]))
            raise OSError("HTTP response code: 404")

        grid = target_grid(2, 2, 100.0, 0.0, 0.0, 1)
        items = [item("S", "2022-05-01T10:00:00Z")]
        items[0]["assets"] = {"scl": {"href": "nowhere"}}
        before = dict(os.environ)
        with patch.object(rasterio, "open", opened), self.assertRaisesRegex(OSError, "404"):
            rank_scenes(items, lambda it: imagery_acquire._read_scl(it, "EPSG:25831", grid, 0))
        self.assertEqual(seen, [(False, ["EMPTY_DIR", "4", "1", "429,500,502,503,504", "None", "60"])])
        self.assertEqual(dict(os.environ), before)
        self.assertIsNone(get_gdal_config("GDAL_DISABLE_READDIR_ON_OPEN"))

    def test_best_available_pixel_fills_in_priority_order(self):
        first = np.full((2, 2, 3), 10, dtype=np.uint8)
        second = np.full((2, 2, 3), 20, dtype=np.uint8)
        clear_first = np.array([[True, False], [True, True]])
        clear_second = np.array([[True, True], [False, True]])
        composite, shares, unfilled = best_available_pixel([(first, clear_first), (second, clear_second)])
        self.assertEqual(composite[0, 1, 0], 20)
        self.assertTrue((composite[[0, 1, 1], [0, 0, 1], 0] == 10).all())
        self.assertEqual(shares, [0.75, 0.25])
        self.assertEqual(unfilled, 0.0)

    def test_best_available_pixel_reports_unfilled(self):
        image = np.ones((2, 2, 3), dtype=np.uint8)
        _, _, unfilled = best_available_pixel([(image, np.array([[True, False], [False, False]]))])
        self.assertEqual(unfilled, 0.75)

    def test_match_to_reference_aligns_shared_statistics(self):
        rng = np.random.default_rng(0)
        reference = rng.integers(50, 150, size=(40, 40, 3)).astype(np.uint8)
        hazy = np.clip(reference.astype(int) * 0.5 + 100, 0, 255).astype(np.uint8)
        clear = np.ones((40, 40), dtype=bool)
        matched = match_to_reference(hazy, clear, reference, clear)
        self.assertLess(np.abs(matched.astype(int) - reference.astype(int)).mean(), 1.5)
        small = np.zeros((40, 40), dtype=bool)
        np.testing.assert_array_equal(match_to_reference(hazy, small, reference, small), hazy)

    def test_family_grid_rejects_disagreeing_variants(self):
        self.assertEqual(family_grid([scenario(), scenario()])[:2], (2, 3))
        with self.assertRaises(ValueError):
            family_grid([scenario(), scenario(x0=1500.0)])

    def test_activation_filter_rejects_incidents_absent_from_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            family = Path(tmp) / "family"
            (family / "development").mkdir(parents=True)
            (family / "development" / "a.json").write_text(json.dumps(scenario()))
            with self.assertRaisesRegex(ValueError, "EMSR999"):
                acquire_imagery(family, Path(tmp) / "out", activations=["EMSR578", "EMSR999"])

    def test_north_up_to_grid_puts_south_in_row_zero(self):
        north_up = np.zeros((2, 1, 3), dtype=np.uint8)
        north_up[0] = 255  # northern row
        grid = north_up_to_grid(north_up)
        self.assertEqual(grid[1, 0, 0], 255)
        self.assertEqual(grid[0, 0, 0], 0)

    def _write_imagery(self, directory: Path, image: np.ndarray, *, px=2, grid_of=None):
        grid_of = grid_of or scenario()
        np.save(directory / "emsr578.npy", image)
        g = grid_of["grid"]
        manifest = {"schema_version": SCHEMA_VERSION, "activations": {"EMSR578": {
            "crs": "EPSG:25831", "px_per_cell": px, "array": "emsr578.npy",
            "array_sha256": sha256((directory / "emsr578.npy").read_bytes()).hexdigest(),
            "grid": {"rows": g["rows"], "cols": g["cols"], "cell_size_m": g["cell_size_m"],
                     "origin_utm_easting_m": g["origin_utm_easting_m"],
                     "origin_utm_northing_m": g["origin_utm_northing_m"]}}}}
        (directory / "sources.json").write_text(json.dumps(manifest))

    def test_load_activation_image_validates_grid_hash_and_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
            self._write_imagery(directory, image)
            np.testing.assert_array_equal(load_activation_image(directory, scenario()), image)
            with self.assertRaises(ValueError):
                load_activation_image(directory, scenario(x0=1100.0))
            with self.assertRaises(KeyError):
                load_activation_image(directory, scenario(activation="EMSR590"))
            np.save(directory / "emsr578.npy", image[::-1])
            with self.assertRaises(ValueError):
                load_activation_image(directory, scenario())

    def test_downsample_checks_every_source_before_writing(self):
        image = np.zeros((4, 6, 3), dtype=np.uint8)
        for error in ("hash", "shape", "dtype"):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as tmp:
                src, dst = Path(tmp) / "src", Path(tmp) / "dst"
                src.mkdir()
                self._write_imagery(src, image)
                manifest_path = src / "sources.json"
                manifest = json.loads(manifest_path.read_text())
                first = manifest["activations"]["EMSR578"]
                first.update(pixel_size_m=50, array_shape=list(image.shape), array_dtype="uint8")
                second_path = src / "emsr590.npy"
                np.save(second_path, image + 1)
                second = {**first, "array": second_path.name}
                if error != "hash":
                    second["array_sha256"] = sha256(second_path.read_bytes()).hexdigest()
                    second.update({"array_shape": [4, 4, 3]} if error == "shape" else {"array_dtype": "int8"})
                manifest["activations"]["EMSR590"] = second
                manifest_path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, error):
                    downsample_imagery(src, dst)
                self.assertEqual(list(dst.glob("*")), [])

    def test_cli_help_explains_default_window(self):
        output = StringIO()
        with patch("sys.argv", ["imagery_acquire", "--help"]), redirect_stdout(output):
            with self.assertRaises(SystemExit) as result:
                imagery_acquire.main()
        self.assertEqual(result.exception.code, 0)
        help_text = " ".join(output.getvalue().split())
        self.assertIn("ends 14 days before activation", help_text)
        self.assertIn("75 days (89 to 14 days before activation by default)", help_text)

    def test_downsample_imagery_mean_pools_and_stays_loadable(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src", Path(tmp) / "dst"
            src.mkdir()
            image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
            self._write_imagery(src, image)
            manifest = json.loads((src / "sources.json").read_text())
            manifest["activations"]["EMSR578"]["pixel_size_m"] = 50.0
            manifest["activations"]["EMSR578"]["transform"] = [50.0, 0.0, 1000.0, 0.0, -50.0, 2200.0]
            (src / "sources.json").write_text(json.dumps(manifest))
            downsample_imagery(src, dst, 2)
            out = json.loads((dst / "sources.json").read_text())["activations"]["EMSR578"]
            # Same extent: the affine scale follows the new pixel size, the corner stays.
            self.assertEqual(out["pixel_size_m"], 100.0)
            self.assertEqual(out["transform"], [100.0, 0.0, 1000.0, 0.0, -100.0, 2200.0])
            self.assertEqual(out["derived_from"]["source_sha256"], manifest["activations"]["EMSR578"]["array_sha256"])
            small = load_activation_image(dst, scenario())
            self.assertEqual(small.shape, (2, 3, 3))
            self.assertEqual(small[0, 0, 0], round(image[:2, :2, 0].mean()))

    def test_load_activation_image_rejects_wrong_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self._write_imagery(directory, np.zeros((3, 6, 3), dtype=np.uint8))
            with self.assertRaises(ValueError):
                load_activation_image(directory, scenario())


if __name__ == "__main__":
    unittest.main()
