"""Offline regression checks for acquisition, artifact validation and interrupted writes."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from http.client import IncompleteRead
from io import BytesIO, StringIO
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from pandion import cems_catalog, experiment_catalog, fold_report, geographic_family, imagery_acquire, landscape, policy_artifact, viewer

GRID = {"rows": 2, "cols": 2, "cell_size_m": 100, "origin_utm_easting_m": 300000, "origin_utm_northing_m": 4600000}
SCENARIO = {"scenario_id": "árbol", "activation_id": "EMSR578", "grid": GRID, "crs": {"code": "EPSG:25831", "utm_zone": 31}}


class InputRobustnessTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(prefix="pandion datos á-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def cli_error(self, main, args, expected):
        err = StringIO()
        with patch("sys.argv", [main.__module__, *map(str, args)]), redirect_stderr(err), redirect_stdout(StringIO()):
            with self.assertRaises(SystemExit) as result:
                main()
        self.assertNotEqual(result.exception.code, 0)
        self.assertIn(expected, err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())

    def test_missing_and_empty_input_directories(self):
        empty, missing, output = (self.root / name for name in ("vacío", "ausente", "salida"))
        empty.mkdir()
        for source in (missing, empty):
            with self.subTest(source=source):
                for main, args in (
                    (cems_catalog.main, ["build", "--directory", source]),
                    (geographic_family.main, ["--raw-dir", source, "--output-dir", output]),
                    (imagery_acquire.main, [source, output]),
                    (experiment_catalog.main, [source, "--output", output]),
                    (fold_report.main, [source, "--output", output]),
                ):
                    self.cli_error(main, args, str(source))
        self.assertFalse(output.exists())

    def test_bad_family_manifest_precedes_scenario_reads(self):
        from pandion import environment_family, ignition_family, terrain_acquire, workspace

        source, output = self.root / "familia", self.root / "salida"
        source.mkdir()
        manifest = source / "manifest.json"
        for content in ('{"counts":', '[]', '{"counts":{"development":1,"total":2},"scenarios":{"development":[{}]}}'):
            manifest.write_text(content)
            with self.subTest(content=content):
                for main, extra in (
                    (environment_family.main, ["--terrain-dir", self.root]),
                    (ignition_family.main, []),
                    (terrain_acquire.main, []),
                    (workspace.main, []),
                ):
                    self.cli_error(main, ["--scenarios-dir", source, "--output-dir", output, *extra], "manifest.json")
        self.assertFalse(output.exists())

    def test_unsafe_corrupt_and_excessively_large_zip_members(self):
        path = self.root / "datos del área.zip"
        registered = cems_catalog.ACTIVATIONS["EMSR578"]["products"]["del"]
        variants = ("../outer", "/absolute", "C:\\absolute", "link", "expansion", "corrupt")
        for variant in variants:
            path.unlink(missing_ok=True)
            with self.subTest(variant=variant):
                if variant == "corrupt":
                    path.write_bytes(b"PK\x03\x04short")
                else:
                    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
                        member = ZipInfo(variant)
                        if variant == "link":
                            member.create_system = 3
                            member.external_attr = (stat.S_IFLNK | 0o777) << 16
                        archive.writestr(member, b"a")
                    if variant == "expansion":
                        # Set the central directory's advertised size without allocating the payload.
                        raw = bytearray(path.read_bytes())
                        start = raw.index(b"PK\x01\x02") + 24
                        raw[start:start + 4] = (257 * 1024**2).to_bytes(4, "little")
                        path.write_bytes(raw)
                with patch.dict(registered, sha256=sha256(path.read_bytes()).hexdigest()):
                    with self.assertRaisesRegex(ValueError, "unsafe|corrupt|expands"):
                        cems_catalog.build_cems_scenario("EMSR578", path)
                    with patch.object(cems_catalog, "urlopen", return_value=BytesIO(path.read_bytes())):
                        with self.assertRaisesRegex(ValueError, "unsafe|corrupt|expands"):
                            cems_catalog.fetch_cems_package("EMSR578", "del", self.root / "fetched.zip")
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_failed_downloads_keep_existing_file(self):
        path = self.root / "mapa.zip"
        path.write_bytes(b"previous")
        error = HTTPError("https://example.invalid", 503, "offline test", {}, None)
        for failure in (error, TimeoutError("timed out"), IncompleteRead(b"short", 10)):
            with self.subTest(failure=failure), patch.object(cems_catalog, "urlopen", side_effect=failure):
                with self.assertRaisesRegex(ValueError, "mapa.zip.*download failed"):
                    cems_catalog.fetch_cems_package("EMSR578", "del", path)
                self.assertEqual(path.read_bytes(), b"previous")
        with patch.object(cems_catalog, "urlopen", return_value=BytesIO(b"short")):
            with self.assertRaisesRegex(ValueError, "mapa.zip.*hash"):
                cems_catalog.fetch_cems_package("EMSR578", "del", path)
        self.assertEqual(path.read_bytes(), b"previous")

    def test_imagery_paths_and_interrupted_downsample(self):
        source, output = self.root / "imágenes", self.root / "salida"
        source.mkdir()
        output.mkdir()
        manifest_path = source / "sources.json"
        details = {"crs": "EPSG:25831", "grid": GRID, "px_per_cell": 2, "pixel_size_m": 50}
        manifest = {"schema_version": imagery_acquire.SCHEMA_VERSION, "activations": {}}
        for activation, name in (("EMSR578", "bosque á.npy"), ("EMSR583", "bosque b.npy")):
            path = source / name
            np.save(path, np.zeros((4, 4, 3), dtype=np.uint8))
            manifest["activations"][activation] = {**details, "array": name, "array_sha256": sha256(path.read_bytes()).hexdigest()}
        manifest_path.write_text(json.dumps(manifest))
        bad = deepcopy(manifest)
        bad["activations"]["EMSR578"]["array"] = "../fuera.npy"
        manifest_path.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, "sources.json.*invalid local filename"):
            imagery_acquire.downsample_imagery(source, output)
        manifest_path.write_text(json.dumps(manifest))
        save = np.save

        def interrupted(path, data):
            if path.name == "bosque b.npy":
                raise KeyboardInterrupt
            save(path, data)

        with patch.object(imagery_acquire.np, "save", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                imagery_acquire.downsample_imagery(source, output)
        self.assertEqual(list(output.iterdir()), [])
        imagery_acquire.downsample_imagery(source, output)
        self.assertEqual(imagery_acquire.load_activation_image(output, SCENARIO).shape, (2, 2, 3))
        self.cli_error(imagery_acquire.main, [source, output, "--downsample", 2], str(output))
        self.assertFalse((self.root / "fuera.npy").exists())

    def test_imagery_timeout_after_first_incident_leaves_no_output(self):
        source, output = self.root / "familia", self.root / "salida"
        split = source / "development"
        split.mkdir(parents=True)
        for index, activation in enumerate(("EMSR578", "EMSR583")):
            (split / f"{index}.json").write_text(json.dumps({**SCENARIO, "activation_id": activation}))
        scene = {"id": "test-á", "properties": {"datetime": "2023-08-01T00:00:00Z"},
                 "assets": {"scl": {"href": "scl"}, "visual": {"href": "visual"}}}

        def raster(asset, crs, grid, method):
            bands = 1 if asset == "scl" else 3
            return np.full((bands, grid["height"], grid["width"]), 4, dtype=np.uint8)

        responses = [BytesIO(b'{"activationTime":"2023-09-01T00:00:00Z"}'), BytesIO(json.dumps({"features": [scene]}).encode()),
                     *[TimeoutError("timed out")] * (imagery_acquire.HTTP_RETRIES + 1)]  # it never answers again
        with patch.object(imagery_acquire, "_read_aligned", side_effect=raster), \
                patch.object(imagery_acquire, "urlopen", side_effect=responses), redirect_stdout(StringIO()), \
                patch.object(imagery_acquire.time, "sleep"):
            self.cli_error(imagery_acquire.main, [source, output], "timed out")
        self.assertFalse(output.exists())

    def test_family_interruption_and_scenario_filename_traversal(self):
        output = self.root / "familia"
        scenarios = {"development": [{"scenario_id": "café uno"}, {"scenario_id": "café dos"}]}
        dump = json.dumps

        def interrupted(value, **kwargs):
            if value.get("scenario_id") == "café dos":
                raise KeyboardInterrupt
            return dump(value, **kwargs)

        with patch.object(geographic_family.json, "dumps", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                geographic_family.write_family(output, {}, scenarios)
        self.assertFalse(output.exists())
        with self.assertRaisesRegex(ValueError, "invalid local filename"):
            geographic_family.write_family(output, {}, {"development": [{"scenario_id": "../../outside"}]})
        self.assertFalse(output.exists())
        self.assertFalse((self.root / "outside.json").exists())
        geographic_family.write_family(output, {}, scenarios)
        self.assertEqual((output / "development" / "café uno.json").read_text(), dump(scenarios["development"][0], indent=2) + "\n")

    def test_nan_wrong_shape_and_partial_jpeg(self):
        from pandion import ignition_family

        invalid = {**SCENARIO, "fuel_grid": [[1, 1], [1, 1]], "water_mask": [[0, 0], [0, 0]], "burn_mask": [[0, float("nan")]]}
        with self.assertRaisesRegex(ValueError, "árbol.*grid"):
            geographic_family.slice_tactical_aoi(invalid)
        with self.assertRaisesRegex(ValueError, "same nonempty shape"):
            ignition_family.ignition_candidates(invalid)
        with self.assertRaisesRegex(ValueError, "same nonempty shape"):
            ignition_family.ignition_candidates({"fuel_grid": [[1, 1], [1, 1]], "burn_mask": [[0, 1]]})
        with self.assertRaisesRegex(ValueError, "invalid imagery grid"):
            imagery_acquire.family_grid([{**SCENARIO, "grid": {**GRID, "cell_size_m": float("nan")}}])
        path = self.root / "corte.asc"
        path.write_text("ncols 2\nnrows 1\nxllcorner 0\nyllcorner 0\ncellsize 5\n1 NaN\n")
        with self.assertRaisesRegex(ValueError, "corte.asc.*non-finite"):
            landscape.read_ascii_grid(path)
        with patch.object(landscape, "urlopen", return_value=BytesIO(b"\xff\xd8truncated")):
            self.cli_error(landscape.main, [self._scenario_file(), "--output", self.root / "paisaje", "--name", "cafe"], "JPEG")
        self.assertEqual([p.name for p in (self.root / "paisaje").iterdir()], ["landscape.request.json"])
        with self.assertRaisesRegex(ValueError, "invalid local filename"):
            landscape.acquire_landscape(SCENARIO, self.root / "paisaje", "../afuera")

    def test_landscape_resumes_only_its_own_download_and_rejects_another_grid(self):
        output, asked = self.root / "paisaje á", []

        def service(url):
            asked.append(url)
            query = parse_qs(urlsplit(url).query)
            if query["REQUEST"][0] == "GetMap":
                return b"\xff\xd8photo\xff\xd9"
            if query["REQUEST"][0] == "GetFeatureInfo":
                return b"FECHA = '2024-06'"
            if fail:
                raise TimeoutError("timed out")
            west, east, south, north = (float(v) for part in query["SUBSET"] for v in part[2:-1].split(","))
            cols, rows = (int(np.ceil((high - low) / 400)) // shrink for low, high in ((west, east), (south, north)))
            body = "\n".join(" ".join(["500"] * cols) for _ in range(rows))
            return f"ncols {cols}\nnrows {rows}\nxllcorner {west}\nyllcorner {south}\ncellsize 400\n{body}\n".encode()

        fail, shrink = True, 1
        with patch.object(landscape, "_get", service):
            with self.assertRaisesRegex(RuntimeError, "x-mdt5.asc.*timed out"):
                landscape.acquire_landscape(SCENARIO, output, "x")
            self.assertFalse((output / "landscape.json").exists())
            other = {**SCENARIO, "grid": {**GRID, "origin_utm_easting_m": 310000}}
            with self.assertRaisesRegex(ValueError, "different grid"):
                landscape.acquire_landscape(other, output, "x")
            fail, shrink = False, 3
            with self.assertRaisesRegex(RuntimeError, "does not cover"):
                landscape.acquire_landscape(SCENARIO, output, "x")
            asked.clear()
            shrink = 1
            manifest = landscape.acquire_landscape(SCENARIO, output, "x")
            self.assertEqual(sum("GetMap" in url for url in asked), 1)  # the first photo is not downloaded twice
            self.assertEqual(sorted(p.name for p in output.iterdir()), sorted([*manifest["files"].values(), "landscape.json"]))
            with self.assertRaisesRegex(ValueError, "different grid"):
                landscape.acquire_landscape(other, output, "x")
            (output / "landscape.json").unlink()
            with self.assertRaisesRegex(ValueError, "unknown origin"):
                landscape.acquire_landscape(other, output, "x")

    def _scenario_file(self):
        path = self.root / "escenario á.json"
        path.write_text(json.dumps(SCENARIO))
        return path

    def test_viewer_fold_and_catalog_reject_invalid_json_before_output(self):
        source, output = self.root / "entrada á.json", self.root / "informe"
        output.write_bytes(b"previous")
        for data in ('{"partial":', '{"value":NaN}', '{"value":1e500}', '[]'):
            source.write_text(data)
            for main in (viewer.main, fold_report.main, experiment_catalog.main):
                with self.subTest(main=main.__module__, data=data):
                    self.cli_error(main, [source, "--output", output], source.name)
                    self.assertEqual(output.read_bytes(), b"previous")

    def test_catalog_and_report_do_not_publish_when_second_write_fails(self):
        output = self.root / "report.json"
        output.write_bytes(b"prior report")
        html = self.root / "existing directory"
        html.mkdir()
        with self.assertRaisesRegex(ValueError, "expected an output file"):
            experiment_catalog.write_catalog({"entries": []}, output, html)
        self.assertEqual(output.read_bytes(), b"prior report")
        checkpoint = self.root / "pesos.pt"
        checkpoint.write_bytes(b"weights")
        sidecar = Path(f"{checkpoint}.artifact.json")
        sidecar.mkdir()
        with self.assertRaisesRegex(ValueError, "expected an output file"):
            policy_artifact.write_report({"recurrent": False}, output, checkpoint)
        self.assertEqual(output.read_bytes(), b"prior report")

    def test_interrupted_report_keeps_the_previous_one(self):
        output = self.root / "informe final.json"
        output.write_bytes(b"prior report")
        write = Path.write_bytes

        def interrupted(path, data):
            write(path, data[:5])
            raise KeyboardInterrupt

        with patch.object(Path, "write_bytes", interrupted), self.assertRaises(KeyboardInterrupt):
            policy_artifact.write_report({"seed": 1}, output)
        self.assertEqual(output.read_bytes(), b"prior report")
        self.assertEqual(list(self.root.iterdir()), [output])

    def test_catalog_records_an_unreadable_file_and_exits_with_an_error(self):
        source, output = self.root / "runs á", self.root / "catalog.json"
        source.mkdir()
        (source / "good.json").write_text('{"schema_version": "nightjar-static-replay-0.1", "policy": "rule"}')
        (source / "list.json").write_text("[1, 2]")
        (source / "cut.json").write_text('{"schema_version":')
        (source / "nan.json").write_text('{"schema_version": "nightjar-static-replay-0.1", "policy": NaN}')
        self.cli_error(experiment_catalog.main, [source, "--output", output], "cut.json")
        catalog = json.loads(output.read_text())
        self.assertEqual([Path(e["path"]).name for e in catalog["entries"]], ["good.json"])
        self.assertEqual([Path(e["path"]).name for e in catalog["errors"]], ["cut.json", "nan.json"])

    def test_catalog_restores_companion_if_primary_rename_is_interrupted(self):
        output, html = self.root / "report.json", self.root / "report.html"
        output.write_bytes(b"prior report")
        html.write_bytes(b"prior page")
        replace = Path.replace

        def interrupted(path, target):
            if target.name == output.name:
                raise KeyboardInterrupt
            return replace(path, target)

        with patch.object(Path, "replace", interrupted), self.assertRaises(KeyboardInterrupt):
            experiment_catalog.write_catalog({"entries": []}, output, html)
        self.assertEqual(output.read_bytes(), b"prior report")
        self.assertEqual(html.read_bytes(), b"prior page")

    def test_duplicate_fold_seed_cannot_silently_change_the_mean(self):
        def report(seed, area):
            rows = [{"scenario_id": "árbol", "policy_ha": area, "heuristic_ha": 5,
                     "containment_heuristic_ha": 5, "no_intervention_ha": 10}]
            return {"_path": f"informe {seed}", "holdout_activation": "EMSR578", "seed": seed, "recurrent": False,
                    "holdout": {"rows": rows}}

        first, second = report(1, 3), report(2, 5)
        self.assertEqual(fold_report.summarise([first, second], resamples=4)["pooled"]["policy_mean_ha"], 4)
        with self.assertRaisesRegex(ValueError, "duplicate report for fold EMSR578 seed 1"):
            fold_report.summarise([first, second, first], resamples=4)

    def test_workspace_failed_viewer_does_not_publish_manifest(self):
        from pandion import workspace

        source, output = self.root / "familia", self.root / "salida"
        source.mkdir()
        (source / "manifest.json").write_text("{}")
        case = {**SCENARIO, "scenario_hash": "fake"}
        with patch.object(workspace, "load_geographic_split", side_effect=lambda split, *a, **k: [case] if split == "development" else []), \
                patch.object(workspace, "static_map", return_value={"policy": "display"}), \
                patch.object(workspace, "decorate", return_value={"horizon_s": 0}), \
                patch.object(workspace, "write_viewer_html", side_effect=KeyboardInterrupt), redirect_stdout(StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                workspace.build_workspace(source, output, episodes=0)
        self.assertFalse(output.exists())

    def test_policy_rejects_bad_sidecar_before_loading_weights(self):
        checkpoint, report = self.root / "pesos.pt", self.root / "informe.json"
        checkpoint.write_bytes(b"weights")
        policy_artifact.write_report({"recurrent": False}, report, checkpoint)
        sidecar = Path(f"{checkpoint}.artifact.json")
        verified = json.loads(report.read_text())
        self.assertTrue(policy_artifact.verify_binding(checkpoint, report, verified))
        sidecar.write_text("[]")
        with self.assertRaisesRegex(ValueError, "pesos.pt.artifact.json.*object"):
            policy_artifact.verify_binding(checkpoint, report, verified)

    def test_json_numbers_must_be_finite(self):
        path = self.root / "datos.json"
        for number in ("NaN", "-Infinity", "1e500"):
            path.write_text(f'{{"value": {number}}}')
            with self.subTest(number=number), self.assertRaisesRegex(ValueError, "datos.json.*non-finite"):
                policy_artifact.read_json_object(path)

    def test_terrain_service_error_names_the_file_and_leaves_no_output(self):
        from subprocess import CalledProcessError
        from pandion import terrain_acquire

        source, output = self.root / "familia", self.root / "terreno"
        source.mkdir()
        error = CalledProcessError(22, ["curl"], stderr="curl: (22) error: 503")
        with patch.object(terrain_acquire, "load_geographic_split", side_effect=lambda split, _: [SCENARIO] if split == "development" else []), \
                patch.object(terrain_acquire.subprocess, "run", side_effect=error):
            self.cli_error(terrain_acquire.main, ["--scenarios-dir", source, "--output-dir", output], "emsr578-native.asc: download failed: curl: (22)")
        self.assertEqual(list(self.root.iterdir()), [source])
