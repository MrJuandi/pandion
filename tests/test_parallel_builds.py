"""Base scenarios built in several processes: the same family, the same order and the same first error."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from pandion import geographic_family
from pandion.cems_catalog import ACTIVATIONS, build_cems_scenario, raw_package_name

AREAS = ("EMSR578", "EMSR590", "EMSR592", "EMSR600")


def _package(path: Path, activation_id: str) -> None:
    """A small invented package inside the registered bounds of an activation."""
    west, south, east, north = ACTIVATIONS[activation_id]["aoi_bounds_wgs84"]
    x, y = (west + east) / 2, (south + north) / 2

    def layer(half: float, east_of_centre: float = 0.0, **properties) -> str:
        cx = x + east_of_centre
        ring = [[cx - half, y - half], [cx + half, y - half], [cx + half, y + half], [cx - half, y + half], [cx - half, y - half]]
        return json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": properties, "geometry": {"type": "Polygon", "coordinates": [ring]}}]})

    with ZipFile(path, "w") as archive:
        archive.writestr("areaOfInterestA.json", layer(0.03))
        archive.writestr("naturalLandUseA.json", layer(0.03, info="324-Transitional woodland-shrub"))
        archive.writestr("observedEventA.json", layer(0.005))
        archive.writestr("hydrographyA.json", layer(0.008, east_of_centre=0.018, obj_type="BH080-Lake"))  # to scoop from


def _build_registered(activation_id, zip_path, *arguments):
    """``build_cems_scenario`` in a process that accepts the invented package it is given."""
    with patch.dict(ACTIVATIONS[activation_id]["products"]["del"], sha256=sha256(Path(zip_path).read_bytes()).hexdigest()):
        return build_cems_scenario(activation_id, zip_path, *arguments)


class ParallelBuildTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.paths = {key: self.root / raw_package_name(key) for key in AREAS}
        for key, path in self.paths.items():
            _package(path, key)

    def register(self):
        """Accept the invented packages in this process; workers import the real catalogue."""
        for key, path in self.paths.items():
            patcher = patch.dict(ACTIVATIONS[key]["products"]["del"], sha256=sha256(path.read_bytes()).hexdigest())
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_cli(self, output: Path, workers: int) -> str:
        argv = ["geographic_family", "--raw-dir", str(self.root), "--output-dir", str(output), "--workers", str(workers),
                "--num-dev", "1", "--num-val", "1", "--num-res", "2"]
        errors = StringIO()
        with patch.object(sys, "argv", argv), redirect_stderr(errors), redirect_stdout(StringIO()):
            try:
                geographic_family.main()
            except SystemExit:
                return errors.getvalue()
        return ""

    def test_processes_write_the_same_files(self):
        self.register()
        written = {}
        with patch.object(geographic_family, "build_cems_scenario", _build_registered):
            for workers in (1, 3):
                output = self.root / f"family{workers}"
                self.assertEqual(self.run_cli(output, workers), "")
                written[workers] = {str(path.relative_to(output)): path.read_bytes()
                                    for path in output.rglob("*") if path.is_file()}
        self.assertEqual(len(written[1]), 5)  # the manifest and one case per area
        self.assertEqual(written[1], written[3])

    def test_first_error_is_that_of_the_first_area(self):
        # Spawned workers check the registered hashes, so they get packages that the real catalogue refuses:
        # every area fails, and the error reported must be that of the first, as with one process.
        errors = []
        for workers in (1, 3):
            with self.assertRaises(ValueError) as caught:
                geographic_family._build_bases(self.paths, self.root, workers)
            errors.append(str(caught.exception))
        self.assertIn(raw_package_name(AREAS[0]), errors[0])
        self.assertEqual(errors[0], errors[1])

    def test_first_error_writes_no_family(self):
        messages = [self.run_cli(self.root / f"out{workers}", workers) for workers in (1, 2)]
        self.assertIn("differs from registered hash", messages[1])
        self.assertEqual(messages[0].replace("out1", "out"), messages[1].replace("out2", "out"))
        self.assertFalse((self.root / "out1").exists() or (self.root / "out2").exists())

    def test_workers_must_be_positive(self):
        self.assertIn("--workers must be positive", self.run_cli(self.root / "out", 0))


if __name__ == "__main__":
    unittest.main()
