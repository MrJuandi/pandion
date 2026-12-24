"""Exercise the release packager with local fake evaluation inputs."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile


PACKAGE = Path(__file__).resolve().parents[1] / "experiments" / "headline-d107" / "package.py"
FAMILY = "geographic-multi-ignition-family-d73-20261006"


class HeadlinePackageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.runs = self.root / "fake-runs"
        self.release = self.root / "experiments" / "headline-d107"
        self.release.mkdir(parents=True)
        self.script = self.release / PACKAGE.name
        shutil.copyfile(PACKAGE, self.script)
        (self.root / "LICENSE").write_text("Test licence\n", encoding="utf-8")
        (self.release / "MODEL_CARD.md").write_text("Test card\n", encoding="utf-8")
        self.output = self.root / "release.zip"
        self.write_input("model/report.json", "{}\n")
        self.write_input("model/weights.pt", b"checkpoint")
        manifest = {"source_kind": "synthetic_fixture", "scenarios": {}}
        for split in ("development", "validation", "reserved"):
            scenario = {
                "scenario_id": f"test-{split}",
                "activation_id": f"incident-{split}",
                "split": split,
                "source_kind": "synthetic_fixture",
                "provenance": {"source_zip_sha256": None},
            }
            canonical = json.dumps(scenario, sort_keys=True, separators=(",", ":")).encode()
            scenario["scenario_hash"] = sha256(canonical).hexdigest()
            manifest["scenarios"][split] = [{
                "scenario_id": scenario["scenario_id"],
                "activation_id": scenario["activation_id"],
                "hash": scenario["scenario_hash"],
                "source_kind": scenario["source_kind"],
                "source_zip_sha256": None,
            }]
            self.write_input(f"{FAMILY}/{split}/case.json", json.dumps(scenario, indent=2))
        self.write_input(f"{FAMILY}/manifest.json", json.dumps(manifest))
        self.write_checksums()

    def write_input(self, name, data):
        path = self.runs / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data.encode() if isinstance(data, str) else data)
        return path

    def write_checksums(self):
        names = ["model/weights.pt", "model/report.json", f"{FAMILY}/manifest.json"]
        lines = [f"{sha256((self.runs / name).read_bytes()).hexdigest()}  {name}\n" for name in names]
        (self.release / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")

    def run_package(self, output=None):
        return subprocess.run(
            [sys.executable, str(self.script), "--runs", str(self.runs), "--output", str(output or self.output)],
            capture_output=True, text=True, check=False,
        )

    def assert_rejected(self, message):
        result = self.run_package()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(message, result.stderr)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob("*.zip.tmp")), [])

    def test_good_package(self):
        result = self.run_package()
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = {
            "LICENSE": self.root / "LICENSE",
            "MODEL_CARD.md": self.release / "MODEL_CARD.md",
            "SHA256SUMS": self.release / "SHA256SUMS",
            **{name: self.runs / name for name in (
                "model/report.json", "model/weights.pt", f"{FAMILY}/manifest.json",
                f"{FAMILY}/development/case.json", f"{FAMILY}/validation/case.json",
            )},
        }
        with ZipFile(self.output) as archive:
            self.assertEqual(archive.namelist(), sorted(expected))
            for entry in archive.infolist():
                self.assertEqual(archive.read(entry), expected[entry.filename].read_bytes())
                self.assertEqual(entry.date_time, (1980, 1, 1, 0, 0, 0))
                self.assertEqual(entry.external_attr >> 16, stat.S_IFREG | 0o644)
        data = self.output.read_bytes()
        self.assertEqual(result.stdout.strip(), f"{len(expected)} files, {len(data)} bytes, SHA-256 {sha256(data).hexdigest()}")

    def test_same_bytes_twice(self):
        first = self.run_package()
        self.assertEqual(first.returncode, 0, first.stderr)
        weights = self.runs / "model" / "weights.pt"
        weights.chmod(0o600)
        os.utime(weights, (1000000000, 1000000000))
        second = self.root / "second.zip"
        result = self.run_package(second)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.output.read_bytes(), second.read_bytes())

    def test_missing_file(self):
        (self.runs / "model" / "weights.pt").unlink()
        self.assert_rejected("Missing evaluation input: model/weights.pt")

    def test_altered_file(self):
        self.write_input("model/weights.pt", b"changed")
        self.assert_rejected("SHA-256 mismatch: model/weights.pt")

    def test_missing_scenario(self):
        (self.runs / FAMILY / "validation" / "case.json").unlink()
        self.assert_rejected("test-validation")

    def test_altered_scenario(self):
        path = self.runs / FAMILY / "development" / "case.json"
        scenario = json.loads(path.read_bytes())
        scenario["new_field"] = True
        path.write_text(json.dumps(scenario), encoding="utf-8")
        self.assert_rejected("Scenario embedded or manifest hash mismatch")

    def test_home_path_refused(self):
        home_path = "/" + "home" + "/fake-user"
        self.write_input("model/report.json", json.dumps({"folder": home_path}))
        self.write_checksums()
        self.assert_rejected("Absolute home path in model/report.json")

    def test_existing_output_kept(self):
        self.output.write_bytes(b"keep this")
        result = self.run_package()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Output already exists", result.stderr)
        self.assertEqual(self.output.read_bytes(), b"keep this")

    def test_reserved_scenarios_excluded_even_when_present(self):
        result = self.run_package()
        self.assertEqual(result.returncode, 0, result.stderr)
        with ZipFile(self.output) as archive:
            self.assertFalse(any("reserved" in Path(name).parts for name in archive.namelist()))

    def test_reserved_scenarios_are_not_required(self):
        shutil.rmtree(self.runs / FAMILY / "reserved")
        result = self.run_package()
        self.assertEqual(result.returncode, 0, result.stderr)
