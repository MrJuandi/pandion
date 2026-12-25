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
HOME_PATH = "/home/fake-user/inputs"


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

    def write_checksums(self, *extra_names):
        names = ["model/weights.pt", "model/report.json", f"{FAMILY}/manifest.json", *extra_names]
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
            "SHA256SUMS.original": self.release / "SHA256SUMS",
            **{name: self.runs / name for name in (
                "model/report.json", "model/weights.pt", f"{FAMILY}/manifest.json",
                f"{FAMILY}/development/case.json", f"{FAMILY}/validation/case.json",
            )},
        }
        with ZipFile(self.output) as archive:
            self.assertEqual(archive.namelist(), sorted(expected))
            self.assertNotIn("CLEANED.txt", archive.namelist())
            for entry in archive.infolist():
                self.assertEqual(archive.read(entry), expected[entry.filename].read_bytes())
                self.assertEqual(entry.date_time, (1980, 1, 1, 0, 0, 0))
                self.assertEqual(entry.external_attr >> 16, stat.S_IFREG | 0o644)
        data = self.output.read_bytes()
        self.assertEqual(result.stdout.strip(), f"{len(expected)} files, {len(data)} bytes, SHA-256 {sha256(data).hexdigest()}, 0 cleaned")

    def test_same_bytes_twice(self):
        self.write_input("model/report.json", json.dumps({"folder": HOME_PATH}))
        self.write_checksums()
        first = self.run_package()
        self.assertEqual(first.returncode, 0, first.stderr)
        weights = self.runs / "model" / "weights.pt"
        weights.chmod(0o600)
        os.utime(weights, (1000000000, 1000000000))
        second = self.root / "second.zip"
        result = self.run_package(second)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.output.read_bytes(), second.read_bytes())

    def assert_nonfinite_json_rejected(self, number):
        self.write_input("model/report.json", '{"score": ' + number + '}')
        self.write_checksums()
        self.assert_rejected("Invalid JSON in model/report.json: non-finite")

    def test_nan_json_refused(self):
        self.assert_nonfinite_json_rejected("NaN")

    def test_overflowed_json_exponent_refused(self):
        self.assert_nonfinite_json_rejected("1e999")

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

    def test_home_paths_cleaned_in_release_copies(self):
        name = "model/report.json"
        original = json.dumps({"inputs": [HOME_PATH, r"C:\Users\someone\map.npy"], "recorded_hash": "keep", "url": "https://example.test"})
        path = self.write_input(name, original)
        manifest_name = f"{FAMILY}/manifest.json"
        manifest = json.loads((self.runs / manifest_name).read_bytes())
        manifest["source_folder"] = HOME_PATH
        self.write_input(manifest_name, json.dumps(manifest))
        imagery_name = "imagery/sources.json"
        self.write_input(imagery_name, json.dumps([{"path": "/tmp/source.tif"}]))
        self.write_checksums(imagery_name)
        sums_path = self.release / "SHA256SUMS"
        original_sums = sums_path.read_bytes().replace(b"  model/report.json", b" *model/report.json").rstrip(b"\n")
        sums_path.write_bytes(original_sums)
        result = self.run_package()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.strip().endswith(", 3 cleaned"))
        with ZipFile(self.output) as archive:
            self.assertEqual(json.loads(archive.read(name)), {
                "inputs": ["inputs", "map.npy"], "recorded_hash": "keep", "url": "https://example.test",
            })
            self.assertEqual(json.loads(archive.read(manifest_name)), {**manifest, "source_folder": "inputs"})
            self.assertEqual(json.loads(archive.read(imagery_name)), [{"path": "source.tif"}])
            self.assertEqual(archive.read("SHA256SUMS.original"), original_sums)
            expected_sums = b"\n".join(
                sha256(archive.read(line[66:].decode())).hexdigest().encode() + line[64:] for line in original_sums.splitlines()
            )
            self.assertEqual(archive.read("SHA256SUMS"), expected_sums)
            notice = archive.read("CLEANED.txt").decode().splitlines()
            self.assertIn("original versions", notice[1])
            self.assertEqual(notice[2:], [name, manifest_name, imagery_name])
        self.assertEqual(path.read_bytes(), original.encode())

    def test_unverified_home_path_refused(self):
        self.write_input("model/report.json", json.dumps({"folder": HOME_PATH}))
        self.assert_rejected("SHA-256 mismatch: model/report.json")

    def test_home_path_in_longer_string_refused(self):
        self.write_input("model/report.json", json.dumps({"folder": f"Files came from {HOME_PATH}", "path": HOME_PATH}))
        self.write_checksums()
        self.assert_rejected("Absolute home path in model/report.json")

    def test_home_path_in_key_refused(self):
        self.write_input("model/report.json", json.dumps({HOME_PATH: "folder"}).replace("/", r"\u002f"))
        self.write_checksums()
        self.assert_rejected("Absolute home path in model/report.json")

    def test_home_path_in_scenario_refused(self):
        name = f"{FAMILY}/development/case.json"
        scenario = json.loads((self.runs / name).read_bytes())
        del scenario["scenario_hash"]
        scenario["folder"] = HOME_PATH
        canonical = json.dumps(scenario, sort_keys=True, separators=(",", ":")).encode()
        scenario["scenario_hash"] = sha256(canonical).hexdigest()
        self.write_input(name, json.dumps(scenario))
        manifest_name = f"{FAMILY}/manifest.json"
        manifest = json.loads((self.runs / manifest_name).read_bytes())
        manifest["scenarios"]["development"][0]["hash"] = scenario["scenario_hash"]
        self.write_input(manifest_name, json.dumps(manifest))
        self.write_checksums(name)
        self.assert_rejected(f"Absolute home path in {name}")

    @unittest.skipUnless(shutil.which("shasum"), "shasum is required by evaluate.sh")
    def test_evaluate_checks_default_and_overridden_sums(self):
        evaluate = self.release / "evaluate.sh"
        shutil.copyfile(PACKAGE.with_name(evaluate.name), evaluate)
        fake_python = self.root / "fake-python"
        fake_python.write_text('#!/bin/sh\nprintf "%s\\n" "$3"\n', encoding="utf-8")
        fake_python.chmod(0o700)
        env = {**os.environ, "PYTHON": str(fake_python), "RUNS": self.runs.name, "OUT": "results"}
        env.pop("SUMS", None)
        command = ["sh", str(evaluate)]
        result = subprocess.run(command, cwd=self.root, env=env, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["evaluate", "summarize"])

        self.write_input("model/report.json", json.dumps({"folder": HOME_PATH}))
        self.write_checksums()
        packaged = self.run_package()
        self.assertEqual(packaged.returncode, 0, packaged.stderr)
        release_inputs = self.root / "release-inputs"
        with ZipFile(self.output) as archive:
            archive.extractall(release_inputs)
        env["RUNS"] = release_inputs.name
        result = subprocess.run(command, cwd=self.root, env=env, capture_output=True, text=True, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("model/report.json", result.stdout + result.stderr)

        card = PACKAGE.with_name("MODEL_CARD.md").read_text(encoding="utf-8")
        published = next(line for line in card.splitlines() if line.endswith("experiments/headline-d107/evaluate.sh"))
        env.update(word.split("=", 1) for word in published.split()[:-1])  # the command that a reader of the package runs
        result = subprocess.run(command, cwd=self.root, env=env, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["evaluate", "summarize"])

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
