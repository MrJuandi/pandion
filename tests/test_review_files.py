"""Regression checks for interrupted publication and aliased CLI paths."""
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pandion import cems_catalog, experiment_catalog, fold_report, headline_eval, landscape, policy_artifact, viewer


class ReviewFilesTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def rejected(self, command, args, source):
        before = source.read_bytes()
        stderr = StringIO()
        with patch("sys.argv", [command.__module__, *map(str, args)]), redirect_stderr(stderr), redirect_stdout(StringIO()):
            with self.assertRaises(SystemExit) as result:
                command()
        self.assertEqual(result.exception.code, 2)
        self.assertIn("would overwrite", stderr.getvalue())
        self.assertEqual(source.read_bytes(), before)

    def test_report_and_sidecar_survive_kill_after_each_rename(self):
        checkpoint = self.root / "weights.pt"
        report = self.root / "report.json"
        checkpoint.write_bytes(b"weights")
        # All three publication boundaries, plus the point before the first rename.
        program = """
import os
from pathlib import Path
import signal
import sys
from unittest.mock import patch
from pandion.policy_artifact import write_report

checkpoint, report = map(Path, sys.argv[1:3])
stop, seed = map(int, sys.argv[3:5])
replace = Path.replace
remaining = stop

def killed(path, target):
    global remaining
    result = replace(path, target)
    remaining -= 1
    if remaining == 0:
        os.kill(os.getpid(), signal.SIGKILL)
    return result

with patch.object(Path, "replace", killed):
    if stop == 0:
        os.kill(os.getpid(), signal.SIGKILL)
    write_report({"recurrent": False, "seed": seed}, report, checkpoint)
"""

        def kill_writer(boundary, seed):
            proc = subprocess.run([sys.executable, "-c", program, str(checkpoint), str(report), str(boundary), str(seed)], check=False)
            self.assertEqual(proc.returncode, -9)

        for boundary, seed in enumerate((42, 42, 43, 43)):
            with self.subTest(boundary=boundary):
                policy_artifact.write_report({"recurrent": False, "seed": 42}, report, checkpoint)
                kill_writer(boundary, 43)
                value = json.loads(report.read_text())
                self.assertEqual(value["seed"], seed)
                self.assertTrue(policy_artifact.verify_binding(checkpoint, report, value))
        with self.subTest("a second writer killed before the first one was repaired"):
            kill_writer(2, 45)
            kill_writer(1, 46)
            value = json.loads(report.read_text())
            self.assertEqual(value["seed"], 45)
            self.assertTrue(policy_artifact.verify_binding(checkpoint, report, value))
        value["seed"] = 44
        report.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "binding mismatch"):
            policy_artifact.verify_binding(checkpoint, report, value)

    def test_ppo_rejects_output_alias_before_loading_scenarios(self):
        from pandion import geographic_ppo

        report = self.root / "train.json"
        report.write_text("{}")
        checkpoint = self.root / "model.pt"
        checkpoint.write_bytes(b"weights")
        output = self.root / "alias"
        output.symlink_to(report)
        args = ["--eval", "--training-report", report, "--checkpoint", checkpoint, "--output", output]
        with patch.object(geographic_ppo, "load_geographic_split", side_effect=AssertionError("loaded scenarios")):
            self.rejected(geographic_ppo.main, args, report)
            self.rejected(geographic_ppo.main, [*args[:-1], checkpoint], checkpoint)
            scenario = self.root / "validation" / "one.json"
            scenario.parent.mkdir()
            scenario.write_text("{}")
            self.rejected(geographic_ppo.main, ["--eval", "--split", "validation", "--scenarios-dir", self.root,
                                                "--checkpoint", checkpoint, "--output", scenario], scenario)

    @unittest.skipUnless(find_spec("torch"), "requires torch")
    def test_ppo_may_still_resume_into_the_same_weights(self):
        from pandion import geographic_ppo

        weights = self.root / "model.pt"
        weights.write_bytes(b"weights")
        args = ["ppo", "--train", "--resume", str(weights), "--checkpoint", str(weights), "--output", str(self.root / "report.json")]
        with patch("sys.argv", args), patch.object(geographic_ppo, "load_geographic_split", side_effect=InterruptedError("reached")):
            with self.assertRaisesRegex(InterruptedError, "reached"):
                geographic_ppo.main()

    def test_a_training_never_writes_its_weights_or_state_over_what_it_reads(self):
        from pandion import geographic_ppo

        scenario = self.root / "development" / "one.json"
        scenario.parent.mkdir()
        manifest, weights = self.root / "manifest.json", self.root / "weights.json"
        for path in (scenario, manifest, weights):
            path.write_text("{}")
        with patch.object(geographic_ppo, "load_geographic_split", side_effect=AssertionError("loaded scenarios")):
            for source in (scenario, manifest):
                for options in (["--train", "--checkpoint", source], ["--train", "--checkpoint", self.root / "model.pt", "--state", source]):
                    self.rejected(geographic_ppo.main, ["--scenarios-dir", self.root, *options], source)
            self.rejected(geographic_ppo.main, ["--train", "--eval", "--scenario-weights", weights, "--checkpoint", weights], weights)

    def test_headline_rejects_output_alias_before_evaluation(self):
        source = self.root / "train.json"
        source.write_text('{"recurrent": false}')
        with patch("pandion.geographic_ppo.load_geographic_split", side_effect=AssertionError("evaluated")):
            self.rejected(headline_eval.main, ["evaluate", "--report", source, "--output", source, "--checkpoint", "a=model.pt",
                                              "--scenarios-dir", self.root, "--imagery-dir", self.root], source)
        with patch.object(headline_eval, "_summarize", side_effect=AssertionError("summarized")):
            self.rejected(headline_eval.main, ["summarize", "--evaluation", source, "--output", source, "--policy", "a=b"], source)

    def test_fold_rejects_output_alias_with_skipped_input(self):
        source = self.root / "ignored.json"
        source.write_text("{}")
        with patch.object(fold_report, "load_reports", side_effect=AssertionError("loaded reports")):
            self.rejected(fold_report.main, [self.root, "--output", source], source)

    def test_fold_may_replace_its_own_summary_named_by_a_glob(self):
        summary = self.root / "summary.json"
        summary.write_text('{"schema_version": "nightjar-fold-report-0.1"}')
        with patch.object(fold_report, "load_reports", side_effect=InterruptedError("reached")):
            with patch("sys.argv", ["fold", str(summary), "--output", str(summary)]), redirect_stderr(StringIO()) as stderr:
                with self.assertRaises(SystemExit):
                    fold_report.main()
        self.assertIn("reached", stderr.getvalue())

    def test_catalog_rejects_output_alias_with_unreadable_input(self):
        source = self.root / "cut.json"
        source.write_text('{"schema_version":')
        (self.root / "good.json").write_text('{"schema_version":"nightjar-static-replay-0.1"}')
        output = self.root / "alias.html"
        os.link(source, output)
        self.rejected(experiment_catalog.main, [self.root, "--output", output], source)

    def test_report_rejects_output_alias_with_auxiliary_input(self):
        weights = self.root / "weights.pt"
        auxiliary = self.root / "spread.npz"
        weights.write_bytes(b"weight fixture")
        auxiliary.write_bytes(b"auxiliary fixture")
        with self.assertRaisesRegex(ValueError, "would overwrite"):
            policy_artifact.write_report({"recurrent": False, "learned_speed": str(auxiliary)}, auxiliary, weights)
        self.assertEqual(auxiliary.read_bytes(), b"auxiliary fixture")

    def test_viewer_rejects_landscape_inputs_even_with_unmatched_grid(self):
        source = self.root / "landscape.json"
        photo = self.root / "photo.jpg"
        photo.write_bytes(b"image fixture")
        source.write_text(json.dumps({
            "schema_version": landscape.SCHEMA_VERSION, "name": "unmatched", "sha256": {"near_photo": "hash"},
            "grid": {"rows": 1, "cols": 1, "cell_size_m": 100, "origin_utm_easting_m": 0, "origin_utm_northing_m": 0},
            "crs": "EPSG:25830", "files": {"near_photo": photo.name},
        }))
        replay = self.root / "replay.json"
        replay.write_text("{}")
        with patch.object(viewer, "normalize_replay"), patch.object(viewer, "write_viewer_html", side_effect=AssertionError("rendered")):
            for output in (source, photo):
                self.rejected(viewer.main, [replay, "--landscape", self.root, "--output", output], output)

    def test_cems_rejects_hard_link_to_raw_package(self):
        source = self.root / "emsr578_del.zip"
        source.write_bytes(b"fixture")
        alias = self.root / "alias.json"
        os.link(source, alias)
        with patch.object(cems_catalog, "build_cems_scenario", side_effect=AssertionError("built")):
            self.rejected(cems_catalog.main, ["build", "--directory", self.root, "--output", alias], source)

    def test_other_file_commands_reject_aliased_inputs_before_work(self):
        source = self.root / "source.json"
        source.write_text("{}")
        other = self.root / "other.json"
        other.write_text("{}")
        cases = {
            "__main__": [source, other],
            "geographic_benchmark": [source],
            "geographic_integrated": [source],
            "integrated": [source, "--policy", "heuristic"],
            "integrated_benchmark": [source],
            "fire": [source],
            "fire_rothermel": [source],
            "fire_standard": [source],
            "observation": [other, source, "--time-s", "0"],
            "pilot_terrain": ["--scenario", other, "--ascii-grid", source, "--crs", "EPSG:25831"],
            "pilot_weather": ["--scenario", other, "--stations", other, "--variables", other, "--measurements", source],
            "pilot_emsr578": ["compare-perimeters", "--scenario", other, "--comparison-zip", source],
            "pilot_simulation": ["evaluate", "--simulation", other, "--comparison-zip", source],
            "annaburroo_compare": ["--table", source],
        }
        for module, args in cases.items():
            with self.subTest(module=module):
                self.rejected(import_module(f"pandion.{module}").main, [*args, "--output", source], source)
        path = Path(__file__).resolve().parents[1] / "experiments" / "ceiling" / "search.py"
        spec = spec_from_file_location("ceiling_search", path)
        search = module_from_spec(spec)
        with patch.object(sys, "path", [str(path.parent), *sys.path]):
            spec.loader.exec_module(search)
        self.rejected(search.main, ["--family", self.root, "--activations", "X", "--growing", source, "--output", source], source)
        reserved = import_module("pandion.evaluate_reserved")
        with patch.object(reserved, "run_reserved_evaluation", side_effect=AssertionError("ran")):
            self.rejected(reserved.main, ["--checkpoint", source, "--output", source], source)
        for module, name, args, mock_target in (
            ("annaburroo", "Plot_Average_Data.csv", [], "fetch_tables"),
            ("emsr578", "del.zip", ["report"], "report"),
            ("pilot_emsr578", "del.zip", ["manifest"], "build_emsr578_scenario"),
        ):
            source = self.root / name
            source.write_bytes(b"fixture")
            entry = import_module(f"pandion.{module}")
            with self.subTest(module=module), patch.object(entry, mock_target, side_effect=AssertionError("ran")):
                self.rejected(entry.main, [*args, "--directory", self.root, "--output", source], source)
