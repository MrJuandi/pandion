"""Check paired statistics from the written-rule experiment."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from runpy import run_module
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


class RuleStatisticsTests(unittest.TestCase):
    def write_flights(self, path, ids, areas):
        path.write_text(json.dumps([
            {"id": sid, "ha": area, "growth": 2, "group": "synthetic-incident"}
            for sid, area in zip(ids, areas, strict=True)
        ]))

    def test_rule_summary_refuses_misaligned_reference_rows(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            stage = output / "design"
            stage.mkdir()
            self.write_flights(stage / "direct.json", ["b", "a"], [12, 4])
            self.write_flights(stage / "fair.json", ["a", "b"], [4, 12])
            self.write_flights(stage / "trial.json", ["a", "b"], [3, 11])
            argv = ["summarize", "design", "--short", "--out", str(output), "--rules", "trial"]
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as table:
                with self.assertRaises(SystemExit) as result:
                    run_module("experiments.rules.summarize", run_name="__main__")
                self.assertNotEqual(result.exception.code, 0)
                self.assertEqual(table.getvalue(), "")
                self.write_flights(stage / "direct.json", ["a", "b"], [4, 12])
                run_module("experiments.rules.summarize", run_name="__main__")
            # Each scenario gains exactly one hectare. Pairing by wrong positions
            # preserves the overall mean but makes one of the cases look worse.
            self.assertIn("| trial | 7.00 | -1.00 | [-1.0, -1.0] | 2 / 0 / 0 |", table.getvalue())

    def test_growth_band_boundary_stays_in_the_lower_band(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            stage = output / "design"
            stage.mkdir()
            ids = ["a", "b", "c", "d", "e"]
            for name in ("direct", "fair"):
                self.write_flights(stage / f"{name}.json", ids, [30, 30, 60, 60, 70])
            trial = stage / "trial.json"
            self.write_flights(trial, ids, [28, 27, 56, 55, 64])
            flights = json.loads(trial.read_text())
            for row, growth in zip(flights, (2, 5, 10, 50, 55), strict=True):
                row["growth"] = growth
            trial.write_text(json.dumps(flights))
            argv = ["summarize", "design", "--by-growth", "--out", str(output), "--rules", "trial"]
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as table:
                with self.assertRaises(SystemExit) as result:
                    run_module("experiments.rules.summarize", run_name="__main__")
            self.assertIsNone(result.exception.code)
            direct_rows = [line for line in table.getvalue().splitlines() if "| direct |" in line]
            self.assertEqual(len(direct_rows), 4)
            self.assertEqual([line.split("|")[2:6] for line in direct_rows], [
                [" 1 ", " trial ", " direct ", " -2.00 "],
                [" 2 ", " trial ", " direct ", " -3.50 "],
                [" 1 ", " trial ", " direct ", " -5.00 "],
                [" 1 ", " trial ", " direct ", " -6.00 "],
            ])
