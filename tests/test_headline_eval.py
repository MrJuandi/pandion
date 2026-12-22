"""Checks for packaged headline evaluation and reference statistics."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from pandion.geographic_family import build_synthetic_cems_fixture, canonical_hash, generate_geographic_scenario
from pandion.headline_eval import bootstrap_ci, main
from pandion.model import HAS_TORCH


def _reference_ci(diff):
    means = np.random.default_rng(0).choice(diff, size=(10000, len(diff))).mean(axis=1)
    return [round(float(np.percentile(means, p)), 2) for p in (2.5, 97.5)]


class HeadlineSummaryTests(unittest.TestCase):
    def test_bootstrap_matches_reference(self):
        diff = np.array([-9.3, -2.0, 0.9, 2.1, 6.7])
        self.assertEqual(bootstrap_ci(diff), _reference_ci(diff))

    def test_summarize_merges_by_scenario_and_matches_reference(self):
        refs = {"heuristic": np.array([9.5, 12.0, 6.5]), "hold_aware_heuristic": np.array([7.0, 10.0, 5.0])}
        a = {"a42": np.array([8., 13., 7.]), "a43": np.array([6., 10., 5.]), "a44": np.array([7., 11., 6.])}
        b = {"b42": np.array([9., 12., 8.]), "b43": np.array([7., 9., 6.]), "b44": np.array([5., 8., 4.])}
        ids = ["s1", "s2", "s3"]
        splits = ("holdout", "development_sample")

        def evaluation(indices, columns):
            rows = [
                {"scenario_id": ids[i], **{key: float(values[i]) for key, values in columns.items()}}
                for i in indices
            ]
            return {split: {"rows": rows} for split in splits}

        with tempfile.TemporaryDirectory() as tmp:
            first, second, output = [Path(tmp) / name for name in ("first.json", "second.json", "summary.json")]
            first.write_text(json.dumps(evaluation([2, 0, 1], {**refs, "a42": a["a42"], "b42": b["b42"]})))
            more_seeds = evaluation([1, 2, 0], {**refs, **{k: v for k, v in (a | b).items() if not k.endswith("42")}})
            second.write_text(json.dumps(more_seeds))
            argv = [
                "summarize", "--evaluation", str(first), "--evaluation", str(second), "--policy", "a=a42,a43,a44",
                "--policy", "b=b42,b43,b44", "--pair", "a", "b", "--output", str(output),
            ]
            with redirect_stdout(StringIO()) as stdout:
                main(argv)
            result = json.loads(output.read_text())
            self.assertEqual(json.loads(stdout.getvalue()), result)
            self.assertEqual(set(result), set(splits))
            for summary in result.values():
                self.assertEqual(summary["n"], 3)
                for name, seeds in (("a", a), ("b", b)):
                    mean_policy = np.mean(list(seeds.values()), axis=0)
                    expected = {"policy": round(float(mean_policy.mean()), 2)}
                    for ref, reference in refs.items():
                        diff = mean_policy - reference
                        expected[f"minus_{ref}"] = round(float(diff.mean()), 2)
                        expected[f"ci95_{ref}"] = _reference_ci(diff)
                        expected[f"per_seed_minus_{ref}"] = {
                            label: round(float((values - reference).mean()), 2) for label, values in seeds.items()
                        }
                        expected[f"bew_{ref}"] = [np.count_nonzero(diff < 0), np.count_nonzero(diff == 0),
                                                   np.count_nonzero(diff > 0)]
                    self.assertEqual(summary[name], expected)
                pair_diffs = {label: a[label] - other for label, other in zip(a, b.values(), strict=True)}
                pair_mean = np.mean(list(pair_diffs.values()), axis=0)
                self.assertEqual(summary["a_minus_b"], {
                    "mean": round(float(pair_mean.mean()), 2),
                    "ci95": _reference_ci(pair_mean),
                    "per_seed": {label: round(float(values.mean()), 2) for label, values in pair_diffs.items()},
                })

            more_seeds["holdout"]["rows"][0]["scenario_id"] = "different"
            second.write_text(json.dumps(more_seeds))
            with self.assertRaisesRegex(ValueError, "mismatched scenario IDs for holdout"):
                main(argv)


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class HeadlineEvaluationTests(unittest.TestCase):
    def test_evaluate_synthetic_family(self):
        import torch

        from pandion.geographic_ppo import build_policy_model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            family, imagery = root / "family", root / "imagery"
            development = family / "development"
            development.mkdir(parents=True)
            imagery.mkdir()
            entries, ids = [], []
            for activation, index in (("EMSR578", 0), ("EMSR583", 0), ("EMSR583", 1)):
                source = build_synthetic_cems_fixture(activation, utm_zone=31 if activation == "EMSR578" else 30)
                scenario = generate_geographic_scenario(
                    source, index, "development", window_rows=12, window_cols=12, horizon_s=180,
                )
                scenario["fire"]["fuel_grid"] = [[101] * 12 for _ in range(12)]
                scenario["fire"]["burn_mask"] = [[r == 6 and c == 6 for c in range(12)] for r in range(12)]
                del scenario["scenario_hash"]
                scenario["scenario_hash"] = canonical_hash(scenario)
                scenario_id = scenario["scenario_id"]
                ids.append(scenario_id)
                (development / f"{scenario_id}.json").write_text(json.dumps(scenario))
                entries.append({
                    "scenario_id": scenario_id, "activation_id": activation,
                    "hash": scenario["scenario_hash"], "source_kind": scenario["source_kind"],
                })
            (family / "manifest.json").write_text(json.dumps({
                "source_kind": "synthetic_fixture", "scenarios": {"development": entries},
            }))

            torch.manual_seed(0)
            model = build_policy_model(scenario, recurrent=False)
            checkpoint, report, output = root / "model.pt", root / "training.json", root / "evaluation.json"
            torch.save(model.state_dict(), checkpoint)
            report.write_text(json.dumps({
                "input_mode": "legacy", "include_ros": False, "include_thermal": False, "action_mode": "tactical",
                "recurrent": False, "slot_features": False, "drop_distances": [0], "action_features": False,
                "skip_forced": True, "fleet_size": 1, "holdout_activation": "EMSR578", "imagery_dir": str(imagery),
            }))
            proc = subprocess.run([
                sys.executable, "-m", "pandion.headline_eval", "evaluate", "--report", str(report),
                "--scenarios-dir", str(family), "--imagery-dir", str(imagery),
                "--checkpoint", f"untrained={checkpoint}", "--checkpoint", f"same-model={checkpoint}",
                "--workers", "1", "--sample", "1", "--sample-seed", "7", "--synthetic", "--output", str(output),
            ], capture_output=True, text=True, timeout=18)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual([line.split(" ", 1)[0] for line in proc.stdout.splitlines()],
                             ["holdout", "development_sample"])
            raw = output.read_text()
            result = json.loads(raw)
            self.assertNotIn(str(root), raw)
            self.assertEqual(result["package_version"], "0.9.0")
            self.assertTrue(result["synthetic"])
            self.assertEqual((result["sample"], result["sample_seed"]), (1, 7))
            self.assertEqual(result["report"], {"filename": report.name, "sha256": sha256(report.read_bytes()).hexdigest()})
            self.assertEqual(result["checkpoints"], {
                label: {"filename": checkpoint.name, "sha256": sha256(checkpoint.read_bytes()).hexdigest()}
                for label in ("untrained", "same-model")
            })
            train = sorted(ids[1:])
            random.Random(7).shuffle(train)
            for split, scenario_id in (("holdout", ids[0]), ("development_sample", train[0])):
                rows, summary = result[split]["rows"], result[split]["summary"]
                self.assertEqual(summary["n"], 1)
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["scenario_id"], scenario_id)
                self.assertEqual(rows[0]["untrained"], rows[0]["same-model"])
                self.assertEqual(summary["untrained"], summary["same-model"])
                self.assertIn("no_intervention", rows[0])
                self.assertEqual(set(summary["untrained"]), {
                    "policy", "minus_heuristic", "ci95_heuristic", "better_equal_worse_heuristic",
                    "minus_hold_aware_heuristic", "ci95_hold_aware_heuristic", "better_equal_worse_hold_aware_heuristic",
                })

    def test_evaluate_forwards_measured_intensity_and_water_model(self):
        from unittest.mock import patch

        from pandion.headline_eval import _MODELS, _evaluate_row

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"weights")
            source = build_synthetic_cems_fixture("EMSR578", utm_zone=31)
            scenario = generate_geographic_scenario(
                source, 0, "development", window_rows=12, window_cols=12, horizon_s=180,
            )
            report = {
                "input_mode": "image", "action_mode": "parametric", "recurrent": True,
                "fleet_size": 2, "holdout_activation": "EMSR578", "include_ros": True, "include_thermal": True,
                "slot_features": True, "skip_forced": True, "drop_distances": [0, 1],
                "action_features": True, "action_skip": True, "measured_intensity": True,
                "water_model": {"burning_cells": True},
            }
            seen = {}

            class DummyModel:
                def load_state_dict(self, state):
                    return None

                def eval(self):
                    return self

            def fake_build(scen, **kwargs):
                seen["build"] = kwargs
                return DummyModel()

            def fake_rollout(model, scen, **kwargs):
                seen["rollout"] = kwargs
                return [], {"final_burned_ha": 1.0}

            _MODELS.clear()
            try:
                with patch("torch.load", return_value={}), \
                     patch("pandion.geographic_integrated.run_geographic_integrated",
                           return_value={"affected_area_ha": 1.0}), \
                     patch("pandion.geographic_ppo.build_policy_model", side_effect=fake_build), \
                     patch("pandion.geographic_ppo.rollout_geographic", side_effect=fake_rollout):
                    _evaluate_row((report, root, {"m": checkpoint}, scenario))
            finally:
                _MODELS.clear()
            self.assertTrue(seen["build"]["measured_intensity"])
            self.assertTrue(seen["build"]["action_skip"])
            self.assertTrue(seen["rollout"]["measured_intensity"])

            # _evaluate applies report["water_model"] via with_water_model.
            from types import SimpleNamespace
            from pandion.headline_eval import _evaluate

            report_path = root / "report.json"
            report_path.write_text(json.dumps(report))
            out_path = root / "out.json"
            pool_seen = []

            class FakePool:
                def __init__(self, *a, **kw):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def map(self, fn, items, chunksize=1):
                    pool_seen.extend(items)
                    return [{"scenario_id": it[3]["scenario_id"], "activation_id": it[3]["activation_id"],
                             "heuristic": 1.0, "hold_aware_heuristic": 1.0, "no_intervention": 1.0, "m": 1.0}
                            for it in items]

            s_train = generate_geographic_scenario(
                build_synthetic_cems_fixture("EMSR583", utm_zone=30), 0, "development",
                window_rows=12, window_cols=12, horizon_s=180,
            )
            args = SimpleNamespace(
                report=report_path, scenarios_dir=root, imagery_dir=root,
                checkpoint={"m": str(checkpoint)}, workers=1, sample=1, sample_seed=0,
                synthetic=True, output=out_path,
            )
            with patch("pandion.geographic_ppo.load_geographic_split", return_value=[scenario, s_train]), \
                 patch("pandion.headline_eval.get_context", return_value=SimpleNamespace(Pool=FakePool)):
                _evaluate(args)
            self.assertTrue(all(it[3]["water_model"]["burning_cells"] for it in pool_seen))

    def test_train_script_preserves_trainer_exit_status(self):
        import os

        script = Path(__file__).resolve().parents[1] / "experiments" / "headline-d85" / "train.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_ok = root / "ok.sh"
            fake_ok.write_text("#!/bin/sh\necho 'trainer ok line'\nexit 0\n")
            fake_ok.chmod(0o755)
            fake_fail = root / "fail.sh"
            fake_fail.write_text("#!/bin/sh\necho 'trainer fail line' >&2\nexit 17\n")
            fake_fail.chmod(0o755)

            out_ok = root / "out_ok"
            proc_ok = subprocess.run(
                ["/bin/sh", str(script), "42"],
                env={**os.environ, "PYTHON": str(fake_ok), "OUT": str(out_ok), "RUNS": str(root)},
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc_ok.returncode, 0)
            self.assertIn("trainer ok line", proc_ok.stdout)
            self.assertIn("trainer ok line", (out_ok / "seed42.log").read_text())

            out_fail = root / "out_fail"
            proc_fail = subprocess.run(
                ["/bin/sh", str(script), "42"],
                env={**os.environ, "PYTHON": str(fake_fail), "OUT": str(out_fail), "RUNS": str(root)},
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc_fail.returncode, 17)
            self.assertIn("trainer fail line", proc_fail.stdout)
            self.assertIn("trainer fail line", (out_fail / "seed42.log").read_text())
