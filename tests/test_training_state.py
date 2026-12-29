"""Interruption and recovery tests on small CPU geographic runs."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pandion import geographic_ppo as ppo
from pandion.geographic_family import build_synthetic_cems_fixture, generate_geographic_scenario
from pandion.identity import scenario_entry
from pandion.policy_artifact import file_hash
from tests.shared_cases import unchanged_cases

if ppo.HAS_TORCH:
    import numpy as np
    import torch

    from pandion import training_state


def _dead_worker(*_args):
    os._exit(47)


@unittest.skipUnless(ppo.HAS_TORCH and find_spec("pyretechnics"), "requires torch and pyretechnics")
class TestTrainingState(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        family = self.root / "family"
        split = "development"
        manifest = {"source_kind": "synthetic_fixture", "scenarios": {split: []}}
        (family / split).mkdir(parents=True)
        for activation, count in (("EMSR578", 3), ("EMSR583", 1)):
            fixture = build_synthetic_cems_fixture(activation, rows=25, cols=25)
            for index in range(count):
                scenario = generate_geographic_scenario(fixture, index=index, split=split, window_rows=15,
                                                        window_cols=15, horizon_s=600.0)
                entry = {**scenario_entry(scenario), "hash": scenario["scenario_hash"]}
                manifest["scenarios"][split].append(entry)
                (family / split / f"{activation}-{index}.json").write_text(json.dumps(scenario))
        (family / "manifest.json").write_text(json.dumps(manifest))
        self.state = self.root / "state.pt"
        self.weights = self.root / "model.pt"
        self.report = self.root / "report.json"
        self.args = ["geographic_ppo", "--synthetic", "--scenarios-dir", str(family), "--state", str(self.state),
                     "--checkpoint", str(self.weights), "--output", str(self.report), "--updates", "3",
                     "--episodes-per-update", "2", "--ppo-epochs", "2", "--minibatches", "2", "--reward-scaling",
                     "--gae-lambda", "0.95", "--augment", "--input-mode", "cells",
                     "--entropy-coef", "0.03", "--entropy-coef-final", "0.001", "--checkpoint-every", "1"]

    def run_cli(self, *args):
        with patch("sys.argv", self.args + list(args)), redirect_stdout(io.StringIO()), unchanged_cases(ppo):
            ppo.main()

    def read_state(self):
        return torch.load(self.state, weights_only=True, map_location="cpu")

    def interrupt(self, *args, update=1, candidate=0):
        save = training_state.TrainingState.save

        def stop_after_save(state, active):
            save(state, active)
            if active["update"] == update and state.candidate_index == candidate:
                raise KeyboardInterrupt

        with patch.object(training_state.TrainingState, "save", stop_after_save), self.assertRaises(KeyboardInterrupt):
            self.run_cli(*args)

    def assert_state_equal(self, actual, expected):
        if isinstance(expected, torch.Tensor):
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertTrue(torch.equal(actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8)))
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key, value in expected.items():
                with self.subTest(key=key):
                    self.assert_state_equal(actual[key], value)
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for item, value in zip(actual, expected):
                self.assert_state_equal(item, value)
        else:
            self.assertEqual(actual, expected)

    def check_resume(self, args, candidate=0, update=1):
        self.run_cli(*args, "--continue-state")
        expected = json.loads(self.report.read_text())
        self.assertFalse(expected.pop("continued"))
        self.assertEqual(expected.pop("continued_from"), [])
        weights = torch.load(self.weights, weights_only=True, map_location="cpu")
        active = self.read_state()["active"]
        self.assertTrue(active["optimizer"]["state"])
        self.assertEqual(len(active["losses"]), 3)
        self.assertTrue(all(entry["kl_samples"] for entry in active["diagnostics"]))
        self.assertGreater(active["reward_scaler"]["count"], 0)
        self.state.unlink()
        self.interrupt(*args, update=update, candidate=candidate)
        self.assertEqual(self.read_state()["active"]["update"], update)
        for path in self.root.glob("model.pt*"):
            path.unlink()
        self.report.unlink()
        self.run_cli(*args, "--continue-state")
        actual = json.loads(self.report.read_text())
        self.assertTrue(actual.pop("continued"))
        self.assertEqual(actual.pop("continued_from"), [{"candidate_index": candidate, "update": update}])
        self.assertEqual(actual, expected)
        self.assert_state_equal(torch.load(self.weights, weights_only=True, map_location="cpu"), weights)
        self.assert_state_equal(self.read_state()["active"], active)

    def test_serial_training_resumes_at_the_next_update(self):
        self.check_resume(["--train"])

    def test_batched_worker_training_resumes_at_the_next_update(self):
        self.check_resume(["--train", "--rollout-envs", "2", "--rollout-workers", "1"])

    def test_branch_workers_resume_later_candidate_and_selection(self):
        samples = []
        attach = ppo.attach_vine_samples

        def count_samples(*args, **options):
            samples.append(attach(*args, **options))
            return samples[-1]

        with patch.object(ppo, "attach_vine_samples", count_samples):
            self.check_resume(["--select", "--candidates", "2", "--eval-every", "1", "--rollout-workers", "2",
                               "--selection-activations", "EMSR583", "--vine-states", "2", "--vine-actions", "3",
                               "--action-features", "--action-mode", "frontier", "--fleet-size", "2",
                               "--water-on-burning", "--drop-cap", "none"], candidate=1)
        self.assertGreater(sum(samples), 0)
        final = self.read_state()
        self.assertIsNotNone(final["active"]["best_weights"])
        self.assertEqual(len(final["completed_selection"]["reports"]), 1)

    def test_async_selection_resumes_pending_flight_with_same_weights(self):
        args = ["--select", "--eval-every", "1", "--rollout-workers", "2",
                "--selection-activations", "EMSR583"]
        self.run_cli(*args)
        expected = json.loads(self.report.read_text())
        weights = torch.load(self.weights, weights_only=True, map_location="cpu")
        self.state.unlink()
        self.interrupt(*args, "--async-selection")
        self.assertTrue(self.read_state()["active"]["selection_pending"])
        self.run_cli(*args, "--async-selection", "--continue-state")
        actual = json.loads(self.report.read_text())
        self.assertEqual(actual["continued_from"], [{"candidate_index": 0, "update": 1}])
        self.assertEqual(actual["candidates"], expected["candidates"])
        self.assert_state_equal(torch.load(self.weights, weights_only=True, map_location="cpu"), weights)
        self.assertNotIn("selection_pending", self.read_state()["active"])

    def check_last_evaluations(self):
        """The report lists the last two of the three evaluations and their files hold those weights."""
        report = json.loads(self.report.read_text())
        listed = report["candidates"][0]["last_evaluations"]
        self.assertEqual([(entry["update"], entry["checkpoint"]) for entry in listed],
                         [(2, "model.pt.update2"), (3, "model.pt.update3")])
        self.assertEqual(sorted(path.name for path in self.root.glob("model.pt.update*")),
                         ["model.pt.update2", "model.pt.update3"])
        for entry in listed:
            self.assertEqual(entry["sha256"], file_hash(self.root / entry["checkpoint"]))
        loaded = [torch.load(self.root / entry["checkpoint"], weights_only=True, map_location="cpu") for entry in listed]
        # The final evaluation flew the weights of the last update, saved here as the partial weights too.
        self.assert_state_equal(loaded[1], torch.load(f"{self.weights}.partial", weights_only=True, map_location="cpu"))
        self.assertFalse(all(torch.equal(loaded[0][key], value) for key, value in loaded[1].items()))
        return report["candidates"][0], loaded

    def test_the_last_evaluations_are_kept_and_survive_interruptions(self):
        args = ["--select", "--candidates", "1", "--eval-every", "1", "--rollout-workers", "2",
                "--selection-activations", "EMSR583", "--keep-last-evaluations", "2"]
        self.run_cli(*args)
        candidate, weights = self.check_last_evaluations()
        for background, update in ((False, 2), (True, 2), (True, 3)):
            with self.subTest(background=background, update=update):
                extra = ["--async-selection"] if background else []
                self.state.unlink()
                self.interrupt(*args, *extra, update=update)
                for path in self.root.glob("model.pt*"):
                    path.unlink()
                self.run_cli(*args, *extra, "--continue-state")
                resumed, loaded = self.check_last_evaluations()
                self.assertEqual(resumed["selection_history"], candidate["selection_history"])
                self.assert_state_equal(loaded, weights)

    def test_the_last_evaluations_need_periodic_selection_and_do_not_replace_inputs(self):
        for args, message in ((["--train", "--eval-every", "1"], "needs"), (["--select"], "needs")):
            errors = io.StringIO()
            with redirect_stderr(errors), self.assertRaises(SystemExit):
                self.run_cli(*args, "--keep-last-evaluations", "2")
            self.assertIn(message, errors.getvalue())
        kept = self.root / "model.pt.update3"
        kept.write_text("{}")
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit):
            self.run_cli("--select", "--candidates", "1", "--eval-every", "2", "--keep-last-evaluations", "1",
                         "--selection-activations", "EMSR583", "--scenario-weights", str(kept))
        self.assertIn("would overwrite", errors.getvalue())
        self.assertEqual(kept.read_text(), "{}")

    def test_selection_reference_cache_reuses_only_the_same_cases(self):
        scenarios = ppo.load_geographic_split("development", self.root / "family", synthetic=True)
        path = self.root / "reference.sqlite"
        with patch("pandion.geographic_integrated.run_geographic_integrated",
                   return_value={"outcomes": {"final_burned_ha": 12.5}}) as fly:
            expected = ppo._selection_reference(scenarios[:2], None)
            self.assertEqual(ppo._selection_reference(scenarios[:2], path), expected)
            self.assertEqual(fly.call_count, 4)
            self.assertEqual(ppo._selection_reference(scenarios[:2], path), expected)
            self.assertEqual(fly.call_count, 4)
            ppo._selection_reference(scenarios[1:3], path)
            self.assertEqual(fly.call_count, 6)

    def test_torn_write_keeps_previous_state(self):
        self.interrupt("--train")
        original = self.state.read_bytes()

        def run_out_of_disk(_payload, stream):
            stream.write(original[:len(original) // 2])
            raise OSError(28, "No space left on device")

        with patch.object(torch, "save", run_out_of_disk), self.assertRaisesRegex(RuntimeError, r"disk space.*--continue-state"):
            self.run_cli("--train", "--continue-state")
        self.assertEqual(self.state.read_bytes(), original)
        self.assertEqual(list(self.root.glob(".state.pt.tmp-*")), [])
        # A stray temp file from a killed process is ignored.
        self.state.with_name(".state.pt.tmp-dead").write_bytes(original[:len(original) // 2])
        self.run_cli("--train", "--continue-state")
        self.assertEqual(self.read_state()["active"]["update"], 3)
        self.state.write_bytes(original[:len(original) // 2])
        with self.assertRaisesRegex(ValueError, "Cannot read complete training state"):
            self.run_cli("--train", "--continue-state")

    def test_mismatch_lists_options_dataset_order_and_code(self):
        self.interrupt("--train")
        original = self.state.read_bytes()
        development = self.root / "family" / "development"
        (development / "EMSR578-0.json").rename(development / "a.json")
        code = training_state.execution_provenance()
        code["source_files"]["vine.py"] = "changed"
        with patch.object(training_state, "execution_provenance", return_value=code), self.assertRaises(ValueError) as error:
            self.run_cli("--train", "--continue-state", "--lr", "0.01", "--updates", "4")
        for difference in ("options.lr", "options.updates", "dataset.development", "code.vine.py"):
            self.assertIn(difference, str(error.exception))
        self.assertEqual(self.state.read_bytes(), original)

    def test_nonfinite_loss_keeps_previous_state(self):
        self.interrupt("--train")
        original = self.read_state()["active"]
        evaluate = ppo.build_policy_model

        def build_bad_model(*args, **kwargs):
            model = evaluate(*args, **kwargs)
            evaluate_actions = model.evaluate_actions

            def nonfinite(*inputs):
                log_probs, entropy, value = evaluate_actions(*inputs)
                return log_probs, entropy, value * float("nan")

            model.evaluate_actions = nonfinite
            return model

        with patch.object(ppo, "build_policy_model", build_bad_model), self.assertRaisesRegex(RuntimeError, "Non-finite PPO loss"):
            self.run_cli("--train", "--continue-state")
        self.assert_state_equal(self.read_state()["active"], original)
        self.run_cli("--train", "--continue-state")
        self.assertEqual(self.read_state()["active"]["update"], 3)

    def test_worker_exit_keeps_previous_state(self):
        args = ["--train", "--rollout-workers", "2"]
        self.interrupt(*args)
        original = self.read_state()["active"]
        with patch.object(ppo, "_rollout_task", _dead_worker), self.assertRaisesRegex(RuntimeError, "Rollout worker exited"):
            self.run_cli(*args, "--continue-state")
        self.assert_state_equal(self.read_state()["active"], original)
        self.run_cli(*args, "--continue-state")
        self.assertEqual(self.read_state()["active"]["update"], 3)

    def test_batched_worker_exit_keeps_initial_state(self):
        with (patch("pandion.geographic_rollouts._worker", _dead_worker),
              self.assertRaisesRegex(RuntimeError, r"(?i)worker exited.*--continue-state")):
            self.run_cli("--train", "--rollout-envs", "2", "--rollout-workers", "1")
        self.assertEqual(self.read_state()["active"]["update"], 0)

    def test_existing_state_is_not_overwritten_without_continue(self):
        self.state.write_bytes(b"a night of training")
        with self.assertRaisesRegex(ValueError, "already exists.*--continue-state"):
            self.run_cli("--train")
        self.assertEqual(self.state.read_bytes(), b"a night of training")

    def test_out_of_memory_keeps_initial_state(self):
        with (
            patch.object(ppo, "rollout_geographic", side_effect=torch.OutOfMemoryError("test allocation")),
            self.assertRaisesRegex(RuntimeError, r"ran out of memory.*--continue-state"),
        ):
            self.run_cli("--train")
        self.assertEqual(self.read_state()["active"]["update"], 0)
        self.run_cli("--train", "--continue-state")
        self.assertEqual(self.read_state()["active"]["update"], 3)

    def test_state_every_saves_final_update_and_tracks_multiple_continuations(self):
        args = ["--train", "--state-every", "2"]
        self.interrupt(*args, update=2)
        self.interrupt(*args, "--continue-state", update=3)
        self.run_cli(*args, "--continue-state")
        continuations = [{"candidate_index": 0, "update": 2}, {"candidate_index": 0, "update": 3}]
        self.assertEqual(json.loads(self.report.read_text())["continued_from"], continuations)
        self.assertEqual(self.read_state()["continued_from"], continuations)

    def test_target_state_reaches_every_path_that_flies_a_network(self):
        from pandion import final_test, fleet_metrics, headline_eval
        from pandion.policy_artifact import inference_config, load_policy_artifact

        options = ["--select", "--candidates", "1", "--eval-every", "3", "--selection-activations", "EMSR583",
                   "--rollout-workers", "2", "--fleet-size", "2", "--water-on-burning", "--drop-cap", "none",
                   "--measured-intensity", "--action-mode", "frontier", "--action-features", "--action-skip",
                   "--skip-forced", "--vine-states", "1", "--vine-actions", "2"]
        self.run_cli(*options, "--target-state")
        report = json.loads(self.report.read_text())
        self.assertIs(report["target_state"], True)
        self.assertIs(report["artifact"]["inference"]["target_state"], True)
        family = self.root / "family"
        scenarios = ppo.load_geographic_split("development", family, synthetic=True)
        model, _ = load_policy_artifact(self.weights, self.report, scenarios)
        self.assertEqual(model.team_inputs, {"target_state": True})
        config = inference_config(report)
        scenario = ppo.with_water_model(ppo.with_fleet(scenarios[-1:], 2), config["water_model"])[0]
        checkpoints = {"seed": self.weights}
        flown = [headline_eval._evaluate_row((report, None, checkpoints, scenario))["seed"],
                 fleet_metrics._evaluate_row((config, None, checkpoints, scenario, {}))["seed"]["final_burned_ha"],
                 final_test._fly_case((config, None, checkpoints, scenario))["networks"]["seed"]]
        _, batched = ppo.rollout_geographic(model, scenario, deterministic=True, inference_only=True,
                                            input_mode="cells", measured_intensity=True, skip_forced=True)
        from pandion.geographic_rollouts import rollout_geographic_batch
        _, together = rollout_geographic_batch(model, [scenario], input_mode="cells", measured_intensity=True,
                                               skip_forced=True, deterministic=True)
        np.testing.assert_allclose(flown + [together[0]["final_burned_ha"]], batched["final_burned_ha"], atol=0.01)

        self.state.unlink()
        evaluation = ["--eval", "--training-report", str(self.report), "--output", str(self.root / "eval.json")]
        args = self.args[:]
        del args[args.index("--state"):args.index("--state") + 2]
        args[args.index("--output"):args.index("--output") + 2] = []
        with patch("sys.argv", args + evaluation), redirect_stdout(io.StringIO()):
            ppo.main()
        self.assertIs(json.loads((self.root / "eval.json").read_text())["target_state"], True)

        # Weights trained without the option keep loading without it, and refuse it.
        self.run_cli(*options)
        self.assertNotIn("target_state", json.loads(self.report.read_text()))
        with patch("sys.argv", args + evaluation + ["--target-state"]), redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
            ppo.main()
        self.assertIn("--target-state conflicts", error.getvalue())

    def test_the_weights_cannot_replace_what_the_training_reads(self):
        self.weights.write_text("{}")
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as stop:
            self.run_cli("--train", "--scenario-weights", str(self.weights))
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("would overwrite", errors.getvalue())
        self.assertEqual(self.weights.read_text(), "{}")

    def test_the_smoke_run_uses_the_learning_rate_it_reports(self):
        weights = []
        for rate in ("0.0003", "0.01"):
            self.state.unlink(missing_ok=True)
            self.run_cli("--smoke", "--lr", rate)
            self.assertEqual(json.loads(self.report.read_text())["training_settings"]["learning_rate"], float(rate))
            weights.append(torch.load(self.weights, weights_only=True))
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(weights[0].values(), weights[1].values(), strict=True)))

    def test_rng_round_trip_includes_numpy_gaussian_cache(self):
        device = torch.device("cpu")
        np.random.normal()
        state = training_state.capture_rng(device)
        expected = (random.random(), np.random.normal(), torch.rand(3))
        training_state.restore_rng(state, device)
        self.assert_state_equal((random.random(), np.random.normal(), torch.rand(3)), expected)


if __name__ == "__main__":
    unittest.main()
