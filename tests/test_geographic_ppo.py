"""Unit tests for geographic PPO training and evaluation."""

import hashlib
import json
import math
import random
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pandion.geographic_family import (
    build_synthetic_cems_fixture,
    generate_geographic_scenario,
)
from pandion.geographic_ppo import (
    HAS_TORCH,
    load_geographic_split,
    ppo_update_geographic,
    RewardScaler,
    returns_and_advantages,
    rollout_geographic,
    train_geographic_ppo,
)
from pandion.model import SpatialActorCritic, TACTICAL_ACTION_NAMES

if HAS_TORCH:
    import torch


class TestGeographicLoader(unittest.TestCase):
    def _write_development_family(self, root, num_dev=1):
        from pandion.geographic_family import build_geographic_family
        family = build_geographic_family(num_dev=num_dev, num_val=1, num_res=2, synthetic=True)
        (root / "manifest.json").write_text(json.dumps(family["manifest"]))
        (root / "development").mkdir()
        for scenario in family["scenarios"]["development"]:
            (root / "development" / f"{scenario['scenario_id']}.json").write_text(json.dumps(scenario))
        return family

    def test_duplicate_scenario_files_do_not_reweight_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            family = self._write_development_family(root)
            scenario = family["scenarios"]["development"][0]
            (root / "development" / "copy.json").write_text(json.dumps(scenario))
            with self.assertRaisesRegex(ValueError, "Duplicate scenario ID in split directory"):
                load_geographic_split("development", root, synthetic=True)

    def test_complete_membership_is_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            family = self._write_development_family(root, num_dev=2)
            scenario = family["scenarios"]["development"][1]
            path = root / "development" / f"{scenario['scenario_id']}.json"
            path.unlink()
            with self.assertRaisesRegex(ValueError, "membership does not match manifest"):
                load_geographic_split("development", root, synthetic=True)
            scenario["scenario_id"] = "unlisted-scenario"
            path.write_text(json.dumps(scenario))
            with self.assertRaisesRegex(ValueError, "absent from manifest"):
                load_geographic_split("development", root, synthetic=True)

    def test_source_product_metadata_must_match_registered_stage(self):
        from copy import deepcopy
        from pandion.cems_catalog import ACTIVATIONS
        from pandion.geographic_family import canonical_hash
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            family = self._write_development_family(root)
            manifest = family["manifest"]
            scenario = family["scenarios"]["development"][0]
            path = root / "development" / f"{scenario['scenario_id']}.json"
            product = ACTIVATIONS["EMSR578"]["products"]["del"]
            manifest["source_kind"] = scenario["source_kind"] = "copernicus_cems"
            scenario["provenance"].update({
                "source_kind": "copernicus_cems",
                "source_stage": "del", "source_zip_sha256": product["sha256"],
                "source_product_code": product["product_code"],
                "source_product_filename": product["vector_filename"],
                "image_acquired_at_utc": product["acquired_at_utc"],
            })
            entry = manifest["scenarios"]["development"][0]
            entry.update(source_kind="copernicus_cems", source_zip_sha256=product["sha256"])

            def persist(value):
                value["scenario_hash"] = canonical_hash({k: v for k, v in value.items() if k != "scenario_hash"})
                entry["hash"] = value["scenario_hash"]
                path.write_text(json.dumps(value))
                (root / "manifest.json").write_text(json.dumps(manifest))

            persist(scenario)
            self.assertEqual(len(load_geographic_split("development", root)), 1)
            for field, value in (("source_stage", "monit01"), ("source_stage", None),
                                 ("source_product_code", "MONIT01"),
                                 ("source_product_filename", "wrong.zip"),
                                 ("image_acquired_at_utc", "2022-06-18T10:47:00Z")):
                with self.subTest(field=field, value=value):
                    damaged = deepcopy(scenario)
                    damaged["provenance"][field] = value
                    persist(damaged)
                    with self.assertRaisesRegex(ValueError, "unregistered source provenance"):
                        load_geographic_split("development", root)

    def test_smoke_report_identifies_only_its_training_pool(self):
        from pandion.geographic_ppo import main
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            family = self._write_development_family(root, num_dev=3)
            output = root / "smoke.json"
            with patch("sys.argv", ["geographic_ppo", "--smoke", "--synthetic",
                                    "--scenarios-dir", str(root), "--output", str(output)]), \
                 patch("pandion.geographic_ppo._require_torch"), \
                 patch("pandion.geographic_ppo.torch"), \
                 patch("pandion.geographic_ppo.train_geographic_ppo", return_value=(object(), [0.0])) as train, \
                 patch("pandion.geographic_ppo.rollout_geographic", return_value=([], {})):
                main()
            expected = [s["scenario_id"] for s in family["scenarios"]["development"][:2]]
            self.assertEqual([s["scenario_id"] for s in train.call_args.args[0]], expected)
            smoke_report = json.loads(output.read_text())
            reported = smoke_report["dataset"]["splits"]["development"]
            self.assertEqual([s["scenario_id"] for s in reported], expected)
            self.assertEqual(smoke_report["seed"], 42)

    def test_selection_candidate_seeds_derive_from_cli_seed(self):
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        from pandion.geographic_ppo import main
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            family = self._write_development_family(root)
            loaded = {
                "development": family["scenarios"]["development"],
                "validation": family["scenarios"]["validation"],
            }
            output = root / "selection.json"
            observed_torch_seeds = []

            def fake_train(*args, **kwargs):
                observed_torch_seeds.append(torch.initial_seed())
                return object(), [0.0]

            with patch("sys.argv", [
                "geographic_ppo", "--select", "--synthetic", "--scenarios-dir", str(root),
                "--output", str(output), "--candidates", "2", "--seed", "123",
            ]), patch("pandion.geographic_ppo.load_geographic_split", side_effect=lambda split, *_args, **_kwargs: loaded[split]), \
                 patch("pandion.geographic_ppo.train_geographic_ppo", side_effect=fake_train), \
                 patch("pandion.geographic_ppo.evaluate_geographic_policy", return_value=[{"final_burned_ha": 1.0, "drops_count": 0}]):
                main()

            report = json.loads(output.read_text())
            self.assertEqual(report["seed"], 123)
            self.assertEqual([candidate["seed"] for candidate in report["candidates"]], [123, 124])
            self.assertEqual(observed_torch_seeds, [123, 124])

    def _select(self, root, *extra, scores, trained):
        """Run ``--select`` with a stub trainer: candidate k has weight k and burns ``scores[k]`` ha."""
        from pandion.geographic_ppo import main, save_checkpoint
        family = self._write_development_family(root)
        checkpoint, output = root / "policy.pt", root / "selection.json"

        def fake_train(*_args, checkpoint_path, history, **_kwargs):
            model = torch.nn.Linear(1, 1)
            torch.nn.init.constant_(model.weight, float(len(trained)))
            trained.append(Path(checkpoint_path))
            if "--eval-every" in extra:
                save_checkpoint(model.state_dict(), Path(f"{checkpoint_path}.best"))
                history.append({"update": 1, "best": True})
            return model, [0.0]
        with patch("sys.argv", ["geographic_ppo", "--select", "--synthetic", "--scenarios-dir", str(root), "--output", str(output),
                                "--checkpoint", str(checkpoint), "--candidates", str(len(scores)), "--seed", "42", *extra]), \
             patch("pandion.geographic_ppo.load_geographic_split", side_effect=lambda split, *_a, **_k: family["scenarios"][split]), \
             patch("pandion.geographic_ppo.train_geographic_ppo", side_effect=fake_train), \
             patch("pandion.geographic_ppo.evaluate_geographic_policy",
                   side_effect=[[{"final_burned_ha": score, "drops_count": 0}] for score in scores]):
            main()
        return checkpoint, json.loads(output.read_text())

    def test_the_selected_candidate_owns_the_best_checkpoint(self):
        """RL-03: a later, worse candidate used to overwrite the ``.best`` file bound to the report."""
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        for scores, winner in (((1.0, 2.0), 0), ((2.0, 1.0), 1), ((1.0,), 0)):
            with self.subTest(scores=scores), tempfile.TemporaryDirectory() as temp:
                trained = []
                checkpoint, report = self._select(Path(temp), "--eval-every", "1", scores=scores, trained=trained)
                best = Path(f"{checkpoint}.best")
                self.assertEqual(report["selected_seed"], 42 + winner)
                for path in (checkpoint, best):
                    self.assertEqual(torch.load(path, weights_only=True)["weight"].item(), float(winner))
                self.assertEqual(report["artifact"]["best_checkpoint_sha256"], hashlib.sha256(best.read_bytes()).hexdigest())
                self.assertEqual(len(set(trained)), len(scores))
                if len(scores) == 1:
                    self.assertEqual(trained, [checkpoint])

    def test_a_best_checkpoint_of_an_earlier_run_is_not_bound(self):
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        with tempfile.TemporaryDirectory() as temp:
            stale = Path(temp) / "policy.pt.best"
            stale.write_bytes(b"earlier run")
            _, report = self._select(Path(temp), scores=(1.0,), trained=[])
            self.assertNotIn("best_checkpoint_sha256", report["artifact"])
            self.assertEqual(stale.read_bytes(), b"earlier run")

    def test_dataset_errors_are_visible(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(FileNotFoundError, str(root / "development")):
                load_geographic_split("development", root)
            (root / "development").mkdir()
            with self.assertRaisesRegex(ValueError, "no scenario JSON"):
                load_geographic_split("development", root)
            (root / "development" / "bad.json").write_text("{")
            (root / "manifest.json").write_text(json.dumps({"scenarios": {"development": []}}))
            with self.assertRaisesRegex(ValueError, "Invalid scenario JSON"):
                load_geographic_split("development", root)

    def test_explicit_synthetic_family_load_and_integrity(self):
        from pandion.geographic_family import build_geographic_family
        family = build_geographic_family(num_dev=1, num_val=1, num_res=2, synthetic=True)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "manifest.json").write_text(json.dumps(family["manifest"]))
            for split, scenarios in family["scenarios"].items():
                (root / split).mkdir()
                for scenario in scenarios:
                    (root / split / f"{scenario['scenario_id']}.json").write_text(json.dumps(scenario))
            with self.assertRaisesRegex(ValueError, "Unexpected or unregistered source provenance"):
                load_geographic_split("development", root)
            loaded = load_geographic_split("development", root, synthetic=True)
            self.assertEqual(loaded[0]["source_kind"], "synthetic_fixture")
            path = next((root / "development").glob("*.json"))
            original = json.loads(path.read_text())
            damaged = dict(original)
            damaged["scenario_hash"] = "0" * 64
            path.write_text(json.dumps(damaged))
            with self.assertRaisesRegex(ValueError, "embedded or manifest hash mismatch"):
                load_geographic_split("development", root, synthetic=True)

            damaged = dict(original)
            damaged["split"] = "validation"
            path.write_text(json.dumps(damaged))
            with self.assertRaisesRegex(ValueError, "split/activation"):
                load_geographic_split("development", root, synthetic=True)
            damaged["split"] = "development"
            damaged["activation_id"] = "EMSR590"
            path.write_text(json.dumps(damaged))
            with self.assertRaisesRegex(ValueError, "split/activation"):
                load_geographic_split("development", root, synthetic=True)

            damaged = json.loads(json.dumps(original))
            damaged["source_kind"] = "copernicus_cems"
            damaged["provenance"]["source_zip_sha256"] = "f" * 64
            from pandion.geographic_family import canonical_hash
            damaged["scenario_hash"] = canonical_hash({k: v for k, v in damaged.items() if k != "scenario_hash"})
            manifest = json.loads((root / "manifest.json").read_text())
            entry = manifest["scenarios"]["development"][0]
            entry["source_kind"] = "copernicus_cems"
            entry["source_zip_sha256"] = "f" * 64
            entry["hash"] = damaged["scenario_hash"]
            (root / "manifest.json").write_text(json.dumps(manifest))
            path.write_text(json.dumps(damaged))
            with self.assertRaisesRegex(ValueError, "unregistered source provenance"):
                load_geographic_split("development", root, synthetic=False)


class TestGeographicPPO(unittest.TestCase):
    def setUp(self):
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        random.seed(42)
        torch.manual_seed(42)
        fixture = build_synthetic_cems_fixture("EMSR578", utm_zone=31, rows=25, cols=25)
        self.scenario = generate_geographic_scenario(
            fixture,
            index=0,
            split="development",
            window_rows=15,
            window_cols=15,
            horizon_s=300.0,
        )

    def test_load_geographic_split(self):
        from pandion.geographic_family import build_geographic_family
        family = build_geographic_family(num_dev=1, num_val=1, num_res=2, synthetic=True)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "manifest.json").write_text(json.dumps(family["manifest"]))
            for split, scenarios in family["scenarios"].items():
                (root / split).mkdir()
                for scenario in scenarios:
                    (root / split / f"{scenario['scenario_id']}.json").write_text(json.dumps(scenario))
            scenarios = load_geographic_split("development", root, synthetic=True)
            self.assertEqual(len(scenarios), 1)
            self.assertIn("grid", scenarios[0])
            self.assertIn("fire", scenarios[0])

    def test_returns_and_advantages(self):
        rewards = [-1.0, -0.5, 2.0]
        values = [-0.8, -0.4, 1.5]
        ret, adv = returns_and_advantages(rewards, values, gamma=0.9)
        self.assertEqual(len(ret), 3)
        self.assertEqual(len(adv), 3)
        self.assertTrue(torch.isfinite(ret).all())
        self.assertTrue(torch.isfinite(adv).all())

    def test_rollout_and_ppo_update(self):
        model = SpatialActorCritic(
            grid_rows=15,
            grid_cols=15,
            action_dim=len(TACTICAL_ACTION_NAMES),
            recurrent=True,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        records, metrics = rollout_geographic(model, self.scenario, deterministic=False)
        self.assertGreater(len(records), 0)
        self.assertEqual(metrics["rejected_orders"], 0)
        self.assertIn("final_burned_ha", metrics)

        loss = ppo_update_geographic(model, optimizer, records)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))

    def test_reward_reference_sums_to_reference_minus_policy_final_area(self):
        from pandion.geographic_integrated import run_geographic_integrated
        # 40x40 fixture with a 3600 s horizon: the fire spreads, so the reference differs from the policy.
        fixture = build_synthetic_cems_fixture("EMSR578", rows=40, cols=40)
        scenario = generate_geographic_scenario(fixture, index=0, split="development",
                                                window_rows=12, window_cols=12, horizon_s=3600.0)
        torch.manual_seed(1)
        model = SpatialActorCritic(grid_rows=12, grid_cols=12, action_dim=len(TACTICAL_ACTION_NAMES),
                                   recurrent=True)
        records, metrics = rollout_geographic(model, scenario, deterministic=True,
                                              drop_bonus_per_cell=0, reward_reference="heuristic")
        heuristic_final = run_geographic_integrated(scenario, "heuristic")["outcomes"]["final_burned_ha"]
        self.assertGreater(abs(heuristic_final - metrics["final_burned_ha"]), 0.5)
        self.assertAlmostEqual(sum(r["reward"] for r in records),
                               heuristic_final - metrics["final_burned_ha"], delta=1e-4)

    def test_ppo_update_accumulation_equals_batched_loss(self):
        import copy
        for recurrent in (True, False):
            torch.manual_seed(0)
            model = SpatialActorCritic(grid_rows=15, grid_cols=15, action_dim=len(TACTICAL_ACTION_NAMES),
                                       recurrent=recurrent)
            episodes = [rollout_geographic(model, self.scenario)[0] for _ in range(2)]
            accumulated = copy.deepcopy(model)
            ppo_update_geographic(accumulated, torch.optim.SGD(accumulated.parameters(), lr=0.0), episodes)
            batched = copy.deepcopy(model)
            parts = []
            for ep in episodes:
                inputs = tuple(torch.stack(x) for x in zip(*(r["inputs"] for r in ep)))
                lp, ent, val = batched.evaluate_actions(*inputs, torch.stack([r["mask"] for r in ep]),
                                                        torch.stack([r["action"] for r in ep]))
                parts.append((lp, ent, val, ep))
            lp = torch.cat([p[0] for p in parts]); ent = torch.cat([p[1] for p in parts])
            val = torch.cat([p[2] for p in parts]); flat = [r for p in parts for r in p[3]]
            old = torch.stack([r["log_prob"] for r in flat]); ret = torch.stack([r["return"] for r in flat])
            adv = torch.stack([r["advantage"] for r in flat])
            ratio = (lp - old).exp()
            loss = (-torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                    + 0.5 * ((val - ret) ** 2).mean() - 0.01 * ent.mean())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(batched.parameters(), max_norm=0.5)
            for a, b in zip(accumulated.parameters(), batched.parameters()):
                torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)

    def kl_test_update(self, episode_lengths, **kwargs):
        # A fixed log ratio of 1 in the first episode and 0 in the second.
        model = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(model.weight)

        def evaluate_actions(inputs, masks, actions):
            zeros = model(inputs).squeeze(-1)
            return zeros, zeros, zeros

        model.evaluate_actions = evaluate_actions
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        episodes = [[{
            "inputs": (torch.zeros(1),), "mask": torch.tensor([True]), "action": torch.tensor(0),
            "log_prob": torch.tensor(old), "return": torch.tensor(0.0), "advantage": torch.tensor(0.0),
        } for _ in range(length)] for length, old in zip(episode_lengths, (-1.0, 0.0))]
        with patch.object(optimizer, "step", wraps=optimizer.step) as step:
            ppo_update_geographic(model, optimizer, episodes, epochs=3, target_kl=0.1, **kwargs)
        return step.call_count

    def test_kl_early_stop_weights_samples_from_unequal_episodes(self):
        # Per-episode averaging would give (e - 2) / 2 > 0.15 and stop after one epoch.
        self.assertEqual(self.kl_test_update((1, 60)), 3)

    def test_kl_early_stop_unchanged_for_equal_episode_lengths(self):
        self.assertEqual(self.kl_test_update((2, 2)), 1)

    def test_kl_diagnostics_report_the_last_epoch(self):
        for lengths, samples, epochs, stopped, kl in (
            ((1, 60), 61, 3, False, (math.e - 2) / 61),
            ((2, 2), 4, 1, True, (math.e - 2) / 2),
        ):
            with self.subTest(lengths=lengths):
                diagnostics = {}
                self.kl_test_update(lengths, diagnostics=diagnostics)
                self.assertAlmostEqual(diagnostics["approx_kl"], kl)
                self.assertEqual(diagnostics["kl_samples"], samples)
                self.assertEqual(diagnostics["epochs_run"], epochs)
                self.assertIs(diagnostics["stopped_early"], stopped)

    def test_gae_limits_match_monte_carlo_and_td(self):
        rewards, values, gamma = [1.0, -2.0, 0.5], [0.3, -0.1, 0.2], 0.9
        mc_ret, mc_adv = returns_and_advantages(rewards, values, gamma, normalize=False)
        ret1, adv1 = returns_and_advantages(rewards, values, gamma, gae_lambda=1.0, normalize=False)
        torch.testing.assert_close(adv1, mc_adv)
        torch.testing.assert_close(ret1, mc_ret)
        _, adv0 = returns_and_advantages(rewards, values, gamma, gae_lambda=0.0, normalize=False)
        expected = [rewards[0] + gamma * values[1] - values[0], rewards[1] + gamma * values[2] - values[1],
                    rewards[2] - values[2]]
        torch.testing.assert_close(adv0, torch.tensor(expected))

    def test_reward_scaler_tracks_discounted_return_std(self):
        scaler = RewardScaler(gamma=0.0)
        self.assertEqual(scaler.scale, 1.0)
        scaler.update([2.0, -2.0, 2.0, -2.0])
        self.assertAlmostEqual(scaler.scale, 0.5, places=6)

    def test_multi_epoch_minibatch_update_with_gae_and_scaling(self):
        torch.manual_seed(0)
        random.seed(0)
        model, losses = train_geographic_ppo([self.scenario], updates=2, episodes_per_update=2,
                                             recurrent=True, ppo_epochs=3, minibatches=2, gae_lambda=0.95,
                                             reward_scaling=True, target_kl=0.05)
        self.assertEqual(len(losses), 2)
        self.assertTrue(all(torch.isfinite(torch.tensor(l)) for l in losses))

    def test_gamma_reaches_returns_in_rollouts_and_reward_scaling(self):
        import pandion.geographic_ppo as ppo
        seen = []
        original = ppo.returns_and_advantages

        def spy(rewards, values, gamma=0.99, **kwargs):
            seen.append(gamma)
            return original(rewards, values, gamma, **kwargs)

        for gamma in (1.0, 0.9):
            seen.clear()
            torch.manual_seed(0)
            random.seed(0)
            with patch.object(ppo, "returns_and_advantages", spy):
                _, losses = train_geographic_ppo([self.scenario], updates=1, episodes_per_update=2,
                                                 reward_scaling=True, gamma=gamma)
            self.assertTrue(seen)
            self.assertEqual(set(seen), {gamma})
            self.assertTrue(all(torch.isfinite(torch.tensor(l)) for l in losses))

    def test_training_default_is_undiscounted(self):
        import inspect
        self.assertEqual(inspect.signature(train_geographic_ppo).parameters["gamma"].default, 1.0)

    def test_with_fleet_rehashes_copies(self):
        from pandion.geographic_ppo import with_fleet
        from pandion.geographic_family import canonical_hash
        self.assertIs(with_fleet([self.scenario], 1)[0], self.scenario)
        two = with_fleet([self.scenario], 2)[0]
        self.assertEqual(two["aircraft"]["fleet_size"], 2)
        self.assertNotIn("fleet_size", self.scenario["aircraft"])
        self.assertEqual(two["scenario_hash"], canonical_hash({k: v for k, v in two.items() if k != "scenario_hash"}))

    def test_skip_forced_keeps_total_reward_and_drops_single_action_steps(self):
        torch.manual_seed(0)
        model = SpatialActorCritic(grid_rows=15, grid_cols=15, action_dim=len(TACTICAL_ACTION_NAMES), recurrent=True)
        full, full_metrics = rollout_geographic(model, self.scenario, deterministic=True)
        torch.manual_seed(0)
        skipped, skip_metrics = rollout_geographic(model, self.scenario, deterministic=True, skip_forced=True)
        self.assertTrue(all(int(r["mask"].sum()) > 1 for r in skipped))
        self.assertLessEqual(len(skipped), len(full))
        self.assertAlmostEqual(sum(r["reward"] for r in skipped), skip_metrics["total_reward"], places=4)

    def test_rollout_workers_match_independent_of_worker_count(self):
        results = []
        for workers in (2, 3):
            random.seed(0)
            torch.manual_seed(0)
            _, losses = train_geographic_ppo([self.scenario], updates=1, episodes_per_update=3,
                                             rollout_workers=workers, gae_lambda=0.95, reward_scaling=True)
            results.append(losses)
        self.assertEqual(results[0], results[1])

    def test_periodic_selection_restores_best_weights(self):
        import tempfile
        torch.manual_seed(0)
        random.seed(0)
        history = []
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = f"{tmp}/model.pt"
            model, _ = train_geographic_ppo([self.scenario], updates=3, episodes_per_update=1,
                                            selection_scenarios=[self.scenario], eval_every=1,
                                            history=history, checkpoint_path=checkpoint)
            self.assertEqual([h["update"] for h in history], [1, 2, 3])
            best = min(h["mean_final_burned_ha"] for h in history)
            self.assertEqual(sum(h["best"] for h in history if h["mean_final_burned_ha"] == best) >= 1, True)
            saved = torch.load(f"{checkpoint}.best", weights_only=True)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, saved[key])
            _, metrics = rollout_geographic(model, self.scenario, deterministic=True)
            self.assertAlmostEqual(metrics["final_burned_ha"], best, places=4)

    def test_turned_fires_are_kept_only_until_their_update(self):
        import gc
        import weakref
        from pandion.augmentation import augment_scenario

        class Case(dict):
            """A scenario that can tell whether it is still in memory."""

        turned, most = [], 0

        def turn(scenario, t):
            nonlocal most
            case = Case(augment_scenario(scenario, t))
            turned.append(weakref.ref(case))
            gc.collect()
            most = max(most, sum(ref() is not None for ref in turned))
            return case

        random.seed(3)
        torch.manual_seed(0)
        with patch("pandion.augmentation.augment_scenario", turn):
            train_geographic_ppo([self.scenario], updates=6, episodes_per_update=2, augment=True)
        self.assertGreater(len(turned), 6)
        self.assertLessEqual(most, 4)  # the fires of two updates

    def test_a_fire_turned_ahead_is_not_turned_again(self):
        from pandion.augmentation import augment_scenario
        turned = []

        def turn(scenario, t):
            turned.append(t)
            return augment_scenario(scenario, t)

        random.seed(3)
        torch.manual_seed(0)
        with patch("pandion.augmentation.augment_scenario", turn):
            train_geographic_ppo([self.scenario], updates=3, episodes_per_update=2, augment=True, rollout_workers=2,
                                 input_mode="cells", gamma=1.0, vine_states=1, vine_actions=2, skip_forced=True)
        self.assertLessEqual(len(turned), 6)

    def test_batched_training_combines_augmentation_slots_and_best_selection(self):
        from pandion.geographic_ppo import with_fleet
        from pandion.geographic_rollouts import rollout_geographic_batch
        real = rollout_geographic_batch
        calls = []

        def collect(*args, **kwargs):
            calls.append((kwargs.get("deterministic", False), kwargs["skip_forced"],
                          kwargs["drop_bonus_per_cell"], kwargs["backend"]))
            return real(*args, **kwargs)

        scenarios = with_fleet([self.scenario], 2)
        for workers in (0, 2):
            with self.subTest(workers=workers), tempfile.TemporaryDirectory() as tmp:
                calls.clear()
                history = []
                checkpoint = Path(tmp) / "model.pt"
                with patch("pandion.geographic_rollouts.rollout_geographic_batch", side_effect=collect):
                    model, losses = train_geographic_ppo(
                        scenarios, updates=2, episodes_per_update=2,
                        input_mode="cells", action_mode="parametric", slot_features=True,
                        augment=True, skip_forced=True, drop_bonus_per_cell=0,
                        rollout_envs=2, rollout_workers=workers, gae_lambda=.95,
                        reward_scaling=True, selection_scenarios=scenarios,
                        eval_every=1, history=history, checkpoint_path=checkpoint)
                self.assertEqual([c[0] for c in calls], [False, True, False, True])
                self.assertTrue(all(c[1] and c[2] == 0 for c in calls))
                self.assertTrue(all(c[3] is calls[0][3] for c in calls))
                self.assertTrue(calls[0][3].closed)
                self.assertTrue(all(not p.is_alive() for p in calls[0][3].processes))
                self.assertEqual([h["update"] for h in history], [1, 2])
                self.assertTrue(model.slot_raw_features)
                self.assertTrue(all(math.isfinite(loss) for loss in losses))
                saved = torch.load(f"{checkpoint}.best", weights_only=True)
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, saved[key], rtol=0, atol=0)

    def test_holdout_evaluation_reports_policy_and_baselines(self):
        from pandion.geographic_ppo import holdout_evaluation
        torch.manual_seed(0)
        model = SpatialActorCritic(grid_rows=15, grid_cols=15, action_dim=len(TACTICAL_ACTION_NAMES), recurrent=True)
        report = holdout_evaluation(model, [self.scenario])
        self.assertEqual(report["scenarios"], 1)
        self.assertEqual(set(report["baselines_mean_ha"]),
                         {"no_intervention", "heuristic", "containment_heuristic", "hold_aware_heuristic",
                          "random_valid_mean"})
        row = report["rows"][0]
        self.assertEqual(report["policy_mean_ha"], row["policy_ha"])
        self.assertGreaterEqual(row["no_intervention_ha"], row["heuristic_ha"])

    def test_entropy_schedule_decays_linearly(self):
        from unittest.mock import patch
        seen = []
        real = ppo_update_geographic
        def spy(*args, **kwargs):
            seen.append(kwargs["entropy_coef"])
            return real(*args, **kwargs)
        with patch("pandion.geographic_ppo.ppo_update_geographic", side_effect=spy):
            train_geographic_ppo([self.scenario], updates=3, episodes_per_update=1,
                                 entropy_coef=0.05, entropy_coef_final=0.01)
        self.assertEqual([round(x, 6) for x in seen], [0.05, 0.03, 0.01])

    def test_more_epochs_move_weights_further(self):
        import copy
        torch.manual_seed(0)
        model = SpatialActorCritic(grid_rows=15, grid_cols=15, action_dim=len(TACTICAL_ACTION_NAMES), recurrent=True)
        episodes = [rollout_geographic(model, self.scenario)[0] for _ in range(2)]
        moved = []
        for epochs in (1, 4):
            m = copy.deepcopy(model)
            ppo_update_geographic(m, torch.optim.Adam(m.parameters(), lr=1e-3), episodes, epochs=epochs)
            moved.append(sum(float((a - b).abs().sum()) for a, b in zip(m.parameters(), model.parameters())))
        self.assertGreater(moved[1], moved[0])

    def test_train_geographic_ppo_single_update(self):
        model, losses = train_geographic_ppo(
            [self.scenario],
            updates=1,
            episodes_per_update=1,
            recurrent=True,
        )
        self.assertEqual(len(losses), 1)
        self.assertTrue(torch.isfinite(torch.tensor(losses[0])))

    def test_missing_resume_checkpoint_fails_instead_of_starting_fresh(self):
        with tempfile.TemporaryDirectory() as temp:
            for invalid in (Path(temp) / "missing.pt", Path(temp)):
                with self.subTest(checkpoint=invalid), self.assertRaisesRegex(
                    FileNotFoundError, "Resume checkpoint file not found"
                ):
                    train_geographic_ppo([self.scenario], updates=0, resume_checkpoint=invalid)

    def test_resume_restores_raw_state_dict_exactly_without_updates(self):
        model = SpatialActorCritic(
            grid_rows=15,
            grid_cols=15,
            action_dim=len(TACTICAL_ACTION_NAMES),
            recurrent=True,
        )
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "weights.pt"
            torch.save(model.state_dict(), checkpoint)
            resumed, losses = train_geographic_ppo(
                [self.scenario], updates=0, recurrent=True, resume_checkpoint=checkpoint
            )
            self.assertEqual(losses, [])
            self.assertEqual(model.state_dict().keys(), resumed.state_dict().keys())
            for name, expected in model.state_dict().items():
                self.assertTrue(torch.equal(expected, resumed.state_dict()[name]), name)

    def test_smoke_cli_trains_saves_and_reloads_reproducibly(self):
        from pandion.geographic_family import build_synthetic_cems_fixture
        from pandion.geographic_ppo import main

        fixture = build_synthetic_cems_fixture("EMSR578", rows=25, cols=25)
        scenarios = [
            generate_geographic_scenario(
                fixture,
                index=index,
                split="development",
                window_rows=15,
                window_cols=15,
                horizon_s=300.0,
            )
            for index in range(2)
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            outputs = []
            for run_idx in range(2):
                output = root / f"smoke-{run_idx}.json"
                checkpoint = root / f"smoke-{run_idx}.pt"
                with patch("sys.argv", [
                    "geographic_ppo", "--smoke", "--synthetic",
                    "--scenarios-dir", str(root), "--output", str(output),
                    "--checkpoint", str(checkpoint), "--seed", "137",
                ]), patch("pandion.geographic_ppo.load_geographic_split", return_value=scenarios) as loader:
                    main()
                loader.assert_called_once_with("development", root, synthetic=True)
                report = json.loads(output.read_text())
                self.assertEqual(report["seed"], 137)
                self.assertEqual(
                    [row["scenario_id"] for row in report["dataset"]["splits"]["development"]],
                    [scenario["scenario_id"] for scenario in scenarios],
                )
                self.assertTrue(math.isfinite(report["loss"]))
                (diagnostics,) = report["update_diagnostics"]
                self.assertGreater(diagnostics["kl_samples"], 0)
                self.assertAlmostEqual(diagnostics["approx_kl"], 0.0)
                self.assertEqual(diagnostics["epochs_run"], 1)
                self.assertFalse(diagnostics["stopped_early"])
                self.assertEqual(report["evaluation_metrics"]["rejected_orders"], 0)
                self.assertTrue(checkpoint.is_file())
                state = torch.load(checkpoint, weights_only=True, map_location="cpu")
                self.assertTrue(state)
                self.assertTrue(all(torch.isfinite(value).all() for value in state.values()))

                reloaded = SpatialActorCritic(
                    grid_rows=15,
                    grid_cols=15,
                    action_dim=len(TACTICAL_ACTION_NAMES),
                    recurrent=True,
                )
                reloaded.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
                _, reloaded_metrics = rollout_geographic(reloaded, scenarios[0], deterministic=True)
                self.assertEqual(reloaded_metrics, report["evaluation_metrics"])
                outputs.append((report["loss"], report["evaluation_metrics"], state))

            self.assertEqual(outputs[0][0], outputs[1][0])
            self.assertEqual(outputs[0][1], outputs[1][1])
            for name in outputs[0][2]:
                self.assertTrue(torch.equal(outputs[0][2][name], outputs[1][2][name]), name)


    def test_select_cli_chooses_weights_on_selection_incidents(self):
        from pandion.geographic_family import build_synthetic_cems_fixture
        from pandion.geographic_ppo import main

        fixture = build_synthetic_cems_fixture("EMSR578", rows=25, cols=25)
        scenarios = []
        for index, activation in enumerate(("EMSR578", "EMSR578", "EMSR583", "EMSR625_AOI01")):
            scenario = generate_geographic_scenario(fixture, index=index, split="development", window_rows=15,
                                                    window_cols=15, horizon_s=300.0)
            scenario["activation_id"] = activation
            scenarios.append(scenario)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "select.json"
            with patch("sys.argv", [
                "geographic_ppo", "--select", "--synthetic", "--candidates", "1", "--updates", "1",
                "--scenarios-dir", str(root), "--output", str(output), "--seed", "7",
                "--selection-activations", "EMSR583", "--holdout-activation", "EMSR625_AOI01",
            ]), patch("pandion.geographic_ppo.load_geographic_split", return_value=scenarios) as loader:
                main()
            # The validation split is never loaded: selection uses the named development incident.
            loader.assert_called_once_with("development", root, synthetic=True)
            report = json.loads(output.read_text())
            splits = report["dataset"]["splits"]
            self.assertNotIn("validation", splits)
            self.assertEqual({row["activation_id"] for row in splits["development"]}, {"EMSR578"})
            self.assertEqual([row["activation_id"] for row in splits["selection"]], ["EMSR583"])
            self.assertEqual([row["activation_id"] for row in splits["holdout"]], ["EMSR625_AOI01"])
            self.assertEqual(report["selection_activations"], ["EMSR583"])
            self.assertEqual(report["holdout"]["scenarios"], 1)

    def test_excluded_incidents_never_reach_training(self):
        from pandion.geographic_family import build_synthetic_cems_fixture
        from pandion.geographic_ppo import main

        fixture = build_synthetic_cems_fixture("EMSR578", rows=25, cols=25)
        scenarios = []
        for index, activation in enumerate(("EMSR578", "EMSR583", "EMSR625_AOI01", "EMSR900_AOI01", "EMSR900_AOI02")):
            scenario = generate_geographic_scenario(fixture, index=index, split="development", window_rows=15,
                                                    window_cols=15, horizon_s=300.0)
            scenario["activation_id"] = activation
            scenarios.append(scenario)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "select.json"

            def run(*excluded):
                with patch("sys.argv", [
                    "geographic_ppo", "--select", "--synthetic", "--candidates", "1", "--updates", "1",
                    "--scenarios-dir", str(root), "--output", str(output), "--seed", "7", "--selection-activations", "EMSR583",
                    "--holdout-activation", "EMSR625_AOI01", "--exclude-activations", *excluded,
                ]), patch("pandion.geographic_ppo.load_geographic_split", return_value=scenarios):
                    main()

            run("EMSR900")
            report = json.loads(output.read_text())
            splits = {name: {row["activation_id"] for row in rows} for name, rows in report["dataset"]["splits"].items()}
            self.assertEqual(splits, {"development": {"EMSR578"}, "selection": {"EMSR583"}, "holdout": {"EMSR625_AOI01"}})
            self.assertEqual(report["excluded_activations"], ["EMSR900"])
            for already_out in ("EMSR583", "EMSR999"):
                with self.assertRaisesRegex(ValueError, "must split the development set"):
                    run(already_out)

if __name__ == "__main__":
    unittest.main()
