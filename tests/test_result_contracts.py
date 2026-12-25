"""Regression cases for published results and interrupted file writes."""

from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pandion import headline_eval, policy_artifact
from pandion.geographic_integrated import run_geographic_integrated
from pandion.model import HAS_TORCH
from tests.test_water_on_burning import corridor


class GeographicResultTests(unittest.TestCase):
    def test_drop_still_in_transit_at_horizon_spends_no_water(self):
        scenario = corridor()
        scenario["fire"]["horizon_s"] = 20
        scenario["aircraft"].update(initial_position_utm=[0, 0], cruise_speed_m_s=2)
        replay = run_geographic_integrated(
            scenario, "no_intervention", _actions=[{"type": "DROP", "target_m": [100, 0]}],
        )
        self.assertEqual(replay["drops"], [])
        self.assertEqual(replay["aircraft_metrics"]["total_water_dropped_l"], 0)
        self.assertEqual(replay["aircraft_metrics"]["total_flight_distance_km"], 0.04)
        self.assertEqual(replay["aircraft_track"][-1], {"time_s": 20, "position_m": [40, 0]})
        decision = replay["decisions"][0]
        self.assertEqual(decision["completed_at_s"], 50)
        self.assertEqual(decision["aircraft_water_l"], 6137)

    def test_nonburnable_cell_in_mapped_perimeter_counts_without_spreading(self):
        scenario = corridor()
        scenario["fire"]["fuel_grid"] = [[91, 102]]
        replay = run_geographic_integrated(scenario, "no_intervention")
        self.assertEqual(replay["outcomes"], {
            "initial_burned_ha": 1.0, "final_burned_ha": 1.0,
            "net_expansion_ha": 0.0, "burned_cells_count": 1,
        })
        self.assertEqual(replay["arrival_time_s"], [[0.0, None]])
        self.assertEqual(replay["burnout_time_s"], [[0.0, None]])


class ForcingEndpointTests(unittest.TestCase):
    def test_arrival_exactly_at_horizon_counts_and_uses_last_weather(self):
        from pandion.environment import DEFAULT_MOISTURE, SCHEMA_VERSION
        from pyretechnics import surface_fire

        scenario = corridor()
        scenario["fire"]["horizon_s"] = 100
        late_wind = [4.0, 0.0]
        scenario["environment"] = {
            "schema_version": SCHEMA_VERSION, "weather_mode": "synthetic_intervals",
            "forcing": [
                {"start_s": a, "end_s": b, "available_at_s": a,
                 "midflame_wind_to_m_s": wind, "moisture": DEFAULT_MOISTURE}
                for a, b, wind in ((0, 50, [0.0, 0.0]), (50, 100, late_wind))
            ],
        }
        direction = surface_fire.calc_surface_fire_behavior_in_direction

        def metre_per_second(behaviour, vector):
            return {**direction(behaviour, vector), "spread_rate": 60.0}

        # Isolate the time boundary from numerical rounding in the fire library.
        constant_late = corridor()
        constant_late["fire"].update(horizon_s=100, wind_to_m_s=late_wind)
        with patch.object(surface_fire, "calc_surface_fire_behavior_in_direction", metre_per_second):
            changing = run_geographic_integrated(scenario, "no_intervention")
            constant = run_geographic_integrated(constant_late, "no_intervention")
        self.assertEqual(changing["arrival_time_s"], [[0.0, 100.0]])
        self.assertEqual(changing["affected_area_ha"], 2.0)
        self.assertGreater(changing["burnout_time_s"][0][1], 100)
        self.assertEqual(changing["burnout_time_s"][0][1], constant["burnout_time_s"][0][1])

    def test_station_series_cannot_end_before_the_fire_horizon(self):
        from pandion.environment import build_station_environment
        from tests.test_environment import fixture

        scenario, audit = fixture()
        for variable in audit["variables"].values():
            variable["records"].pop()
        with self.assertRaises(ValueError):
            build_station_environment(scenario, audit)


class ObservationAndRewardTests(unittest.TestCase):
    def test_late_old_capture_does_not_replace_newer_fire_information(self):
        from pandion.observation import build_reports, observe

        schedule = [
            {"source_id": "new", "observed_at_s": 200, "available_at_s": 220, "coverage_cells": [[0, 0]]},
            {"source_id": "old", "observed_at_s": 100, "available_at_s": 230, "coverage_cells": [[0, 0]]},
        ]
        reports = build_reports([[150]], schedule)
        cell = observe(reports, 230, 1, 1)["cells"][0][0]
        self.assertEqual(cell, {"fire_detected": True, "observed_at_s": 200, "age_s": 30, "source_id": "new"})

    def test_drop_bonus_is_paid_once_and_refill_does_not_repeat_it(self):
        from pandion.geographic_training_env import GeographicTrainingEnv

        scenario = corridor()
        scenario["fire"]["horizon_s"] = 121
        scenario["aircraft"]["initial_position_utm"] = [100, 0]
        env = GeographicTrainingEnv(scenario, drop_bonus_per_cell=0.25)
        env.reset()
        _, drop_reward, done, _ = env.step({"type": "DROP", "target_m": [100, 0]})
        self.assertFalse(done)
        _, refill_reward, done, _ = env.step({"type": "RETURN_TO_REFILL"})
        self.assertFalse(done)
        _, hold_reward, _, _ = env.step({"type": "HOLD"})
        self.assertEqual((drop_reward, refill_reward, hold_reward), (0.25, 0.0, 0.0))


class HeadlinePairingTests(unittest.TestCase):
    def test_duplicate_scenario_cannot_silently_disappear_from_pairing(self):
        row = {"scenario_id": "invented", "heuristic": 7, "seed_a": 5}
        evaluation = {"holdout": {"rows": [row, {**row, "seed_a": 1}]}}
        with self.assertRaises(ValueError):
            headline_eval._merge_rows([(Path("evaluation.json"), evaluation)], "holdout")

    def test_conflicting_reference_cannot_silently_change_paired_difference(self):
        row = {"scenario_id": "invented", "activation_id": "example"}
        first = {"holdout": {"rows": [{**row, "heuristic": 7, "seed_a": 5}]}}
        second = {"holdout": {"rows": [{**row, "heuristic": 6, "seed_b": 4}]}}
        with self.assertRaises(ValueError):
            headline_eval._merge_rows([(Path("first.json"), first), (Path("second.json"), second)], "holdout")

    def test_repeated_seed_label_cannot_give_that_seed_more_weight(self):
        with TemporaryDirectory() as temporary:
            source, output = (Path(temporary) / name for name in ("evaluation.json", "summary.json"))
            rows = [{"scenario_id": "invented", "heuristic": 7, "hold_aware_heuristic": 7,
                     "seed_a": 1, "seed_b": 9}]
            source.write_text(json.dumps({split: {"rows": rows} for split in headline_eval.SETS}))
            output.write_bytes(b"previous summary")
            argv = ["summarize", "--evaluation", str(source), "--output", str(output)]
            with self.assertRaises(ValueError):
                headline_eval.main([*argv, "--policy", "group=seed_a,seed_a,seed_b"])
            self.assertEqual(output.read_bytes(), b"previous summary")


class AnalysisContractTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_choice_rank_uses_other_cells_and_splits_ties(self):
        import numpy as np

        describe = import_module("experiments.what-networks-do.describe")
        # Of four alternatives on the first trait, one is below and two tie.
        # On the second trait all alternatives are below the chosen cell.
        values = np.array([[10, 4], [10, 0], [5, 1], [10, 2], [12, 3]])
        self.assertEqual(describe.rank(values, 0), [0.5, 1.0])

    def test_network_and_rule_comparison_refuses_same_ids_in_different_order(self):
        from experiments.rules import against_networks

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            recorded = root / "geographic-free-water-20261126"
            recorded.mkdir()
            stage = root / "design"
            stage.mkdir()
            rows = [{"id": name, "group": "synthetic-incident", "growth": 2, "ha": area}
                    for name, area in (("a", 3), ("b", 11))]
            for seed in range(1, 4):
                (recorded / f"flown_v{seed}.json").write_text(json.dumps(rows))
            for name in ("finish_urgent_heuristic", "finish_dimmest_heuristic", "direct"):
                flights = rows[::-1] if name == "direct" else rows
                (stage / f"{name}.json").write_text(json.dumps(flights))
            scenarios = [{"scenario_id": row["id"]} for row in rows]
            with patch.object(against_networks.common, "load_stage", return_value=scenarios):
                with self.assertRaises(SystemExit):
                    against_networks.development(root, root, ("design",))


class PublicationTests(unittest.TestCase):
    def test_failed_first_publication_removes_its_new_companion(self):
        with TemporaryDirectory() as temporary:
            primary = Path(temporary) / "summary.json"
            companion = primary.with_suffix(".html")
            replace = Path.replace

            def interrupt(stage, target):
                if target == primary.resolve():
                    raise OSError("publication interrupted")
                return replace(stage, target)

            with patch.object(Path, "replace", interrupt), self.assertRaises(OSError):
                policy_artifact.write_with_companion(primary, b"{}", companion, "new page")
            self.assertEqual(list(primary.parent.iterdir()), [])

    def test_directory_publication_preserves_data_created_while_staging(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "family"
            with patch.object(Path, "replace") as rename:
                with self.assertRaises(FileExistsError), policy_artifact.staged_directory(output) as stage:
                    (stage / "scenario.json").write_text("{}")
                    output.mkdir()
                    (output / "other.json").write_bytes(b"other writer")
                rename.assert_not_called()
            self.assertEqual((output / "other.json").read_bytes(), b"other writer")
            self.assertEqual(list(output.iterdir()), [output / "other.json"])
            self.assertEqual(list(output.parent.iterdir()), [output])


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TrainingContinuationTests(unittest.TestCase):
    def test_incompatible_state_version_is_refused_without_replacing_file(self):
        import torch

        from pandion.training_state import TrainingState

        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "state.pt"
            TrainingState(path, 1, {}, resume=False).save({"update": 4})
            state = torch.load(path, weights_only=True, map_location="cpu")
            state["schema_version"] = "future-training-state"
            torch.save(state, path)
            previous = path.read_bytes()
            with self.assertRaises(ValueError):
                TrainingState(path, 1, {}, resume=True)
            self.assertEqual(path.read_bytes(), previous)

    def test_replacing_pixels_under_same_manifest_invalidates_resumption(self):
        import torch

        from pandion.training_state import TrainingState, training_identity

        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            path = folder / "state.pt"
            image = folder / "image.npy"
            image.write_bytes(b"synthetic pixels")
            manifest = folder / "sources.json"
            manifest.write_text(json.dumps({"activations": {"synthetic": {"array": image.name}}}))
            splits = {"development": [{"scenario_id": "a", "activation_id": "synthetic"}]}
            options = {"input_mode": "image", "imagery_dir": folder}
            device = torch.device("cpu")
            identity = training_identity(options, splits, device)
            TrainingState(path, 1, identity, resume=False).save({"update": 4})
            image.write_bytes(b"changed pixels")
            changed = training_identity(options, splits, device)
            with self.assertRaises(ValueError):
                TrainingState(path, 1, changed, resume=True)
