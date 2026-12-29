"""Offline checks for final-test scoring and opening guards."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from pandion import final_test as final, reserved_test
from pandion.geographic_family import canonical_hash, write_family
from pandion.imagery_acquire import SCHEMA_VERSION as IMAGERY_SCHEMA
from pandion.policy_artifact import SCHEMA_VERSION as ARTIFACT_SCHEMA, file_hash, read_json_object


def row(area, diff, *, index=0, growth=11, initial=3):
    return {"scenario_id": f"{area}-{index}", "activation_id": area,
            "initial_burned_ha": initial, "no_intervention": initial + growth,
            final.BASELINE: 20, "fair_rule": 40, "direct_attack": 6, "networks": {"seed1": 20 + diff}}


class ScoreTests(unittest.TestCase):
    def test_verdicts_and_exact_margin(self):
        for diff, primary, sentence in [(-1, True, final.SUCCESS), (-0.75, False, final.LESS),
                                         (0, False, final.NO_ADVANTAGE), (1, False, final.NO_ADVANTAGE)]:
            with self.subTest(diff=diff):
                result = final.score([row("A_AOI01", diff), row("B_AOI01", diff)])
                self.assertEqual((result["primary"], result["sentence"]), (primary, sentence))

    def test_a_mean_of_exactly_one_hectare_meets_the_margin(self):
        # Areas at exactly -2/3 and -4/3 ha: their mean is -1, but floats give a little less.
        rows = []
        for index in range(22):
            networks, rule = ((2, 2, 3), 3) if index % 2 else ((99, 99, 98), 100)
            rows += [{**row(f"A{index}_AOI01", 0, index=case), final.BASELINE: rule,
                      "networks": dict(zip("abc", networks))} for case in range(32)]
        self.assertTrue(final.score(rows)["primary"])
        rows[0]["networks"]["a"] += 0.01
        self.assertFalse(final.score(rows)["primary"])

    def test_upper_endpoint_must_be_strictly_negative(self):
        # With one value per area the sample standard error is 1. Set t=2 for an exact floating-point boundary.
        with patch.object(final, "T975", (2.0,)):
            result = final.score([row("A_AOI01", -3), row("B_AOI01", -1)])
        self.assertEqual(result["deciding"]["network_minus_ha"][final.BASELINE]["areas"]["ci95_ha"], [-4, 0])
        self.assertFalse(result["primary"])
        self.assertEqual(result["sentence"], final.LESS)

    def test_t_interval_by_hand(self):
        # Mean -2, sample SD 1, two degrees of freedom give t=4.30265273 and half-width 2.48413771.
        result = final.t_interval([-3, -2, -1])
        self.assertEqual(result["mean_ha"], -2)
        self.assertAlmostEqual(result["ci95_ha"][0], -4.48413771)
        self.assertAlmostEqual(result["ci95_ha"][1], 0.48413771)

    def test_growth_area_weights_and_information(self):
        rows = [row("A_AOI01", -4, index=i) for i in range(3)]
        rows += [row("A_AOI02", -2), row("B_AOI01", 0), row("B_AOI01", 9, index=1, growth=10, initial=0.2)]
        for flight in rows:
            flight["networks"]["seed2"] = flight["networks"]["seed1"] - 2
        result = final.score(rows)
        stats = result["deciding"]["network_minus_ha"]
        self.assertEqual(stats[final.BASELINE]["areas"]["mean_ha"], -3)
        self.assertEqual(stats[final.BASELINE]["fires"]["mean_ha"], -2.75)
        self.assertEqual(stats["fair_rule"]["areas"]["mean_ha"], -23)
        self.assertEqual(stats["direct_attack"]["areas"]["mean_ha"], 11)
        self.assertEqual(result["deciding"]["per_seed"]["seed1"][final.BASELINE]["areas"]["mean_ha"], -2)
        self.assertAlmostEqual(result["all_cases"]["network_minus_ha"][final.BASELINE]["areas"]["mean_ha"], -1.5)
        self.assertEqual(result["n_deciding"], 5)
        self.assertEqual(result["per_area"]["B_AOI01"], {"n": 2, "n_deciding": 1, "mean_ha": -1})
        excluded = next(case for case in result["cases"] if case["scenario_id"] == "B_AOI01-1")
        self.assertEqual(excluded["growth_ha"], 10)
        self.assertFalse(excluded["decides"])

    def test_area_with_no_deciding_cases_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "areas without deciding cases: B_AOI01"):
            final.score([row("A_AOI01", -5), row("B_AOI01", -5, growth=10)])

    def test_a_failure_disqualifies_even_an_excluded_case(self):
        failed = {**row("B_AOI01", -4, index=1, growth=0), "errors": {"network:seed1": "ValueError: failed"}}
        result = final.score([row("A_AOI01", -4), row("B_AOI01", -4), failed])
        self.assertFalse(result["primary"])
        self.assertEqual(result["failed_flights"], {"B_AOI01-1": failed["errors"]})
        self.assertEqual(result["sentence"], final.FAILED_FLIGHTS)

    def test_score_cli_without_torch(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rows.json"
            path.write_text(json.dumps({"rows": [row("A_AOI01", -1), row("B_AOI01", -1)]}), encoding="utf-8")
            code = ("import sys; sys.modules['torch'] = None; "
                    "from pandion.final_test import main; main(sys.argv[1:])")
            process = subprocess.run([sys.executable, "-c", code, "score", "--rows", str(path)],
                                     capture_output=True, text=True, check=True)
            self.assertTrue(json.loads(process.stdout)["primary"])


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return file_hash(path)


class OpeningTests(unittest.TestCase):
    training = ("TRAIN1_AOI01", "TRAIN2_AOI01")
    final_areas = ("FINAL1_AOI01", "FINAL2_AOI01")
    execution = {"source_sha256": "source-v1", "packages": {"torch": "test-version"}, "python": "test-python"}

    def setUp(self):
        self.repo = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.runs = self.repo / "inputs"
        self.recipe_path = self.repo / "recipe.json"
        self.output = self.runs / final.OPENING
        self.opened = self.output / "OPENED.json"
        self.result = self.output / "result.json"
        self.family = self.runs / "invented-family"
        self.enterContext(patch.multiple(final, ROOT=self.repo, TRAINING_AREAS=self.training,
                                         FINAL_AREAS=self.final_areas, CASES_PER_AREA=2))
        self.enterContext(patch.object(final, "_execution", return_value=self.execution))
        self.git = self.enterContext(patch.object(final, "_git", side_effect=self.fake_git))
        self.repo_gate = self.enterContext(patch.object(reserved_test, "_git", side_effect=self.fake_git))
        self.check_files = self.enterContext(patch.object(final, "_check_files"))
        self.fly = self.enterContext(patch.object(final, "_fly", side_effect=self.fake_flight))
        self.git_status, self.merged = "", True

        self.recipe = {
            "checkpoints": {"seed1": self.artifact("weights.pt", "invented checkpoint")},
            "learned_maps": {"learned_hold": self.artifact("hold.pt", "invented map")},
            "images": {"path": "images", "files": {}},
            "family": {"path": "invented-family", "manifests": {}},
        }
        array = self.artifact("images/array.npy", "invented image")
        manifest = self.artifact("images/sources.json", {"schema_version": IMAGERY_SCHEMA, "activations": {
            "INVENTED": {"array": "array.npy", "array_sha256": array["sha256"], "crs": "EPSG:32630",
                         "px_per_cell": 4, "grid": {"rows": 2, "cols": 2, "cell_size_m": 100,
                                                   "origin_utm_easting_m": 500000, "origin_utm_northing_m": 4200000}},
        }})
        self.recipe["images"]["files"] = {"array.npy": array["sha256"], "sources.json": manifest["sha256"]}
        self.bind()
        self.make_family("training", "development", self.training)
        self.make_family("final-test", "final_test", self.final_areas)
        self.freeze()

    def fake_git(self, command, *args):
        if command == "status":
            return subprocess.CompletedProcess(args, 0, self.git_status)
        if command == "merge-base":
            return subprocess.CompletedProcess(args, int(not self.merged), "")
        if command == "hash-object":
            return subprocess.CompletedProcess(args, 0, file_hash(self.recipe_path))
        content = self.committed_recipe if command == "rev-parse" and "--verify" in args else "commit-v1"
        return subprocess.CompletedProcess(args, 0, content)

    def fake_flight(self, inputs, scenarios, workers):
        if scenarios[0]["split"] == "final_test":
            self.assertTrue(self.opened.is_file())
            self.assertFalse(self.result.exists())
        return [{**row(case["activation_id"], -2, index=index), "scenario_id": case["scenario_id"]}
                for index, case in enumerate(scenarios)]

    def artifact(self, name, value):
        return {"path": name, "sha256": write_json(self.runs / name, value)}

    def bind(self, seed="seed1", report="report.json", **changes):
        """Write the training report of a seed, naming its checkpoint and maps."""
        entry = self.recipe["checkpoints"][seed]
        entry["training_report"] = self.artifact(report, {
            "recurrent": False, "learned_hold": "old-hold-path", "fleet_size": 2,
            "water_model": {"burning_cells": True, "max_stacked_drops": None},
            "artifact": {"schema_version": ARTIFACT_SCHEMA, "checkpoint_sha256": entry["sha256"], "auxiliary_sha256": {
                key: value["sha256"] for key, value in self.recipe["learned_maps"].items()}},
            **changes,
        })

    def make_family(self, folder, split, areas, edit=lambda case: None):
        cases = []
        for area in areas:
            for index in range(2):
                case = {"scenario_id": f"{area}-{index}", "activation_id": area, "split": split, "seed": index,
                        "aircraft": {}, "fire": {"horizon_s": 3600, "spread_distance": "along_slope"},
                        "water_model": {"record_held_burning_drops": True}}
                edit(case)
                cases.append({**case, "scenario_hash": canonical_hash(case)})
        entries = [{"scenario_id": case["scenario_id"], "activation_id": case["activation_id"],
                    "seed": case["seed"], "hash": case["scenario_hash"]} for case in cases]
        manifest = {"multi_ignition": {"corrected": True}, "counts": {split: len(cases), "total": len(cases)},
                    "scenarios": {split: entries}}
        shutil.rmtree(self.family / folder, ignore_errors=True)
        write_family(self.family / folder, manifest, {split: cases})
        self.recipe["family"]["manifests"][folder] = file_hash(self.family / folder / "manifest.json")

    def freeze(self):
        self.committed_recipe = write_json(self.recipe_path, self.recipe)

    def rehearse(self):
        return final.rehearse(self.runs, self.recipe_path, 1)

    def opening(self, **kwargs):
        return final.open_final(self.runs, self.recipe_path, 1, **{"once": True, **kwargs})

    def test_rehearsal_and_once_only_open_with_marker_before_flight(self):
        self.rehearse()
        record = self.opening()
        self.assertTrue(record["result"]["primary"])
        self.assertEqual(record, read_json_object(self.result))
        with self.assertRaisesRegex(ValueError, "already flown"):
            self.opening(restart_reason="claimed fault")
        self.assertEqual(self.fly.call_count, 2)

    def test_open_needs_once_and_rehearsal(self):
        with self.assertRaisesRegex(ValueError, "add --once"):
            self.opening(once=False)
        with self.assertRaisesRegex(ValueError, "completed training rehearsal"):
            self.opening()
        self.fly.assert_not_called()

    def test_restart_requires_reason_and_matching_identity(self):
        self.rehearse()
        with patch.object(final, "_fly", side_effect=OSError("invented machine failure")):
            with self.assertRaisesRegex(OSError, "invented machine failure"):
                self.opening()
        self.assertFalse(self.result.exists())
        for reason in (None, "  "):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, "technical fault"):
                self.opening(restart_reason=reason)
        with patch.object(final, "_execution", return_value={**self.execution, "source_sha256": "other-code"}):
            with self.assertRaisesRegex(ValueError, "restart must use"):
                self.opening(restart_reason="out of disk")
        self.recipe["comment"] = "different frozen recipe"
        previous = self.committed_recipe
        self.freeze()
        with self.assertRaisesRegex(ValueError, "restart must use"):
            self.opening(restart_reason="out of disk")
        del self.recipe["comment"]
        self.freeze()
        self.assertEqual(self.committed_recipe, previous)
        record = self.opening(restart_reason="out of disk")
        self.assertEqual([start["restart_reason"] for start in record["starts"]], [None, "out of disk"])

    def test_restart_reason_requires_prior_opening(self):
        self.rehearse()
        with self.assertRaisesRegex(ValueError, "requires an interrupted previous opening"):
            self.opening(restart_reason="out of disk")
        self.assertFalse(self.opened.exists())

    def test_concurrent_opening_is_refused(self):
        from fcntl import LOCK_EX, flock
        import os

        self.rehearse()
        self.output.mkdir()
        directory = os.open(self.output, os.O_RDONLY)
        try:
            flock(directory, LOCK_EX)
            with self.assertRaisesRegex(ValueError, "already|in progress"):
                self.opening()
        finally:
            os.close(directory)

    def test_failed_flight_is_final_and_reported(self):
        self.rehearse()

        def failed_flight(*args):
            rows = self.fake_flight(*args)
            rows[0]["errors"] = {"direct_attack": "ValueError: invented failure"}
            return rows

        self.fly.side_effect = failed_flight
        result = self.opening()["result"]
        self.assertFalse(result["primary"])
        self.assertIn("direct_attack", next(iter(result["failed_flights"].values())))
        with self.assertRaisesRegex(ValueError, "already flown"):
            self.opening(restart_reason="claimed fault")

    def test_missing_recipe_is_refused_by_both_commands(self):
        self.recipe_path.unlink()
        for command in (self.rehearse, self.opening):
            with self.subTest(command=command), self.assertRaisesRegex(ValueError, "frozen recipe is missing"):
                command()
        self.fly.assert_not_called()

    def test_edited_recipe_is_refused_by_both_commands(self):
        self.recipe["comment"] = "not committed"
        write_json(self.recipe_path, self.recipe)
        for command in (self.rehearse, self.opening):
            with self.subTest(command=command), self.assertRaisesRegex(ValueError, "match the committed file"):
                command()
        self.fly.assert_not_called()

    def test_dirty_and_unmerged_checkout_are_refused(self):
        self.rehearse()
        self.git_status = " M file.py"
        with self.assertRaisesRegex(ValueError, "uncommitted changes"):
            self.opening()
        self.git_status = ""
        self.merged = False
        with self.assertRaisesRegex(ValueError, "not merged into origin/main"):
            self.opening()
        self.assertEqual(self.fly.call_count, 1)
        self.assertFalse(self.opened.exists())

    def test_rehearsal_must_match_code_packages_python_and_recipe(self):
        self.rehearse()
        for key in final.EXECUTION_KEYS:
            with self.subTest(key=key), patch.object(final, "_execution", return_value={**self.execution, key: None}):
                with self.assertRaisesRegex(ValueError, "changed after the rehearsal"):
                    self.opening()
        self.recipe["comment"] = "new freeze"
        self.freeze()
        with self.assertRaisesRegex(ValueError, "changed after the rehearsal"):
            self.opening()
        self.assertFalse(self.opened.exists())

    def test_failed_rehearsal_cannot_open(self):
        self.rehearse()
        rehearsal = self.runs / final.REHEARSAL
        record = read_json_object(rehearsal)
        record["rows"][0]["errors"] = {"network:seed1": "invented failure"}
        write_json(rehearsal, record)
        with self.assertRaisesRegex(ValueError, "rehearsal has controller failures"):
            self.opening()

    def test_wrong_input_hashes_fail_before_flying(self):
        for name in ("weights.pt", "report.json", "hold.pt", "images/array.npy", "images/sources.json",
                     "invented-family/training/manifest.json", "invented-family/final-test/manifest.json"):
            with self.subTest(name=name):
                path = self.runs / name
                original = path.read_bytes()
                path.write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    self.rehearse()
                path.write_bytes(original)
        self.fly.assert_not_called()

    def assert_refused(self, message):
        self.freeze()
        with self.assertRaisesRegex(ValueError, message):
            self.rehearse()
        self.fly.assert_not_called()

    def test_wrong_settings_are_refused_before_flying(self):
        water = {"burning_cells": True, "max_stacked_drops": None}
        for changes, message in [
                ({"fleet_size": 1}, "needs 2 aircraft"),
                ({"water_model": {**water, "burning_cells": False}}, "water on burning cells"),
                ({"water_model": {**water, "max_stacked_drops": 1}}, "no cap"),
                ({"water_model": {"burning_cells": True}}, "no cap"),
                ({"water_model": {}}, "water on burning cells"),
                ({"artifact": {}}, "not the one named by its training report")]:
            with self.subTest(changes=changes):
                self.bind(**changes)
                self.assert_refused(message)

    def test_checkpoint_and_maps_must_be_the_ones_of_the_report(self):
        report = read_json_object(self.runs / "report.json")
        for field, value, message in [("checkpoint_sha256", "another", "not the one named"),
                                      ("auxiliary_sha256", {"learned_hold": "another"}, "maps are not the ones")]:
            with self.subTest(field=field):
                self.bind(artifact={**report["artifact"], field: value})
                self.assert_refused(message)

    def test_seeds_need_their_own_checkpoint_and_the_same_settings(self):
        self.recipe["checkpoints"]["seed2"] = dict(self.recipe["checkpoints"]["seed1"])
        self.assert_refused("same checkpoint")
        self.recipe["checkpoints"]["seed2"] = self.artifact("weights2.pt", "second checkpoint")
        self.recipe["checkpoints"]["seed2"]["training_report"] = self.recipe["checkpoints"]["seed1"]["training_report"]
        self.assert_refused("seed2: the checkpoint is not the one named")
        self.bind("seed2", "report2.json", skip_forced=True)
        self.assert_refused("do not share")
        self.bind("seed2", "report2.json")
        self.freeze()
        self.rehearse()
        self.assertEqual(sorted(self.fly.call_args.args[0].checkpoints), ["seed1", "seed2"])

    def test_a_kept_evaluation_can_be_frozen_at_the_same_update_in_every_seed(self):
        self.recipe["checkpoints"]["seed2"] = self.artifact("weights2.pt", "second checkpoint")
        selected = {**read_json_object(self.runs / "report.json")["artifact"], "checkpoint_sha256": "selected"}

        def bind(seed, report, update, candidate_seed=1):
            kept = [{"update": update, "checkpoint": "kept", "sha256": self.recipe["checkpoints"][seed]["sha256"]}]
            self.bind(seed, report, artifact=selected, selected_seed=1,
                      candidates=[{"seed": candidate_seed, "last_evaluations": kept}])

        bind("seed1", "report.json", 700)
        bind("seed2", "report2.json", 675)
        self.assert_refused("do not share")
        bind("seed2", "report2.json", 700, candidate_seed=2)
        self.assert_refused("seed2: the checkpoint is not the one named")
        bind("seed2", "report2.json", 700)
        self.freeze()
        self.rehearse()
        self.fly.assert_called_once()

    def test_every_case_is_checked_before_the_first_flight(self):
        for edit, message in [
                (lambda case: case["fire"].update(horizon_s=1800), "horizon of 3600 s"),
                (lambda case: case["fire"].pop("spread_distance"), "along_slope"),
                (lambda case: case["water_model"].clear(), "record_held_burning_drops")]:
            with self.subTest(message=message):
                self.make_family("training", "development", self.training,
                                 lambda case: edit(case) if case["scenario_id"] == "TRAIN2_AOI01-1" else None)
                self.assert_refused(f"TRAIN2_AOI01-1: the test needs .*{message}")

    def test_wrong_final_case_is_refused_before_the_opening_is_used(self):
        self.make_family("final-test", "final_test", self.final_areas,
                         lambda case: case["fire"].update(horizon_s=1800))
        self.freeze()
        self.rehearse()
        with self.assertRaisesRegex(ValueError, "horizon"):
            self.opening()
        self.assertFalse(self.opened.exists())
        self.assertEqual(self.fly.call_count, 1)

    def test_unreadable_final_case_or_image_is_refused_before_the_opening_is_used(self):
        self.rehearse()
        self.check_files.side_effect = ValueError("imagery grid disagrees")
        with self.assertRaisesRegex(ValueError, "imagery grid disagrees"):
            self.opening()
        self.assertEqual({case["activation_id"] for case in self.check_files.call_args.args[1]}, set(self.final_areas))
        self.assertFalse(self.opened.exists())

    def test_open_rechecks_inputs_after_the_rehearsal(self):
        self.rehearse()
        (self.runs / "weights.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.opening()
        self.assertFalse(self.opened.exists())

    def test_wrong_case_hash_fails_before_opening(self):
        self.rehearse()
        path = self.family / "final-test" / "final_test" / "FINAL1_AOI01-0.json"
        case = read_json_object(path)
        case["invented_field"] = 1
        case["scenario_hash"] = canonical_hash({key: value for key, value in case.items() if key != "scenario_hash"})
        write_json(path, case)
        with self.assertRaisesRegex(ValueError, "case hash differs"):
            self.opening()
        self.assertFalse(self.opened.exists())

    def test_wrong_shape_or_duplicate_id_fails_before_opening(self):
        self.rehearse()
        path = self.family / "final-test" / "manifest.json"
        manifest = read_json_object(path)
        entries = manifest["scenarios"]["final_test"]
        for field, value, message in [("activation_id", "OUTSIDE", "unexpected case shape"),
                                      ("scenario_id", entries[1]["scenario_id"], "unique")]:
            with self.subTest(field=field):
                old = entries[0][field]
                entries[0][field] = value
                digest = write_json(path, manifest)
                # Make the manifest hash consistent so the opening reaches the shape guard.
                self.recipe["family"]["manifests"]["final-test"] = digest
                self.freeze()
                rehearsal = self.runs / final.REHEARSAL
                record = read_json_object(rehearsal)
                record["recipe"]["sha256"] = self.committed_recipe
                write_json(rehearsal, record)
                with self.assertRaisesRegex(ValueError, message):
                    self.opening()
                entries[0][field] = old
        self.assertFalse(self.opened.exists())

    def test_rehearsal_refuses_a_final_area_even_if_the_file_claims_development(self):
        path = self.family / "training" / "development" / "TRAIN1_AOI01-0.json"
        case = read_json_object(path)
        case["activation_id"] = self.final_areas[0]
        write_json(path, case)
        with self.assertRaisesRegex(ValueError, "area or seed differs"):
            self.rehearse()
        self.fly.assert_not_called()


class PartitionTests(unittest.TestCase):
    def test_final_shape_is_22_areas_of_32_cases(self):
        self.assertEqual(len(final.FINAL_AREAS), 22)
        self.assertEqual(final.CASES_PER_AREA, 32)
        self.assertFalse(set(final.FINAL_AREAS) & set(final.TRAINING_AREAS))
        areas = tuple(f"INVENTED{i:02d}_AOI01" for i in range(22))
        entries = [row(area, -2, index=index) for area in areas for index in range(32)]
        final._check_shape(entries, areas)
        wrong_area = {**entries[-1], "activation_id": "OTHER_AOI01"}
        extra_case = row(areas[-1], -2, index=32)
        for wrong in (entries[:-1], [*entries, extra_case], [*entries[:-1], wrong_area]):
            with self.assertRaisesRegex(ValueError, "unexpected case shape"):
                final._check_shape(wrong, areas)

        rows = [row(area, diff) for area, diff in zip(areas, [-3] * 11 + [-1] * 11)]
        stats = final.score(rows)["deciding"]["network_minus_ha"][final.BASELINE]
        expected_half_width = 2.07961384472766 / (21 ** 0.5)
        for group in ("areas", "fires"):
            low, high = stats[group]["ci95_ha"]
            self.assertAlmostEqual(low, -2 - expected_half_width)
            self.assertAlmostEqual(high, -2 + expected_half_width)

    def test_general_loader_refuses_final_test(self):
        from pandion.geographic_ppo import load_geographic_split

        with TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "Unknown geographic split: final_test"):
            load_geographic_split("final_test", folder)

    def test_case_files_need_a_valid_case_and_the_image_of_its_grid(self):
        from pandion import imagery_acquire, scenario_check

        grid = {"rows": 2, "cols": 2, "cell_size_m": 100, "origin_utm_easting_m": 500000,
                "origin_utm_northing_m": 4200000}
        case = {"scenario_id": "invented", "activation_id": "A_AOI01", "grid": grid, "crs": {"code": "EPSG:32630"}}
        source = {"grid": {**grid, "origin_utm_easting_m": 500100}, "crs": "EPSG:32630"}
        for sources, message in [({}, "without an image: A_AOI01"), ({"A_AOI01": source}, "imagery grid disagrees")]:
            with self.subTest(message=message), patch.object(scenario_check, "check_scenario") as check, \
                 patch.object(imagery_acquire, "read_imagery_manifest", return_value={"activations": sources}):
                with self.assertRaisesRegex(ValueError, message):
                    final._check_files(Path("images"), [case])
                check.assert_called_once_with(case)
        with self.assertRaises(ValueError):
            final._check_files(Path("images"), [{**case, "seed": "wrong"}])

    def test_a_machine_fault_behind_an_error_stops_the_flights(self):
        from pandion import geographic_integrated

        def simulate(*args, **kwargs):
            try:
                raise OSError("invented disk fault")
            except OSError as exc:
                raise ValueError("could not read the image") from exc

        scenario = {"scenario_id": "invented-1", "activation_id": "A_AOI01", "seed": 1, "scenario_hash": "invented",
                    "crs": {"code": "EPSG:32630"}}
        with patch.dict(sys.modules, {"torch": MagicMock()}), \
             patch.object(geographic_integrated, "run_geographic_integrated", side_effect=simulate):
            with self.assertRaisesRegex(OSError, "invented disk fault"):
                final._fly_case((final.inference_config({"recurrent": False}), Path("images"), {}, scenario))

    def test_flight_uses_the_no_aircraft_outcome_and_lists_each_failure(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from pandion import geographic_integrated, geographic_ppo

        calls = []

        def simulate(scenario, policy, **kwargs):
            calls.append((policy, scenario.get("water_model", {}).get("candidates")))
            if policy == final.BASELINE:
                raise ValueError("invented rule failure")
            return {"outcomes": {"initial_burned_ha": 14, "final_burned_ha": 26}}

        def build(*args, **kwargs):
            raise ValueError("invented network failure")

        config = final.inference_config({"recurrent": False})
        scenario = {"scenario_id": "invented-1", "activation_id": "A_AOI01", "seed": 1, "scenario_hash": "invented",
                    "crs": {"code": "EPSG:32630"}}
        torch = SimpleNamespace(set_num_threads=lambda n: None, no_grad=nullcontext)
        with patch.dict(sys.modules, {"torch": torch}), \
             patch.object(geographic_integrated, "run_geographic_integrated", side_effect=simulate), \
             patch.object(geographic_ppo, "build_policy_model", side_effect=build):
            flight = final._fly_case((config, Path("images"), {"seed1": Path("invented-weights")}, scenario))
        self.assertEqual(flight["initial_burned_ha"], 14)
        self.assertEqual(flight["no_intervention"], 26)
        self.assertEqual(set(flight["errors"]), {final.BASELINE, "network:seed1"})
        self.assertEqual(calls, [("no_intervention", None), (final.BASELINE, None),
                                 ("blind_hold_aware_heuristic", None), ("blind_hold_aware_heuristic", "burning_only")])


if __name__ == "__main__":
    unittest.main()
