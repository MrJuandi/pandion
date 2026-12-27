"""Family and map boundaries and the corrected training launcher."""
from importlib import import_module
from importlib.util import find_spec
import json
import os
from pathlib import Path
import pickle
import shlex
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pandion import imagery_acquire
from pandion.cems_catalog import COMPARISON_AREAS, incidents_for_split
from pandion.geographic_family import canonical_hash
from pandion.geographic_ppo import load_geographic_split
from pandion.imagery_acquire import SCHEMA_VERSION as IMAGERY_SCHEMA, load_activation_image
from pandion.multi_ignition_family import SCHEMA_VERSION
from pandion.policy_artifact import file_hash
from test_corrected_family import scenario, write_fixture

assembly = import_module("experiments.corrected-family.assemble")
maps = import_module("experiments.generalisation.fit_maps")
ROOT = Path(__file__).resolve().parents[1]
SELECTION = ("EMSR719", "EMSR632", "EMSR892", "EMSR457")
PROTECTED = ("EMSR837_AOI06", "EMSR590", "EMSR592", "EMSR600", *SELECTION, *incidents_for_split("final_test"),
             *COMPARISON_AREAS)


class AssemblyTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def inputs(self, name, memberships):
        family, images = self.root / name, self.root / f"{name}-images"
        images.mkdir()
        sources = {}
        splits = {}
        for split, area, seed in memberships:
            case = scenario(area, split, f"{area.lower()}-{seed}")
            grid = {"rows": 30, "cols": 30, "cell_size_m": 100,
                    "origin_utm_easting_m": 500000, "origin_utm_northing_m": 4500000}
            case.update(grid=grid, crs={"code": "EPSG:25830"}, seed=seed,
                        water_model={"record_held_burning_drops": True})
            case["fire"]["spread_distance"] = "along_slope"
            case["provenance"]["ignition_candidate_count"] = 100
            case["scenario_hash"] = canonical_hash(case)
            splits.setdefault(split, []).append(case)
            if area not in sources:
                array = images / f"{area.lower()}.npy"
                np.save(array, np.zeros((120, 120, 3), dtype=np.uint8))
                sources[area] = {"array": array.name, "array_sha256": file_hash(array), "px_per_cell": 4,
                                 "grid": grid, "crs": "EPSG:25830"}
        manifest = write_fixture(family, splits, family_id=name, schema_version=SCHEMA_VERSION)
        manifest["incidents_by_split"] = {split: list(dict.fromkeys(areas))
                                         for split, areas in manifest["incidents_by_split"].items()}
        (family / "manifest.json").write_text(json.dumps(manifest))
        (images / "sources.json").write_text(json.dumps({"schema_version": IMAGERY_SCHEMA, "activations": sources}))
        return family, images

    def test_merge_preserves_all_splits_and_copies_only_member_images(self):
        source = self.inputs("base", [("development", "EMSR365", 1), ("validation", "EMSR590", 2),
                                      ("reserved", "EMSR592", 3)])
        extra = self.inputs("extra", [("development", "EMSR678_AOI01", 4)])
        manifest = extra[1] / "sources.json"
        value = json.loads(manifest.read_text())
        value["activations"]["EMSR673_AOI01"] = {**value["activations"]["EMSR678_AOI01"], "array": "unused.npy"}
        manifest.write_text(json.dumps(value))
        family, images = self.root / "combined", self.root / "combined-images"
        result = assembly.assemble([source, extra], family, images)
        self.assertEqual(result["counts"], {"development": 2, "validation": 1, "reserved": 1, "total": 4})
        self.assertEqual(set(json.loads((images / "sources.json").read_text())["activations"]),
                         {"EMSR365", "EMSR590", "EMSR592", "EMSR678_AOI01"})
        for split in ("development", "validation", "reserved"):
            for case in load_geographic_split(split, family):
                self.assertEqual(load_activation_image(images, case).shape, (120, 120, 3))
        with self.assertRaisesRegex(ValueError, "new directory"):
            assembly.assemble([source], family, images)

    def test_reads_shared_raster_once_and_preserves_every_case(self):
        source = self.inputs("base", [("development", "EMSR365", i) for i in range(3)])
        family, images = self.root / "combined", self.root / "combined-images"
        with patch.object(imagery_acquire, "_read_activation_image", wraps=imagery_acquire._read_activation_image) as read:
            result = assembly.assemble([source], family, images)
        read.assert_called_once()
        self.assertEqual(result["counts"], {"development": 3, "total": 3})
        for path in (source[0] / "development").glob("*.json"):
            self.assertEqual(json.loads(path.read_text()), json.loads((family / "development" / path.name).read_text()))
        self.assertEqual((images / "emsr365.npy").read_bytes(), (source[1] / "emsr365.npy").read_bytes())

    def test_later_case_must_match_the_shared_raster(self):
        for change in ("grid", "crs"):
            with self.subTest(change=change):
                source = self.inputs(change, [("development", "EMSR365", i) for i in range(2)])
                family, images = self.root / "combined", self.root / "combined-images"
                path = source[0] / "development" / "emsr365-1.json"
                case = json.loads(path.read_text())
                if change == "grid":
                    case["grid"]["origin_utm_easting_m"] += 1
                else:
                    case["crs"]["code"] = "EPSG:25831"
                case.pop("scenario_hash")
                case["scenario_hash"] = canonical_hash(case)
                path.write_text(json.dumps(case))
                manifest_path = source[0] / "manifest.json"
                manifest = json.loads(manifest_path.read_text())
                manifest["scenarios"]["development"][1]["hash"] = case["scenario_hash"]
                manifest_path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "imagery grid disagrees.*emsr365-1"):
                    assembly.assemble([source], family, images)
                self.assertFalse(family.exists())
                self.assertFalse(images.exists())

    def test_copied_raster_hash_is_checked(self):
        source = self.inputs("base", [("development", "EMSR365", 1)])
        family, images = self.root / "combined", self.root / "combined-images"

        def copy_with_damage(source, target):
            copyfile(source, target)
            with target.open("ab") as output:
                output.write(b"bad")

        with patch.object(assembly, "copyfile", side_effect=copy_with_damage), \
                self.assertRaisesRegex(ValueError, "copied imagery hash mismatch"):
            assembly.assemble([source], family, images)
        self.assertFalse(family.exists())
        self.assertFalse(images.exists())

    def test_final_test_member_and_directory_are_refused(self):
        family, images = self.root / "combined", self.root / "combined-images"
        final = self.inputs("final", [("development", "EMSR673_AOI01", 1)])
        normal = self.inputs("normal", [("development", "EMSR365", 2)])
        (normal[0] / "final_test").mkdir()
        for source in (final, normal):
            with self.assertRaisesRegex(ValueError, "final_test"):
                assembly.assemble([source], family, images)
        self.assertFalse(family.exists())
        self.assertFalse(images.exists())

    def test_seed_collision_and_bad_hashes_are_refused(self):
        family, images = self.root / "combined", self.root / "combined-images"
        source = self.inputs("base", [("development", "EMSR365", 1)])
        extra = self.inputs("extra", [("development", "EMSR678_AOI01", 1)])
        with self.assertRaisesRegex(ValueError, "duplicate seed"):
            assembly.assemble([source, extra], family, images)
        asset = next(source[1].glob("*.npy"))
        asset.write_bytes(asset.read_bytes() + b"bad")
        with self.assertRaisesRegex(ValueError, "imagery hash mismatch"):
            assembly.assemble([source], family, images)
        case = next((source[0] / "development").glob("*.json"))
        case.write_text(case.read_text().replace('"seed": 1', '"seed": 2'))
        with self.assertRaisesRegex(ValueError, "Scenario.*hash mismatch"):
            assembly.assemble([source], family, images)
        self.assertFalse(family.exists())
        self.assertFalse(images.exists())


class MapBoundaryTests(unittest.TestCase):
    def test_map_collection_matches_separate_flights_in_original_order(self):
        from pandion.geographic_family import build_synthetic_cems_fixture, generate_geographic_scenario
        from pandion import geographic_integrated
        from pandion.geographic_split import with_fleet

        fixture = build_synthetic_cems_fixture("EMSR101", rows=40, cols=40)
        case = with_fleet([generate_geographic_scenario(fixture, 0, "development", horizon_s=1200)], 2)[0]
        fire = case["fire"]
        fire["elevation_m"] = [[float(r + c) for c in range(40)] for r in range(40)]
        case["environment"] = {"schema_version": "nightjar-environment-0.1",
                               "weather_mode": "synthetic_intervals", "forcing": [
            {"start_s": 0, "end_s": fire["horizon_s"], "available_at_s": 0,
             "midflame_wind_to_m_s": fire["wind_to_m_s"], "moisture": fire["moisture"]}]}
        run = geographic_integrated.run_geographic_integrated
        cell = float(case["grid"]["cell_size_m"])
        speed = [maps._speed_sample(run(case, policy, policy_seed=seed, _record_observations=False), cell)
                 for policy, seed in maps.SPEED_RUNS]
        oriented = []
        hold = [row for policy in maps.HOLD_RULES for row in maps._hold_rows(case, policy, oriented)]
        arrival = [row for j, policy in enumerate(maps.ARRIVAL_RULES)
                   for row in maps._arrival_grids(case, policy, 100 + (4 * 3 + j) % 5)]
        expected = {"id": case["scenario_id"], "fire": case["activation_id"],
                    "speed": maps._speed_record(case, speed), "hold_oriented": oriented, "hold": hold,
                    "arrival": arrival}
        self.assertTrue(arrival)
        with patch.object(geographic_integrated, "run_geographic_integrated", wraps=run) as flights:
            actual = maps._fly((case, 3, True))
            self.assertEqual(pickle.dumps(actual), pickle.dumps(expected))
            self.assertEqual(flights.call_count, 8)
            flights.reset_mock()
            actual = maps._fly((case, 3, False))
            self.assertEqual(pickle.dumps(actual), pickle.dumps({k: expected[k] for k in ("id", "fire", "speed")}))
            self.assertEqual(flights.call_count, 6)
            self.assertTrue(all(not call.kwargs["_record_observations"] for call in flights.call_args_list))

    def test_corrected_collection_excludes_every_protected_fire_before_fleet_setup(self):
        cases = [{"activation_id": area, "fire": {"spread_distance": "along_slope"},
                  "water_model": {"record_held_burning_drops": True}} for area in (*PROTECTED, "EMSR365")]
        with patch("pandion.geographic_ppo.load_geographic_split", return_value=cases) as load:
            with patch("pandion.geographic_ppo.with_fleet", side_effect=lambda scenarios, _: scenarios):
                actual = maps.collection_cases(Path("joined"), corrected=True)
        load.assert_called_once_with("development", Path("joined"))
        self.assertEqual([case["activation_id"] for case in actual], ["EMSR365"])
        # Drops on burning cells would add rows whose outcome is already known to the water map.
        self.assertEqual(actual[0]["water_model"], {"record_held_burning_drops": True})

    @unittest.skipUnless(find_spec("torch"), "requires torch")
    def test_corrected_fit_checks_each_map_input_before_fitting(self):
        with TemporaryDirectory() as directory:
            data = Path(directory)
            (data / "collected.json").write_text('{"corrected": true, "every": 1}')
            complete = patch.object(maps, "_check_collection")
            complete.start()
            self.addCleanup(complete.stop)
            for area in PROTECTED:
                with self.subTest(area=area):
                    with self.assertRaisesRegex(ValueError, "protected fires"):
                        maps._speed_partition([area, "EMSR365", "EMSR375"], (), True)
            np.save(data / "arrival_fire.npy", ["EMSR719"])
            np.savez(data / "hold.npz", fire=["EMSR365"])
            with self.assertRaisesRegex(ValueError, "protected fires.*EMSR719"):
                maps.fit(data, data / "map", (), corrected=True)
            np.save(data / "arrival_fire.npy", ["EMSR365"])
            np.savez(data / "hold.npz", fire=["EMSR837_AOI06"])
            with self.assertRaisesRegex(ValueError, "protected fires.*EMSR837"):
                maps.fit(data, data / "map", (), corrected=True)
            np.savez(data / "hold.npz", fire=["EMSR365"])
            (data / "speed.pkl").write_bytes(pickle.dumps([{"activation_id": "EMSR590"}]))
            with self.assertRaisesRegex(ValueError, "protected fires.*EMSR590"):
                maps.fit(data, data / "map", (), corrected=True)
        groups = ["EMSR365", "EMSR365", "EMSR375", "EMSR581"]
        train, stop = maps._speed_partition(groups, (), True)
        self.assertEqual(train | stop, set(range(len(groups))))
        self.assertFalse({groups[i] for i in train} & {groups[i] for i in stop})


class MapDataTests(unittest.TestCase):
    """What a corrected fit may reuse, and how it splits the fires."""
    FILES = ("speed.pkl", "hold.npz", "hold_oriented.npy", "arrival_X.npy", "arrival_minutes.npy",
             "arrival_mask.npy", "arrival_fire.npy")

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data, self.family, self.maps = (self.root / name for name in ("data", "family", "maps"))
        for folder in (self.data, self.family, self.maps):
            folder.mkdir()
        for name in self.FILES:
            (self.data / name).write_bytes(name.encode())
        (self.family / "manifest.json").write_text("{}")
        self.collected = {"corrected": True, "every": 1, "script_sha256": file_hash(maps.__file__),
                          "family_manifest_sha256": file_hash(self.family / "manifest.json"),
                          "data_sha256": {name: file_hash(self.data / name) for name in self.FILES}}
        (self.data / "collected.json").write_text(json.dumps(self.collected))
        for name in maps.MAPS:
            (self.maps / name).write_bytes(name.encode())
        (self.maps / "maps.json").write_text(json.dumps(
            {"collected": self.collected, "sha256": {name: file_hash(self.maps / name) for name in maps.MAPS}}))

    def test_a_collection_is_reused_only_with_its_family_script_and_data(self):
        maps.check(self.data, self.family, self.maps)
        for path, message in [(self.data / "hold.npz", "data files differ"),
                              (self.family / "manifest.json", "another family"),
                              (self.maps / maps.MAPS[0], "a map differs")]:
            with self.subTest(path=path.name):
                before = path.read_bytes()
                path.write_bytes(before + b" ")
                with self.assertRaisesRegex(ValueError, message):
                    maps.check(self.data, self.family, self.maps)
                path.write_bytes(before)
        for key, value, message in [("script_sha256", "another", "another version"),
                                    ("every", 7, "complete corrected collection")]:
            with self.subTest(key=key):
                (self.data / "collected.json").write_text(json.dumps({**self.collected, key: value}))
                with self.assertRaisesRegex(ValueError, message):
                    maps.check(self.data, self.family)
        (self.data / "collected.json").write_text(json.dumps({**self.collected, "seconds": 1}))
        with self.assertRaisesRegex(ValueError, "another collection"):
            maps.check(self.data, self.family, self.maps)

    @unittest.skipUnless(find_spec("torch"), "requires torch")
    def test_speed_samples_are_tied_to_the_flights_they_come_from(self):
        def write(value):
            (self.data / "speed.pkl").write_bytes(pickle.dumps([{"activation_id": "EMSR365", "value": value, "forcing": [
                {"start_s": 0.0}]}]))

        def derive(data):
            import torch
            return {"value": torch.tensor([data[0]["value"]])}

        with patch.object(maps, "_speed_samples", side_effect=derive) as samples:
            for value in (1, 1, 2):
                write(value)
                self.assertEqual(int(maps._speed_data(self.data)[1]["value"]), value)
            (self.data / "speed_samples.pt").write_bytes(b"a cache of unknown origin is not read")
            maps._speed_data(self.data)
        self.assertEqual(samples.call_count, 2)

    def test_corrected_parts_keep_the_areas_of_a_fire_together(self):
        fires = np.repeat([f"EMSR{fire}_AOI0{area}" for fire in range(10) for area in (1, 2)], 3)
        for seed in range(5):
            parts = maps._parts(fires, np.random.default_rng(seed), activations=True)
            groups = [{fire[:-6] for fire in fires[part]} for part in parts.values()]
            self.assertEqual([len(group) for group in groups], [2, 2, 6])
            self.assertEqual(len(set.union(*groups)), 10)
        # The old commands split by mapped area, and so reproduce their maps.
        parts = maps._parts(fires, np.random.default_rng(0))
        self.assertEqual([len(set(fires[part])) for part in parts.values()], [4, 4, 12])

    @unittest.skipUnless(find_spec("torch"), "requires torch")
    def test_the_corrected_water_fit_reads_the_projections_of_the_policy(self):
        import torch

        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        rng = np.random.default_rng(42)
        x = rng.normal(size=(100, 21)).astype(np.float32)
        oriented = np.stack([rng.uniform(-2, 2, 100), rng.uniform(-3, 3, 100)], 1).astype(np.float32)
        labels = (x[:, 0] > 0).astype(np.float32)
        fires = np.repeat([f"EMSR{i}" for i in range(10)], 10)
        np.savez(self.data / "hold.npz", X=x, y=labels, fire=fires)
        np.save(self.data / "hold_oriented.npy", oriented)
        actual, _ = maps._fit_hold(self.data, (), corrected=True)
        # The same as fitting rows that already hold what action_features would read.
        x[:, 3], x[:, 4] = np.clip(oriented[:, 0], -1, 1), np.clip(oriented[:, 1], -1.5, 1.5)
        np.savez(self.data / "hold.npz", X=x, y=labels, fire=fires)
        expected, _ = maps._fit_hold(self.data, ())
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name])
        (self.data / "hold_oriented.npy").unlink()
        with self.assertRaises(FileNotFoundError):
            maps._fit_hold(self.data, (), corrected=True)


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = temporary.name
        self.launch = ROOT / "experiments/corrected-family/train.sh"
        self.env = {"PATH": os.environ["PATH"], "RUNS": self.directory, "OUT": f"{self.directory}/out"}

    def stub(self, preflight_status=0):
        """A Python that passes or fails the preflight, and prints the training command."""
        stub = Path(self.directory) / "python"
        stub.write_text(f"""#!/bin/sh
case "$1" in
  *preflight.py) printf '%s\\n' "$@" > "{self.directory}/preflight"; echo COMPARE1 COMPARE2; exit {preflight_status};;
esac
printf '%s\\n' "$@"
""")
        stub.chmod(0o700)
        return str(stub)

    def test_launcher_stops_when_the_preflight_refuses(self):
        refused = subprocess.run([self.launch, "42"], env={**self.env, "PYTHON": self.stub(1), "UPDATES": "500"},
                                 capture_output=True, text=True)
        self.assertNotEqual(refused.returncode, 0)
        self.assertNotIn("pandion.geographic_ppo", refused.stdout)
        self.assertFalse(Path(self.env["OUT"]).exists())

    def test_launcher_refuses_a_missing_length(self):
        missing = subprocess.run([self.launch, "42"], env={**self.env, "PYTHON": sys.executable},
                                 capture_output=True, text=True)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("refusing to train: UPDATES", missing.stderr)
        self.assertFalse(Path(self.env["OUT"]).exists())

    def test_launcher_checks_the_baseline_and_uses_headline_recipe(self):
        got = subprocess.check_output([self.launch, "42"], env={**self.env, "PYTHON": self.stub(), "UPDATES": "500"},
                                      text=True).splitlines()
        directory = self.directory
        base = f"{directory}/corrected-baseline-20261226"
        checked = (Path(directory) / "preflight").read_text().splitlines()
        self.assertEqual(checked[1:], shlex.split(f"""--scenarios-dir {base}/training-family
            --imagery-dir {base}/training-images --maps {base}/maps-all --updates 500"""))
        expected = shlex.split(f"""-u -m pandion.geographic_ppo --select --candidates 1
          --scenarios-dir {base}/training-family --imagery-dir {base}/training-images --device auto
          --ppo-epochs 4 --minibatches 4 --gae-lambda 0.95 --reward-scaling --target-kl 0.02
          --entropy-coef 0.01 --entropy-coef-final 0.001 --input-mode image --thermal --measured-intensity
          --action-mode frontier --fleet-size 2 --skip-forced --drop-bonus 0 --augment --slot-features
          --drop-distances 0 --gamma 1.0 --reward-reference heuristic --action-features --action-skip
          --learned-speed {base}/maps-all/learned_spread.npz --learned-hold {base}/maps-all/learned_hold.npz
          --learned-burn {base}/maps-all/learned_arrival.npz --water-on-burning --drop-cap none
          --exclude-activations COMPARE1 COMPARE2 --selection-activations EMSR719 EMSR892 EMSR632 EMSR457
          --updates 500 --episodes-per-update 32 --checkpoint-every 25 --eval-every 25
          --rollout-workers 9 --vine-states 4 --vine-actions 4 --seed 42 --state {directory}/out/seed42.state --continue-state
          --checkpoint {directory}/out/seed42.pt --output {directory}/out/seed42.json --selection-reference --target-state
          --keep-last-evaluations 3""")
        self.assertEqual(got, expected)
