"""Checks for the generalisation experiment of docs/GENERALISATION_PLAN.md: folds, leaks and verdict. No training."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "experiments" / "generalisation"


def load(name):
    spec = importlib.util.spec_from_file_location(f"d126_{name}", FOLDER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


G = load("generalisation")
CASES = {"EMSR538": 31, "EMSR375": 28, "EMSR522": 27, "EMSR900": 24, "EMSR458": 23,
         "EMSR578": 21, "EMSR583": 20, "EMSR597": 20, "EMSR704": 18, "EMSR898": 18}


def rows(outside=-5.0, inside=-5.0, by_fire=None):
    out = []
    for fire, count in CASES.items():
        shift = (by_fire or {}).get(fire, 0.0)
        for i in range(count + 2):                          # the last two are not difficult and must not count
            hard = i < count
            row = {"scenario_id": f"{fire}-{i}", "fire": fire, "growth_ha": 80.0 if hard else 30.0, "direct_attack": 100.0, "fair_rule": 110.0}
            for fold in G.FOLDS:
                gain = outside if fold == G.FOLD_OF[fire] else inside
                row[f"fold{fold}"] = 100.0 + (gain + shift if hard else 500.0)
            out.append(row)
    return out


class VerdictTests(unittest.TestCase):
    def test_evaluate_resumes_from_recorded_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            record = {"rows": rows(outside=-1.0, inside=-4.0)}
            (out / "evaluation.json").write_text(json.dumps(record))
            ppo = SimpleNamespace(load_geographic_split=None, with_fleet=None, with_water_model=None)
            with patch.dict(sys.modules, {"pandion.geographic_ppo": ppo}), \
                    patch.object(G, "ProcessPoolExecutor", side_effect=AssertionError("flew again")):
                result = G.evaluate(out, out, workers=1)
            self.assertEqual(result, G.score(record["rows"]))
            self.assertEqual(result, json.loads((out / "verdict.json").read_text()))
            self.assertEqual(record, json.loads((out / "evaluation.json").read_text()))
            with self.assertRaisesRegex(ValueError, "evaluation.json already exists"):
                G.evaluate(out, out, workers=1)
            (out / "evaluation.json").unlink()
            with self.assertRaisesRegex(ValueError, "verdict.json.*evaluation.json"):
                G.evaluate(out, out, workers=1)

    def test_folds_are_the_published_ones(self):
        self.assertEqual(sorted(G.FOLD_OF), sorted(CASES))
        self.assertEqual([sum(CASES[f] for f in fires) for fires in G.FOLDS.values()], [49, 46, 47, 44, 44])
        text = (ROOT / "docs/GENERALISATION_PLAN.md").read_text()
        for fold, fires in G.FOLDS.items():
            self.assertIn(f"| {fold} | {', '.join(fires)} |", text)

    def test_each_verdict(self):
        noisy = {fire: (12.0 if i % 2 else -12.0) for i, fire in enumerate(CASES)}
        for given, verdict in ((rows(), "it generalises"), (rows(outside=-3.0), "it generalises"), (rows(outside=-1.0), "it memorises"),
                               (rows(outside=2.0), "it memorises"), (rows(by_fire=noisy), "not clear"), (rows(inside=1.0), "no verdict")):
            with self.subTest(verdict=verdict):
                self.assertTrue(G.score(given)["verdict"].startswith(verdict))

    def test_outside_uses_only_the_network_that_never_saw_the_fire(self):
        result = G.score(rows(outside=-1.0, inside=-4.0))
        self.assertEqual((result["outside_ha"], result["inside_ha"], result["share_kept"]), (-1.0, -4.0, 0.25))
        self.assertEqual(result["outside_minus_inside_ci95"], [3.0, 3.0])
        self.assertEqual(result["difficult_cases"], 230)
        self.assertEqual(result["other"]["difficult, minus the fair rule"]["outside_ha"], -11.0)

    def test_missing_cases_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "expected 230"):
            G.score([row for row in rows() if row["fire"] != "EMSR583"])
        with self.assertRaisesRegex(ValueError, "repeated"):
            G.score(rows() + rows()[:1])
        swapped = rows()
        next(row for row in swapped if row["fire"] == "EMSR538" and row["growth_ha"] > 50)["growth_ha"] = 30.0
        next(row for row in swapped if row["fire"] == "EMSR375" and row["growth_ha"] < 50)["growth_ha"] = 80.0
        with self.assertRaisesRegex(ValueError, "per fold differ"):
            G.score(swapped)


def fold_files(fold, trained=None, chosen=G.SELECTION):
    """Report and map record of a sound fold."""
    trained = trained or [fire for fire in CASES if fire not in G.FOLDS[fold]] + [f"EMSR{i}" for i in range(100, 114)]
    split = lambda fires: [{"activation_id": f"{fire}_AOI01"} for fire in fires]
    return ({"seed": 42, "updates": 250, "dataset": {"splits": {"development": split(trained), "selection": split(sorted(chosen))}}},
            {"excluded": list(G.FOLDS[fold]), "training_fires": trained})


class LeakTests(unittest.TestCase):
    def test_left_out_fires_must_be_absent_from_training_and_maps(self):
        report, maps = fold_files(2)
        G.check_fold(2, report, maps)
        for wrong in ("EMSR375", "EMSR837", "EMSR719"):
            with self.assertRaisesRegex(ValueError, wrong):
                G.check_fold(2, fold_files(2, [*maps["training_fires"][1:], wrong])[0], maps)
        with self.assertRaisesRegex(ValueError, "maps were fitted"):
            G.check_fold(2, report, {**maps, "excluded": ["EMSR375"]})
        with self.assertRaisesRegex(ValueError, "chosen on"):
            G.check_fold(2, fold_files(2, chosen={"EMSR457", "EMSR632", "EMSR719", "EMSR375"})[0], maps)

    def test_report_weights_and_maps_must_belong_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "fold2").mkdir()
            (out / "maps-fold2").mkdir()
            digest = lambda path: sha256(path.read_bytes()).hexdigest()
            report, maps = fold_files(2)
            weights = out / "fold2/seed42.pt"
            weights.write_bytes(b"weights")
            for name in G.MAP_KEYS.values():
                (out / "maps-fold2" / name).write_bytes(name.encode())
            maps["sha256"] = {name: digest(out / "maps-fold2" / name) for name in G.MAP_KEYS.values()}
            report["artifact"] = {"checkpoint_sha256": digest(weights), "auxiliary_sha256": {k: maps["sha256"][v] for k, v in G.MAP_KEYS.items()}}
            (out / "fold2/seed42.json").write_text(json.dumps(report))
            (out / "maps-fold2/maps.json").write_text(json.dumps(maps))
            G.check_files(2, out)
            with self.assertRaisesRegex(ValueError, "250 updates"):
                G.check_files(2, out, updates=3)
            for path, message in ((weights, "weights are not"), (out / "maps-fold2/learned_hold.npz", "learned_hold.npz is not")):
                good = path.read_bytes()
                path.write_bytes(b"another fold")
                with self.assertRaisesRegex(ValueError, message):
                    G.check_files(2, out)
                path.write_bytes(good)

    def test_train_script_leaves_out_the_fold_and_keeps_the_recipe(self):
        def options(script, *arguments, **environment):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "maps-fold3").mkdir(); (root / "maps-fold3/maps.json").write_text("{}")
                fake = root / "python"
                fake.write_text(f'#!/bin/sh\ncase "$*" in *geographic_ppo*) echo "$@" > {root}/options;; *" check "*) ;; *) exec {sys.executable} "$@";; esac\n')
                fake.chmod(0o755)
                subprocess.run([str(ROOT / "experiments" / script), *arguments], check=True, capture_output=True,
                               env={**os.environ, "PYTHON": str(fake), "RUNS": "R", "OUT": str(root), **environment})
                return (root / "options").read_text().replace(str(root), "OUT").split()

        recipe, fold = options("headline-d107/train.sh", "42"), options("generalisation/train.sh", "3")
        at = fold.index("--exclude-activations")
        self.assertEqual(fold[at + 1:at + 4], ["EMSR522", "EMSR597", "EMSR837"])
        held = recipe.index("--holdout-activation")
        self.assertEqual(recipe[held + 1], "EMSR837_AOI06")
        for option, name in (("--learned-speed", "spread"), ("--learned-hold", "hold"), ("--learned-burn", "arrival")):
            self.assertEqual(fold[fold.index(option) + 1], f"OUT/maps-fold3/learned_{name}.npz")
        rest = fold[:at] + fold[at + 4:]
        rest = [word.replace("OUT/fold3/", "OUT/").replace("OUT/maps-fold3/", "R/geographic-free-water-20261126/") for word in rest]
        self.assertEqual(rest, recipe[:held] + recipe[held + 2:])


class MapTests(unittest.TestCase):
    def test_collect_retries_after_an_interrupted_write(self):
        maps = load("fit_maps")
        scenario = {"activation_id": "EMSR538_AOI01"}
        ppo = SimpleNamespace(load_geographic_split=lambda *_: [scenario], with_fleet=lambda scenarios, _: scenarios)
        row = {"fire": scenario["activation_id"], "hold": [([1], 0)], "hold_oriented": [(0.1, 0.2)], "arrival": [([1], [2], [3])], "speed": {}}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"pandion.geographic_ppo": ppo}), \
                patch.object(maps, "get_context") as context, patch.object(maps, "file_hash", return_value="hash"):
            runs, data = Path(tmp), Path(tmp) / "data"
            context.return_value.Pool.return_value.__enter__.return_value.imap.return_value = [row]
            with patch.object(maps.np, "save", side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    maps.collect(runs, data, workers=1)
            self.assertFalse(data.exists())
            partial = runs / "data.partial"
            self.assertTrue((partial / "hold.npz").is_file())
            (partial / "stale").touch()
            maps.collect(runs, data, workers=1)
            self.assertEqual(json.loads((data / "collected.json").read_text())["scenarios"], 1)
            np.testing.assert_array_equal(np.load(data / "hold_oriented.npy"), np.array([[0.1, 0.2]], np.float32))
            self.assertFalse((data / "stale").exists())
            self.assertFalse(partial.exists())
            context.reset_mock()
            with self.assertRaisesRegex(ValueError, "already exists"):
                maps.collect(runs, data, workers=1)
            context.assert_not_called()

    def test_fit_retries_after_an_interrupted_fit(self):
        maps = load("fit_maps")
        torch = SimpleNamespace(set_num_threads=lambda _: None)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"torch": torch}), \
                patch.object(maps, "_speed_data", return_value=([{"activation_id": "EMSR538_AOI01"}], {})), \
                patch.object(maps, "_fit_speed", return_value=({"weights": [1]}, 0.1)), \
                patch.object(maps, "_fit_arrival", return_value=({"weights": [3]}, {})):
            data, out = Path(tmp), Path(tmp) / "maps"
            (data / "collected.json").write_text("{}")
            with patch.object(maps, "_fit_hold", side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    maps.fit(data, out, ())
            self.assertFalse(out.exists())
            partial = data / "maps.partial"
            self.assertTrue((partial / maps.MAPS[0]).is_file())
            (partial / "stale").touch()
            with patch.object(maps, "_fit_hold", return_value=({"weights": [2]}, {})):
                info = maps.fit(data, out, ())
            self.assertEqual(info, json.loads((out / "maps.json").read_text()))
            self.assertEqual(info["training_fires"], ["EMSR538"])
            self.assertEqual(set(info["sha256"]), set(maps.MAPS))
            self.assertFalse((out / "stale").exists())
            self.assertFalse(partial.exists())
            with self.assertRaisesRegex(ValueError, "already exists"):
                maps.fit(data, out, ())

    def test_parts_are_whole_areas_and_disjoint(self):
        maps = load("fit_maps")
        fires = np.repeat([f"EMSR{i}" for i in range(20)], 3)
        parts = maps._parts(fires, np.random.default_rng(0))
        self.assertTrue((sum(part.astype(int) for part in parts.values()) == 1).all())
        self.assertEqual([len(set(fires[parts[k]])) for k in ("test", "stop", "fit")], [4, 4, 12])
        self.assertEqual(set(maps.SELECTION) | {maps.UNSEEN}, G.NEVER_TRAINED)
        self.assertEqual(set(maps.MAPS), set(G.MAP_KEYS.values()))


class RunMapsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.comparison = self.out / "maps-compared.json"
        (self.out / "data").mkdir()
        (self.out / "data/collected.json").touch()
        self.fake = self.out / "python"
        self.fake.write_text(r"""#!/bin/sh
set -eu
case "$2" in
  fit) mkdir "$6"; touch "$6/maps.json"; printf '%s\n' "$@" > "$6/args";;
  compare) echo '{"compared": true}'; exit "$COMPARE_STATUS";;
  fires) echo EMSR538 EMSR898;;
  *) exit 99;;
esac
""")
        self.fake.chmod(0o755)

    def run_maps(self, *folds, compare_status="0", out=None):
        return subprocess.run([str(FOLDER / "run_maps.sh"), *folds], capture_output=True, text=True,
                              env={**os.environ, "PYTHON": str(self.fake), "RUNS": str(self.out),
                                   "OUT": str(out or self.out), "COMPARE_STATUS": compare_status})

    def test_run_maps_skips_finished_fold(self):
        (self.out / "maps-fold1").mkdir()
        (self.out / "maps-fold1/maps.json").write_text("completed")
        result = self.run_maps("1", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("fold 1: already fitted", result.stdout)
        self.assertEqual((self.out / "maps-fold1/maps.json").read_text(), "completed")
        self.assertTrue((self.out / "maps-fold2/maps.json").is_file())

    def test_run_maps_retries_missing_comparison(self):
        (self.out / "maps-all").mkdir()
        (self.out / "maps-all/maps.json").touch()
        result = self.run_maps()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {"compared": True})
        self.assertEqual(result.stdout, self.comparison.read_text())

    def test_run_maps_stops_on_failed_comparison(self):
        result = self.run_maps("1", compare_status="7")
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertFalse(self.comparison.exists())
        self.assertFalse((self.out / "maps-fold1").exists())

    def test_run_maps_turns_are_opt_in(self):
        result = self.run_maps("1")
        self.assertEqual(result.returncode, 0, result.stderr)
        default = (self.out / "maps-fold1/args").read_text().splitlines()
        self.assertNotIn("--turns", default)
        result = self.run_maps("--turns", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        turned = (self.out / "maps-fold2/args").read_text().splitlines()
        self.assertEqual(turned[turned.index("--turns"):], ["--turns", "--exclude", "EMSR538", "EMSR898"])

    def test_run_maps_turns_reuse_the_d126_collection(self):
        source = self.out / "generalisation-d126"
        source.mkdir()
        (self.out / "data").rename(source / "data")
        out = self.out / "turned"
        result = self.run_maps("--turns", out=out)
        self.assertEqual(result.returncode, 0, result.stderr)
        args = (out / "maps-all/args").read_text().splitlines()
        self.assertEqual(args[args.index("--data") + 1], str(source / "data"))
        self.assertFalse((out / "data").exists())


if __name__ == "__main__":
    unittest.main()
