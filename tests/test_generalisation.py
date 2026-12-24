"""Checks for the generalisation experiment of docs/GENERALISATION_PLAN.md: folds, leaks and verdict. No training."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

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


class LeakTests(unittest.TestCase):
    def test_left_out_fires_must_be_absent_from_training_and_maps(self):
        others = [f"EMSR{i}" for i in range(100, 114)]
        trained = [fire for fire in CASES if fire not in G.FOLDS[2]] + others
        report = lambda fires: {"dataset": {"splits": {"development": [{"activation_id": f"{fire}_AOI01"} for fire in fires]}}}
        maps = {"excluded": list(G.FOLDS[2]), "training_fires": trained}
        G.check_fold(2, report(trained), maps)
        for wrong in ("EMSR375", "EMSR837", "EMSR719"):
            with self.assertRaisesRegex(ValueError, wrong):
                G.check_fold(2, report([*trained[1:], wrong]), maps)
        with self.assertRaisesRegex(ValueError, "maps were fitted"):
            G.check_fold(2, report(trained), {**maps, "excluded": ["EMSR375"]})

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
    def test_parts_are_whole_areas_and_disjoint(self):
        maps = load("fit_maps")
        fires = np.repeat([f"EMSR{i}" for i in range(20)], 3)
        parts = maps._parts(fires, np.random.default_rng(0))
        self.assertTrue((sum(part.astype(int) for part in parts.values()) == 1).all())
        self.assertEqual([len(set(fires[parts[k]])) for k in ("test", "stop", "fit")], [4, 4, 12])
        self.assertEqual(set(maps.SELECTION) | {maps.UNSEEN}, G.NEVER_TRAINED)
        self.assertEqual(set(maps.MAPS), set(G.MAP_KEYS.values()))


if __name__ == "__main__":
    unittest.main()
