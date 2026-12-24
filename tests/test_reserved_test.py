"""Checks for the reserved test: the criterion of docs/RESERVED_TEST.md and its single opening. No reserved flight."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pandion import reserved_test
from pandion.reserved_test import (OPENING, RULES, SEEDS, check_reserved_shape, differences_from_published, main,
                                   open_reserved, rehearse, score, upper_limit)


def rows(fair=(3.0, 3.0), direct=(0.0, 0.0), spread=0.0, policy=20.0):
    """24 rows like the reserved split; ``fair`` and ``direct`` give rule minus policy in each fire."""
    out = []
    for f, fire in enumerate(("EMSR592", "EMSR600")):
        for base in range(4):
            shift = spread * (1 if base % 2 else -1)
            for variant in range(3):
                out.append({"scenario_id": f"geographic-res-{fire.lower()}-0{base}-mf0{variant}", "activation_id": fire,
                            **{seed: policy for seed in SEEDS}, "fair_rule": policy + fair[f] + shift,
                            "direct_attack": policy + direct[f] + shift, "hold_aware_burning_only": policy,
                            "heuristic": policy + 4, "no_intervention": policy + 10})
    return out


class CriterionTests(unittest.TestCase):
    def test_upper_limit_matches_a_direct_bootstrap_of_configurations_inside_fires(self):
        given = rows()
        diff = np.random.default_rng(5).normal(size=24)
        means = diff.reshape(2, 4, 3).mean(axis=2)
        rng = np.random.default_rng(0)
        first, second = (means[f][rng.integers(0, 4, (10000, 4))].mean(axis=1) for f in (0, 1))
        self.assertAlmostEqual(upper_limit(diff, given), float(np.percentile((first + second) / 2, 99)), places=12)

    def test_variants_of_a_configuration_are_not_independent(self):
        # Opposite variants inside every configuration cancel, so the resampled mean cannot move.
        self.assertAlmostEqual(upper_limit(np.array([-3.0, 0.0, 3.0] * 8), rows()), 0.0)

    def test_every_outcome_gives_its_own_sentence(self):
        cases = (
            (rows(direct=(1.0, 1.0)), (True, True, True), "burned 3.00 ha less.*not worse than.*burned less than direct"),
            (rows(), (True, True, False), "burned 3.00 ha less.*by more than 1 ha$"),
            (rows(direct=(-2.0, -2.0)), (True, False, None), "does not show that it matches direct attack alone$"),
            (rows(fair=(0.4, 0.4)), (True, True, False), "0.40 ha less.*; the difference is small;"),
            (rows(fair=(0.5, 0.5), spread=3.0), (False, None, None), "was not confirmed"),
            (rows(fair=(-1.0, -1.0)), (False, None, None), "did not hold"),
            (rows(fair=(0.0, 0.0)), (False, None, None), "did not hold"),
        )
        for given, verdict, sentence in cases:
            with self.subTest(sentence=sentence):
                result = score(given)
                self.assertEqual((result["primary"], result["not_worse_than_direct_attack"],
                                  result["better_than_direct_attack"]), verdict)
                self.assertRegex(result["sentence"], sentence)

    def test_both_fires_must_improve(self):
        result = score(rows(fair=(9.0, -0.5)))
        self.assertLess(result["policy_minus"]["fair_rule"]["upper_limit"], 0)
        self.assertFalse(result["primary"])

    def test_margin_is_strict(self):
        self.assertFalse(score(rows(direct=(-1.0, -1.0)))["not_worse_than_direct_attack"])

    def test_policy_is_the_mean_of_the_three_networks(self):
        given = rows()
        for row in given:
            row.update(seed42=10.0, seed43=20.0, seed44=33.0)
        result = score(given)
        self.assertAlmostEqual(result["burned_ha"]["policy"]["all"], 21.0)
        self.assertAlmostEqual(result["policy_minus"]["fair_rule"]["per_seed"]["seed42"], -13.0)

    def test_a_failed_flight_fails_the_criterion_and_bad_rows_are_rejected(self):
        given = rows()
        given[3] = {**{key: given[3][key] for key in ("scenario_id", "activation_id")}, "error": "ValueError: x"}
        result = score(given)
        self.assertFalse(result["primary"])
        self.assertEqual(list(result["failed_flights"]), [given[3]["scenario_id"]])
        with self.assertRaisesRegex(ValueError, "unique"):
            score(rows() + rows()[:1])
        given = rows(); given[0]["seed42"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            score(given)

    def test_shape_of_the_split(self):
        check_reserved_shape(rows())
        for wrong in (rows()[:-1], rows()[:12], [{**r, "activation_id": "EMSR592"} for r in rows()]):
            with self.assertRaisesRegex(ValueError, "unexpected reserved split"):
                check_reserved_shape(wrong)


class FlightTests(unittest.TestCase):
    def test_controller_failures_are_recorded_and_machine_faults_stop_the_run(self):
        item = (None, None, None, {"scenario_id": "s", "activation_id": "a"}, RULES)
        with patch.object(reserved_test, "_evaluate_row", side_effect=ValueError("bad action")):
            self.assertEqual(reserved_test._fly_row(item),
                             {"scenario_id": "s", "activation_id": "a", "error": "ValueError: bad action"})
        for fault in (MemoryError(), OSError("disk")):
            with patch.object(reserved_test, "_evaluate_row", side_effect=fault), self.assertRaises(type(fault)):
                reserved_test._fly_row(item)

    def _patched(self, flown):
        def load(split, _):
            self.loaded.append(split)
            return rows() if split == "reserved" else [
                {"scenario_id": f"{split}-{fire}", "activation_id": fire} for fire in ("EMSR837_AOI03", "EMSR590", "EMSR578")]
        self.loaded = []
        for patcher in (patch.object(reserved_test, "verify_inputs"), patch.object(reserved_test, "merged_commit", return_value="c0"),
                        patch.object(reserved_test, "_provenance", return_value={"execution": reserved_test.execution_provenance()}),
                        patch("pandion.geographic_ppo.load_geographic_split", side_effect=load)):
            patcher.start(); self.addCleanup(patcher.stop)
        fly = patch.object(reserved_test, "fly", **flown)
        self.addCleanup(fly.stop)
        return fly.start()

    def test_rehearsal_flies_only_unseen_scenarios_and_reports_differences(self):
        fly = self._patched({"return_value": rows()})
        with tempfile.TemporaryDirectory() as tmp:
            record = rehearse(Path(tmp), Path(tmp) / "rehearsal.json", 1)
        self.assertNotIn("reserved", self.loaded)
        self.assertEqual([s["scenario_id"] for s in fly.call_args.args[1]], ["development-EMSR837_AOI03", "validation-EMSR590"])
        self.assertFalse(record["reproduces_published"])
        self.assertIn("n: 24 instead of 312", record["differences"])
        self.assertNotIn("sentence", record["result"])

    def test_published_summary_matches_itself(self):
        published = json.loads((reserved_test.PACKAGE / "expected-summary.json").read_text())
        unseen = published["holdout"]
        result = {"n": 312, "burned_ha": {"policy": {"all": unseen["free_water"]["policy"]}}, "policy_minus": {}}
        for ours, theirs in reserved_test.PUBLISHED.items():
            result["burned_ha"][ours] = {"all": unseen["references"][theirs]}
            result["policy_minus"][ours] = {"per_seed": dict(unseen["free_water"][f"per_seed_minus_{theirs}"])}
        self.assertEqual(differences_from_published(result, published), [])
        result["policy_minus"]["heuristic"]["per_seed"]["seed43"] += 0.01
        self.assertEqual(len(differences_from_published(result, published)), 1)

    def test_the_split_opens_once(self):
        fly = self._patched({"side_effect": [MemoryError(), rows()]})
        with tempfile.TemporaryDirectory() as tmp:
            runs, rehearsal = Path(tmp), Path(tmp) / "rehearsal.json"
            good = {"set": "unseen", "reproduces_published": True, "execution": reserved_test.execution_provenance()}
            stale = {**good, "execution": {**good["execution"], "source_sha256": "old"}}
            for content, message in (({**good, "reproduces_published": False}, "does not reproduce"), (stale, "rehearse again")):
                rehearsal.write_text(json.dumps(content))
                with self.assertRaisesRegex(ValueError, message):
                    open_reserved(runs, rehearsal, 1)
            rehearsal.write_text(json.dumps(good))
            with self.assertRaisesRegex(ValueError, "only for an opening"):
                open_reserved(runs, rehearsal, 1, "memory")
            self.assertEqual((self.loaded, (runs / OPENING).exists()), ([], False))
            with self.assertRaises(MemoryError):
                open_reserved(runs, rehearsal, 1)
            with self.assertRaisesRegex(ValueError, "did not finish"):
                open_reserved(runs, rehearsal, 1)
            record = open_reserved(runs, rehearsal, 1, "out of memory")
            self.assertTrue(record["result"]["primary"])
            self.assertEqual([start["restart_reason"] for start in record["starts"]], [None, "out of memory"])
            for reason in (None, "I did not like it"):
                with self.assertRaisesRegex(ValueError, "already flown"):
                    open_reserved(runs, rehearsal, 1, reason)
            (runs / OPENING / "result.json").unlink()
            with self.assertRaisesRegex(ValueError, "already flown"):
                open_reserved(runs, rehearsal, 1, "lost result")
            self.assertEqual(fly.call_count, 2)
            with redirect_stdout(StringIO()) as shown:
                main(["score", "--rows", str(runs / OPENING / "rows.json")])
            self.assertEqual(json.loads(shown.getvalue()), record["result"])

    def test_opening_needs_the_explicit_flag_and_a_clean_merged_commit(self):
        with redirect_stderr(StringIO()) as shown, self.assertRaises(SystemExit):
            main(["open", "--rehearsal", "x.json"])
        self.assertIn("--once", shown.getvalue())

        def git(answers):
            return lambda *a: type("Done", (), {"returncode": answers[a[0]][0], "stdout": answers[a[0]][1]})()
        clean = {"status": (0, ""), "rev-parse": (0, "abc\n"), "merge-base": (0, "")}
        with patch.object(reserved_test, "_git", git(clean)):
            self.assertEqual(reserved_test.merged_commit(), "abc")
        for key, answer, message in (("status", (0, " M a.py"), "uncommitted"), ("merge-base", (1, ""), "not merged"),
                                     ("rev-parse", (128, ""), "Git checkout")):
            with patch.object(reserved_test, "_git", git({**clean, key: answer})), self.assertRaisesRegex(ValueError, message):
                reserved_test.merged_commit()

    def test_inputs_are_checked_by_hash(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "missing or different input files: .*v1.pt"):
            reserved_test.verify_inputs(Path(tmp))


if __name__ == "__main__":
    unittest.main()
