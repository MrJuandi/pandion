from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.rules import against_networks, limited

joint = import_module("experiments.joint-decision.summarize")


class RuleComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.runs = self.root / "runs"
        self.rules = self.root / "rules"
        self.recorded = self.runs / "geographic-free-water-20261126"

    def write(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows), encoding="utf-8")

    def test_development_requires_all_unique_expected_ids(self):
        ids = ("a", "b")
        rows = [{"id": name, "group": "area", "growth": 2, "ha": 1} for name in ids]
        for seed in range(1, 4):
            self.write(self.recorded / f"flown_v{seed}.json", rows)
        for name in ("finish_urgent_heuristic", "finish_dimmest_heuristic", "direct"):
            self.write(self.rules / "design" / f"{name}.json", rows)
        with patch("experiments.rules.common.load_stage", return_value=[{"scenario_id": name} for name in ids]):
            self.assertEqual(len(against_networks.development(self.runs, self.rules, ("design",))), 2)
            for bad, reason in ((rows[:1], "missing"), (rows + rows[:1], "duplicate"), ([rows[0], {**rows[1], "id": "c"}], "unexpected")):
                with self.subTest(reason=reason):
                    self.write(self.rules / "design" / "direct.json", bad)
                    with self.assertRaisesRegex(ValueError, reason):
                        against_networks.development(self.runs, self.rules, ("design",))

    def test_a_rule_that_has_not_flown_yet_is_named(self):
        for seed in range(1, 4):
            self.write(self.recorded / f"flown_v{seed}.json", [{"id": "a", "ha": 1}])
        with patch("experiments.rules.common.load_stage", return_value=[{"scenario_id": "a"}]):
            with self.assertRaisesRegex(SystemExit, "finish_urgent_heuristic.json is missing: fly it first"):
                against_networks.development(self.runs, self.rules, ("design",))

    def test_the_limited_rule_needs_a_criterion_and_flies_once(self):
        out = self.root / "limited"
        out.mkdir()
        command = ["limited", "test", "--runs", str(self.runs), "--out", str(out)]
        with patch("sys.argv", command), patch.object(limited, "load_stage", side_effect=AssertionError("flew")):
            with self.assertRaisesRegex(SystemExit, "CRITERION.md first"):
                limited.main()
            (out / "CRITERION.md").write_text("written before")
            self.write(out / "selection.json", [])
            with self.assertRaisesRegex(SystemExit, "once"):
                limited.main()

    def test_unseen_requires_all_expected_ids_in_an_existing_cache(self):
        rows = self.unseen_rows()
        out = self.rules / "unseen.json"
        for bad, reason in ((rows[:1], "missing"), (rows + rows[:1], "duplicate")):
            with self.subTest(reason=reason):
                self.write(out, bad)
                with self.assertRaisesRegex(ValueError, reason):
                    against_networks.unseen(self.runs, out, 1)

    def unseen_rows(self):
        self.write(self.recorded / "unseen.json", [
            {"id": sid, "kind": kind, "ha": 1}
            for sid in ("a", "b")
            for kind in ("v1", "v2", "v3", "no_intervention", "fair_burning")
        ])
        return [{"id": sid, "area": "area", "initial": 1, "direct": 1, "urgent": 1, "dimmest": 1} for sid in ("a", "b")]

    def test_unseen_validates_fresh_flights_before_publishing(self):
        rows = self.unseen_rows()
        out = self.rules / "unseen.json"
        out.parent.mkdir()
        scenarios = [{"scenario_id": row["id"], "activation_id": "EMSR837"} for row in rows]
        with (patch("pandion.geographic_split.load_geographic_split", side_effect=[scenarios, [], scenarios, []]),
              patch("pandion.geographic_split.with_fleet", return_value=scenarios),
              patch("pandion.geographic_split.with_water_model", return_value=scenarios),
              patch.object(against_networks, "get_context") as context):
            pool = context.return_value.Pool.return_value.__enter__.return_value
            pool.map.return_value = rows[:1]
            with self.assertRaisesRegex(ValueError, "missing"):
                against_networks.unseen(self.runs, out, 1)
            self.assertFalse(out.exists())
            pool.map.return_value = rows
            self.assertEqual(len(against_networks.unseen(self.runs, out, 1)), 2)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), rows)

    def test_rule_comparison_requests_ten_thousand_draws(self):
        rows = [{"area": label, "growth": 1, **dict.fromkeys(("v1", "v2", "v3", *against_networks.RULES), 1)}
                for label in ("one", "two")]
        with (patch.object(against_networks, "block_bootstrap_ci", return_value=[0, 0]) as block,
              patch.object(against_networks, "seed_block_bootstrap_ci", return_value=[0, 0]) as seeded,
              redirect_stdout(StringIO())):
            against_networks.table("test", rows)
        for bootstrap in (block, seeded):
            bootstrap.assert_called()
            self.assertTrue(all(call.kwargs == {"draws": 10_000} for call in bootstrap.call_args_list))


class JointComparisonTests(unittest.TestCase):
    def rows(self, *teams):
        return [{"scenario_id": name, "activation_id": name, **{team: {"ha": 1, "seconds": 1} for team in teams}}
                for name in ("a", "b")]

    def test_turning_comparison_can_use_one_network(self):
        result = joint.table(self.rows("v1", "v1_turned"), {})
        self.assertEqual(result["teams"]["v1_turned"]["minus v1 alone"], [0, 0, 0])
        self.assertNotIn("main measure, few areas", result)

    def test_three_alone_are_a_reference_without_the_turned_ensemble(self):
        result = joint.table(self.rows("v1", "v2", "v3", "three"), {})
        self.assertEqual(result["teams"]["three"]["minus mean of the three alone"], [0, 0, 0])

    def test_a_single_team_needs_a_reference(self):
        rows = self.rows("three_turned")
        with self.assertRaisesRegex(ValueError, "No comparable"):
            joint.table(rows, {})
        result = joint.table(rows, {"rule": {"a": 2, "b": 2}})
        self.assertEqual(result["teams"]["three_turned"]["minus rule"], [-1, -1, -1])
