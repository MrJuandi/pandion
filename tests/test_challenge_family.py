from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from pandion.challenge_family import build_scenarios, canonical_hash, write_family


class ChallengeFamilyTests(unittest.TestCase):
    def test_build_is_repeatable_valid_and_does_not_mutate_source(self):
        source = json.loads(Path("examples/synthetic_integrated.json").read_text())
        before = deepcopy(source)
        dev, reserved = build_scenarios(source)
        again = build_scenarios(source)
        self.assertEqual(source, before)
        self.assertEqual([[canonical_hash(s) for s in group] for group in (dev, reserved)],
                         [[canonical_hash(s) for s in group] for group in again])
        self.assertEqual((len(dev), len(reserved)), (4, 4))
        for scenario in dev + reserved:
            self.assertEqual(scenario["fire"]["horizon_s"], 1200)
            self.assertEqual(scenario["aircraft"]["horizon_s"], 1200)
            self.assertEqual(scenario["water_effect"]["radius_m"], 35)
            self.assertEqual(len(scenario["observation_schedule"]), 21)
            self.assertEqual(scenario["observation_schedule"][0]["available_at_s"], 0)
            self.assertEqual(scenario["observation_schedule"][1]["available_at_s"] - 60,
                             scenario["observation_schedule"][2]["available_at_s"] - 120)

    def test_writer_only_evaluates_development_and_hashes_replays(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = write_family(root)
            report = json.loads((root / "comparison_report.json").read_text())
            self.assertEqual(manifest["replay_count"], 48)
            self.assertEqual(len(report["runs"]), 48)
            reserved = {row["scenario_id"] for row in manifest["scenarios"] if row["split"] == "reserved"}
            self.assertFalse(reserved & {row["scenario_id"] for row in report["runs"]})
            self.assertFalse(any((root / "replays" / sid).exists() for sid in reserved))
            areas = {}
            for row in report["runs"]:
                replay = json.loads((root / row["replay_file"]).read_text())
                scenario_spec = next(x for x in manifest["scenarios"] if x["scenario_id"] == row["scenario_id"])
                self.assertEqual(replay["scenario_sha256"], scenario_spec["sha256"])
                self.assertEqual(row["scenario_sha256"], scenario_spec["sha256"])
                self.assertEqual(row["affected_area_ha"], replay["affected_area_ha"])
                policies = areas.setdefault(row["scenario_id"], {})
                key = (row["policy"], row["policy_seed"])
                self.assertNotIn(key, policies)
                policies[key] = row["affected_area_ha"]
            development = {row["scenario_id"] for row in manifest["scenarios"] if row["split"] == "development"}
            self.assertEqual(areas.keys(), development)
            random_keys = [("random_valid", seed) for seed in range(10)]
            for sid, policies in areas.items():
                with self.subTest(scenario=sid):
                    self.assertLess(policies["heuristic", None], sum(policies[key] for key in random_keys) / 10)


if __name__ == "__main__":
    unittest.main()
