import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from experiments.ceiling.explain import decision, decode_plan, explain, features, match_scenarios, read_rows, simplify
from experiments.ceiling.search import RULES, fly, load_scenarios, search
from experiments.ceiling.tell import ranks, summarize
from pandion.geographic_family import build_synthetic_cems_fixture, generate_geographic_scenario
from pandion.geographic_integrated import run_geographic_integrated
from pandion.geographic_ppo import HAS_TORCH, with_fleet, with_water_model

RULE = RULES["urgent"][0]


@unittest.skipUnless(HAS_TORCH and find_spec("pyretechnics"), "requires torch and pyretechnics")
class FlightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = build_synthetic_cems_fixture("EMSR578", utm_zone=31, rows=25, cols=25)
        scenario = generate_geographic_scenario(fixture, index=0, split="development",
                                                window_rows=15, window_cols=15, horizon_s=3600.0)
        # Dry shrub, strong wind and slow refills: the fire escapes the rule, so other orders can burn less.
        scenario["fire"].update(fuel_grid=[[145] * 15 for _ in range(15)], wind_to_m_s=[4.0, 6.0])
        scenario["aircraft"]["refill_service_time_s"] = 600.0
        cls.scenario, = with_water_model(with_fleet([scenario], 2), {"burning_cells": True, "max_stacked_drops": None})
        cls.found = search((cls.scenario, 30, 1))

    def test_empty_plan_repeats_rule(self):
        area, options = fly(self.scenario, {}, RULE)
        self.assertTrue(options)
        self.assertEqual(area, run_geographic_integrated(self.scenario, RULE)["affected_area_ha"])

    def test_impossible_cell_falls_back_to_rule(self):
        self.assertEqual(fly(self.scenario, {0: (999, 999)}, RULE), fly(self.scenario, {}, RULE))

    def test_none_waits(self):
        log = []

        def record(*args):
            log.append(decision(*args))

        fly(self.scenario, {0: None}, RULE, record=record)
        first = log[0]
        self.assertEqual(first["time"], 0)
        self.assertTrue(first["changed"])
        self.assertTrue(first["wait"])
        self.assertIsNone(first["chosen"])
        self.assertIsNotNone(first["rule"])

    def test_search_is_seeded_and_its_plan_repeats_its_area(self):
        again = search((self.scenario, 30, 1))
        self.assertEqual({**again, "seconds": 0}, {**self.found, "seconds": 0})
        self.assertNotEqual(search((self.scenario, 30, 2))["plan"], self.found["plan"])
        self.assertLess(self.found["best"], self.found["urgent"])
        areas = [self.found["urgent"], *(area for _, area in self.found["curve"])]
        self.assertEqual(areas, sorted(set(areas), reverse=True))
        self.assertEqual(areas[-1], self.found["best"])
        plan = decode_plan(json.loads(json.dumps(self.found)))
        self.assertEqual(fly(self.scenario, plan, RULE)[0], self.found["best"])

    def test_explain_removes_useless_changes_and_keeps_the_area(self):
        row = {**self.found, "plan": {**self.found["plan"], "900": None}}  # a decision that never comes
        got = explain((self.scenario, row))
        self.assertLess(len(got["plan"]), len(self.found["plan"]))
        self.assertLessEqual(got["pruned_area"], self.found["best"])
        self.assertEqual(fly(self.scenario, decode_plan(got), RULE)[0], got["pruned_area"])
        self.assertEqual(set(got["alone"]), set(got["plan"]))
        for index in got["plan"]:
            fewer = {key: cell for key, cell in decode_plan(got).items() if key != int(index)}
            self.assertGreater(fly(self.scenario, fewer, RULE)[0], self.found["best"])
        changed = {str(index) for index, event in enumerate(got["log"]) if event["changed"]}
        self.assertEqual(changed, set(got["plan"]))

    def test_replay_rejects_mismatched_area_even_without_improvement(self):
        row = search((self.scenario, 0, 0))
        invalid = {**row, "best": row["urgent"] + 1}
        with self.assertRaisesRegex(ValueError, "best replay burned .* recorded"):
            explain((self.scenario, invalid))


class AnalysisTests(unittest.TestCase):
    def test_search_rejects_worse_areas(self):
        scenario = {"scenario_id": "fixture", "activation_id": "EMSR578", "water_model": {},
                    "fire": {"burn_mask": [[True]]}, "grid": {"cell_size_m": 100}}
        options = [([(0, 0)], [(0, 0)])]
        with patch("experiments.ceiling.search.fly", side_effect=lambda _s, plan, _r: (3.0 if plan else 2.0, options)) as replay:
            result = search((scenario, 4, 0))
        self.assertEqual(replay.call_count, 7)
        self.assertEqual(result["best"], result["urgent"])
        self.assertEqual(result["plan"], {})
        self.assertEqual(result["curve"], [])

    def test_features_use_cell_arrival_and_wind_from_observation(self):
        cells = [[{"fire_detected": False} for _ in range(5)] for _ in range(5)]
        for row, col in ((1, 0), (1, 3), (3, 3)):
            cells[row][col] = {"fire_detected": True, "visible_state": "burning", "arrival_time_s": 120, "thermal_byte": 30}
        obs = {
            "fire": {"cells": cells},
            "aircraft": {"position_m": [0, 100]},
            "fuel_model": [[102] * 5 for _ in range(5)],
            "elevation_m": [[0] * 5 for _ in range(5)],
            "midflame_wind_to_m_s": [3, 0],
            "cell_size_m": 100,
            "time_s": 300,
            "known_burning_drops": [[1, 3], [1, 3]],
        }
        got = features(obs, (1, 3))
        self.assertEqual(got["minutes alight"], 3)
        self.assertEqual(got["position along the wind (cells)"], 1)
        self.assertAlmostEqual(got["distance across the wind (cells)"], 2 / 3)
        self.assertEqual(got["burning cells within 2"], 1)
        self.assertEqual(got["drops already there"], 2)
        self.assertEqual(got["flight to it (km)"], 0.3)
        self.assertIsNone(features(obs, (0, 0))["minutes alight"])
        north = features({**obs, "midflame_wind_to_m_s": [0, 3]}, (1, 3))
        self.assertAlmostEqual(north["position along the wind (cells)"], -2 / 3)
        self.assertAlmostEqual(north["distance across the wind (cells)"], 1)

    def test_refuses_reserved_rows_by_activation_or_id(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rows.json"
            for row in ({"scenario_id": "renamed", "activation_id": "EMSR592"},
                        {"scenario_id": "geographic-test-emsr600-00", "activation_id": "EMSR578"}):
                path.write_text(json.dumps([row]), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "reserved fire"):
                    read_rows(path)

    def test_refuses_unknown_scenario(self):
        with self.assertRaisesRegex(ValueError, "unknown scenarios.*missing"):
            match_scenarios([], {"missing": {"scenario_id": "missing", "activation_id": "EMSR578"}})

    def test_simplify_keeps_only_the_changes_that_help(self):
        # Changes 1 and 2 save a hectare each; 0 does nothing and 3 only helps when 1 is missing.
        def area(_scenario, plan, _rule):
            return 10.0 - (1 in plan) - (2 in plan) - (3 in plan and 1 not in plan), []

        plan = {0: (0, 0), 1: (0, 1), 2: None, 3: (0, 3)}
        with patch("experiments.ceiling.explain.fly", side_effect=area):
            self.assertEqual(simplify({}, plan, RULE, 8.0), {1: (0, 1), 2: None})

    def test_reserved_fires_are_never_loaded(self):
        scenarios = [{"scenario_id": name, "activation_id": name, "water_model": {}} for name in ("EMSR578", "EMSR592", "EMSR600")]
        with patch("pandion.geographic_ppo.load_geographic_split", side_effect=lambda split, _: scenarios if split == "development" else []), \
                patch("pandion.geographic_ppo.with_fleet", side_effect=lambda chosen, _: chosen), \
                patch("pandion.geographic_ppo.with_water_model", side_effect=lambda chosen, _: chosen):
            loaded = load_scenarios(Path("family"), 2, lambda scenario: True)
        self.assertEqual([s["scenario_id"] for s in loaded], ["EMSR578"])

    def test_ranks_ties_half_and_summarizes_empty_groups(self):
        chosen = {"burning": 1.0, "minutes alight": 5}
        alternatives = [{"burning": 1.0, "minutes alight": minutes} for minutes in (3, 5, 6, 8)]
        event = {"changed": True, "wait": False, "chosen": chosen, "rule": alternatives[0], "others": alternatives}
        self.assertEqual(ranks([event], "minutes alight"), [0.375])
        report = summarize([{"log": [event]}])
        self.assertIn("0.38 +- 0.00", report)
        self.assertIn("decisions 5 to 12: 0 changes", report)
        self.assertIn("later: 0 changes", report)
