from cmath import exp
from copy import deepcopy
import json
from math import radians
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import MagicMock, patch

from experiments.ceiling.changed import CHANGES, change, compare
from experiments.ceiling.changed import summarize as share_kept
from experiments.ceiling.explain import decision, decode_plan, explain, features, match_scenarios, read_rows, simplify
from experiments.ceiling.search import RULES, fly, load_scenarios, main, order_for, search
from experiments.ceiling import several
from experiments.ceiling.tell import ranks, summarize
from experiments.rules import fly as rule_flights
from pandion import geographic_integrated
from pandion.geographic_family import build_synthetic_cems_fixture, generate_geographic_scenario
from pandion.geographic_integrated import run_geographic_integrated
from pandion.geographic_ppo import HAS_TORCH, with_fleet, with_water_model

RULE = RULES["urgent"][0]


class ResumeTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = root / "search.json"
        self.journal = root / "search.json.resume.jsonl"
        self.cases = [{"scenario_id": name, "activation_id": "EMSR578", "scenario_hash": name}
                      for name in ("b", "a", "c")]
        self.load = self.enterContext(patch("experiments.ceiling.search.load_scenarios", return_value=self.cases))
        self.pool = self.enterContext(patch("experiments.ceiling.search.get_context")).return_value.Pool
        self.pool.return_value.__enter__.return_value = MagicMock(imap_unordered=self.results)
        self.code = self.enterContext(patch("pandion.policy_artifact.file_hash", return_value="search code"))
        self.flights = []

    def results(self, _search, jobs):
        for scenario, tries, seed in jobs:
            self.flights.append(scenario["scenario_id"])
            yield {"scenario_id": scenario["scenario_id"], "activation_id": scenario["activation_id"],
                   "direct": 5, "urgent": 4, "best": 3, "plan": {"0": [seed, tries]}, "seconds": 1.0}

    def cli(self, *options, output=None):
        with patch("sys.argv", ["search", "--family", "unused", "--activations", "EMSR578",
                                "--output", str(output or self.output), *options]):
            main()

    def test_interruption_truncated_tail_and_reader_equivalence(self):
        def stop(*args):
            yield next(self.results(*args))
            raise KeyboardInterrupt

        with patch.object(self.pool.return_value.__enter__.return_value, "imap_unordered", side_effect=stop):
            with self.assertRaises(KeyboardInterrupt):
                self.cli()
        self.assertEqual(list(read_rows(self.output)), ["a"])
        with self.journal.open("ab") as journal:
            journal.write(b'{"scenario_id":"b","plan":{')
        self.cli("--workers", "2")
        self.assertEqual(self.flights, ["a", "b", "c"])
        self.assertEqual(list(read_rows(self.output)), ["a", "b", "c"])
        self.cli()
        self.assertEqual(self.pool.call_count, 2)
        uninterrupted = self.output.with_name("uninterrupted.json")
        self.cli(output=uninterrupted)
        self.assertEqual(self.output.read_bytes(), uninterrupted.read_bytes())

    def test_refuses_incompatible_checkpoints_before_flying(self):
        self.cli()
        before = self.journal.read_bytes()
        for key, options in (("tries", ("--tries", "1")), ("seed", ("--seed", "2")),
                             ("fleet", ("--fleet", "1")), ("cases", ("--every", "2")), ("code", ())):
            with self.subTest(key=key), patch("sys.stderr") as stderr:
                if key == "code":
                    self.code.return_value = "changed search source"
                with self.assertRaises(SystemExit):
                    self.cli(*options)
                self.assertIn(f"saved search differs in {key}", stderr.write.call_args.args[0])
        self.assertEqual(self.journal.read_bytes(), before)
        self.assertEqual(self.pool.call_count, 1)

    def test_existing_output_without_checkpoint_is_refused(self):
        self.output.write_text("[]")
        with patch("sys.stderr") as stderr, self.assertRaises(SystemExit):
            self.cli()
        self.assertIn("without a resume checkpoint", stderr.write.call_args.args[0])
        self.load.assert_not_called()
        self.pool.assert_not_called()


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


    def test_plans_and_rule_fly_the_same_changed_hours(self):
        got = compare((self.scenario, self.found))
        self.assertEqual(got["areas"]["original"], [self.found["urgent"], self.found["best"]])
        plan = simplify(self.scenario, decode_plan(self.found), RULE, self.found["best"])
        for name in CHANGES:
            hour = change(self.scenario, name)
            self.assertEqual(got["areas"][name], [fly(hour, {}, RULE)[0], fly(hour, plan, RULE)[0]])
        self.assertGreater(len({tuple(pair) for pair in got["areas"].values()}), 2)
        with self.assertRaisesRegex(ValueError, "does not repeat"):
            compare((self.scenario, {**self.found, "urgent": self.found["urgent"] + 1}))

    def test_a_plan_for_several_hours_lowers_their_mean_and_flies_hours_it_did_not_see(self):
        drawn = several.drawn_hours(self.scenario)
        self.assertEqual(drawn, several.drawn_hours(self.scenario))
        self.assertEqual(len({str(hour["fire"]["wind_to_m_s"]) for hour in [self.scenario, *drawn]}), 5)
        hours = [self.scenario, *drawn]
        mean = lambda plan: sum(fly(hour, plan, RULE)[0] for hour in hours) / len(hours)
        plan = several.search_hours(hours, 30, "seed")
        self.assertLess(mean(plan), mean({}))
        for index in plan:  # every change that is left helps
            self.assertGreater(mean({key: cell for key, cell in plan.items() if key != index}), mean(plan))
        row = several.compare((self.scenario, 5))
        self.assertEqual(set(row["areas"]), {"recorded", *CHANGES})
        for who, plan in json.loads(json.dumps(row["plans"])).items():
            self.assertEqual(fly(self.scenario, decode_plan({"plan": plan}), RULE)[0], row["areas"]["recorded"][who])
        self.assertEqual(row["areas"]["wind_x1.1"]["rule"], fly(change(self.scenario, "wind_x1.1"), {}, RULE)[0])
        result = several.summarize([row, {**row, "activation_id": "EMSR999_AOI01"}])
        expected = sum(row["areas"][name]["several hours"] - row["areas"][name]["rule"] for name in CHANGES) / len(CHANGES)
        self.assertEqual(result["unseen hours"]["several hours - rule"]["mean"], round(expected, 2))
        self.assertEqual(result["incidents"], 2)


@unittest.skipUnless(HAS_TORCH and find_spec("pyretechnics"), "requires torch and pyretechnics")
class ShortcutTests(unittest.TestCase):
    """The shared record of unreached cells and the trials that need no flight change no result."""

    @classmethod
    def setUpClass(cls):
        FlightTests.setUpClass()
        # Several cases, to fly one after another in the same process as the experiments do.
        calm = change(FlightTests.scenario, "wind_x0.9")
        calm["scenario_id"] += "-calm"
        one, = with_water_model(with_fleet([{**FlightTests.scenario, "aircraft": {**FlightTests.scenario["aircraft"], "fleet_size": 1}}], 1),
                                {"burning_cells": True, "max_stacked_drops": None})
        cls.cases = [FlightTests.scenario, calm, {**one, "scenario_id": one["scenario_id"] + "-one"}]

    def plain(self):
        """geographic_episode as it was: a record of its own for every cell."""
        episode = geographic_integrated.geographic_episode
        return patch("pandion.geographic_integrated.geographic_episode",
                     side_effect=lambda *args, **kwargs: episode(*args, **{**kwargs, "_share_unreached": False}))

    def test_flights_are_the_same_with_the_shared_record(self):
        def flights():
            found = []
            for case in [*self.cases, self.cases[0]]:
                for plan in ({}, {0: None}, {1: (999, 999)}, decode_plan(FlightTests.found)):
                    orders: list = []
                    found.append((fly(case, plan, RULE, flown=orders), orders))
                rule_flights._SCENARIOS[:] = [{**case, "_growth": 0.0}]
                for name in ("most+dim+near", "most+score5_1_0", "wait", "most+firerear+score0_1_0"):
                    found.append(rule_flights.fly((0, name, "burning_only")))
            return found

        with self.plain() as episode:
            before = flights()
        self.assertTrue(episode.called)
        self.assertEqual(flights(), before)

    def test_the_shared_record_stays_in_its_scenario_and_cannot_be_written(self):
        blanks = []
        episodes = [geographic_integrated.geographic_episode(case, RULE, record_observations=False, _share_unreached=True)
                    for case in self.cases[:2]]
        for episode in episodes:
            observation = next(episode)[0]
            later = episode.send({"type": "HOLD"})[0]
            blanks += [observation["fire"]["cells"].blank, later["fire"]["cells"].blank]
            with self.assertRaisesRegex(TypeError, "shared"):
                blanks[-1]["fire_detected"] = True
        self.assertEqual(len({id(blank) for blank in blanks}), len(blanks))

    def test_a_trial_that_gives_the_orders_already_flown_burns_the_same(self):
        for case in self.cases:
            size = float(case["grid"]["cell_size_m"])
            plan = decode_plan(FlightTests.found)
            orders: list = []
            flown = fly(case, plan, RULE, flown=orders)
            self.assertEqual(len(orders), len(flown[1]))
            kinds = set()
            for index, ((cells, _), (given, usual)) in enumerate(zip(flown[1], orders)):
                trials = [{**plan, index: cell} for cell in [None, *cells]]
                trials.append({key: cell for key, cell in plan.items() if key != index})
                for trial in trials:
                    if (order_for(trial[index], size) if index in trial else usual) == given:
                        kinds.add("deleted" if index not in trial else "same" if trial == plan else "added")
                        self.assertEqual(fly(case, trial, RULE), flown)
            self.assertLessEqual({"added"}, kinds)

    def test_search_finds_the_same_without_flying_those_trials(self):
        real = fly
        skipped = 0
        for case in self.cases:
            for seed in (1, 2, 3):
                # A flight that does not report its orders makes the search fly every trial.
                with self.plain(), patch("experiments.ceiling.search.fly", side_effect=lambda s, p, r, **_: real(s, p, r)) as every:
                    before = search((case, 30, seed))
                with patch("experiments.ceiling.search.fly", side_effect=real) as some:
                    after = search((case, 30, seed))
                self.assertEqual({**after, "seconds": 0}, {**before, "seconds": 0})
                skipped += every.call_count - some.call_count
        self.assertGreater(skipped, 0)


class AnalysisTests(unittest.TestCase):
    def test_a_changed_hour_changes_one_thing_in_every_interval(self):
        moisture = {"dead_1h": 0.1, "live_woody": 0.8}
        scenario = {"scenario_hash": "h", "fire": {"wind_to_m_s": [3.0, 0.0], "moisture": dict(moisture)}, "environment": {"forcing": [
            {"midflame_wind_to_m_s": [0.0, 2.0], "moisture": dict(moisture), "station_weather": {"wind_from_deg": 180.0}},
            {"midflame_wind_to_m_s": [2.0, 0.0], "moisture": dict(moisture), "station_weather": {"wind_from_deg": 5.0}}]}}
        original = deepcopy(scenario)

        def read(name):
            hour = change(scenario, name)
            records = [hour["fire"], *hour["environment"]["forcing"]]
            return ([complex(*r.get("wind_to_m_s", r.get("midflame_wind_to_m_s"))) for r in records], [r["moisture"]["dead_1h"] for r in records],
                    [r["station_weather"]["wind_from_deg"] for r in records[1:]], {r["moisture"]["live_woody"] for r in records})
        wind, dead, station = [3, 2j, 2], [0.1] * 3, [180.0, 5.0]
        for name, turn, factor, origins in (("wind_x0.9", 0.9, 1, station), ("wind_x1.1", 1.1, 1, station), ("dry_x0.9", 1, 0.9, station),
                                            ("dry_x1.1", 1, 1.1, station), ("wind_10_left", exp(1j * radians(10)), 1, [170.0, 355.0]),
                                            ("wind_10_right", exp(-1j * radians(10)), 1, [190.0, 15.0])):
            with self.subTest(name):
                got = read(name)
                for a, b in zip(got[0], wind):
                    self.assertAlmostEqual(a, b * turn)
                for a, b in zip(got[1], dead):
                    self.assertAlmostEqual(a, b * factor)
                self.assertEqual((got[2], got[3]), (origins, {0.8}))
        self.assertEqual(scenario, original)
        self.assertNotIn("scenario_hash", change(scenario, "dry_x0.9"))

    def test_share_kept_is_the_mean_gain_of_the_changed_hours_over_the_original_one(self):
        def row(area, original, changed):
            return {"activation_id": area, "areas": {"original": [20, 20 - original], **{name: [30, 30 - changed] for name in CHANGES}}}
        got = share_kept([row("a", 10, 4), row("a", 6, 4), row("b", 4, 2)])
        self.assertEqual((got["scenarios"], got["areas"], got["share_kept"]), (3, 2, 0.5))
        self.assertEqual(got["gain_ha"]["original"], 6.667)
        self.assertEqual(got["interval"], [0.5, 0.5])

    def test_search_rejects_worse_areas(self):
        scenario = {"scenario_id": "fixture", "activation_id": "EMSR578", "water_model": {},
                    "fire": {"burn_mask": [[True]]}, "grid": {"cell_size_m": 100}}
        options = [([(0, 0)], [(0, 0)])]
        with patch("experiments.ceiling.search.fly", side_effect=lambda _s, plan, _r, **_: (3.0 if plan else 2.0, options)) as replay:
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
        with patch("pandion.geographic_split.load_geographic_split", side_effect=lambda split, _: scenarios if split == "development" else []), \
                patch("pandion.geographic_split.with_fleet", side_effect=lambda chosen, _: chosen), \
                patch("pandion.geographic_split.with_water_model", side_effect=lambda chosen, _: chosen):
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
