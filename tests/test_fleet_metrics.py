"""Replay audit tests with and without the geographic simulator."""
from contextlib import redirect_stderr
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from pandion import fleet_metrics as module
from pandion.fleet_metrics import _means, _sample, fleet_metrics


def _decision(kind, start, end, index=0, target=None, transit=None):
    order = {"type": kind}
    if target is not None:
        order["target_m"] = target
    entry = {"time_s": end, "completed_at_s": end, "decision_time_s": start, "order": order}
    if index is not None:
        entry["aircraft_index"] = index
    if transit is not None:
        entry["refill_transit_s"] = transit
    return entry


def _drop(order, treated=1):
    drop = {"time_s": order["completed_at_s"], "treated_cells_count": treated, "target_local_m": order["order"]["target_m"]}
    if "aircraft_index" in order:
        drop["aircraft_index"] = order["aircraft_index"]
    return drop


def _replay(decisions=(), drops=(), horizon=60, fleet_size=2):
    return {"horizon_s": horizon, "aircraft_initial_state": [{"index": i} for i in reversed(range(fleet_size))],
            "grid": {"cell_size_m": 10, "rows": 3, "cols": 4}, "arrival_time_s": [[None] * 4 for _ in range(3)],
            "decisions": list(decisions), "drops": list(drops)}


class TestFleetMetrics(unittest.TestCase):
    def test_two_aircraft_phases_response_and_balance(self):
        first = _decision("DROP", 0, 12, target=[10, 10])
        second = _decision("DROP", 7, 20, 1, [20, 10])
        third = _decision("DROP", 30, 48, target=[20, 20])
        decisions = [
            first, _decision("HOLD", 0, 7, 1), second,
            _decision("RETURN_TO_REFILL", 12, 30, transit=11), _decision("HOLD", 20, 60, 1),
            third, _decision("HOLD", 48, 60),
        ]
        replay = _replay(decisions, [_drop(third), _drop(first), _drop(second)])
        original = deepcopy(replay)
        metrics = fleet_metrics(replay)
        self.assertEqual(replay, original)
        self.assertEqual(metrics["aircraft"], [
            {"aircraft_index": 0, "drops": 2, "refills": 1, "holds": 1, "first_drop_s": 12,
             "to_target_s": 30, "to_water_s": 11, "refilling_s": 7, "holding_s": 12, "lost_s": 0, "unaccounted_s": 0},
            {"aircraft_index": 1, "drops": 1, "refills": 0, "holds": 2, "first_drop_s": 20,
             "to_target_s": 13, "to_water_s": 0, "refilling_s": 0, "holding_s": 47, "lost_s": 0, "unaccounted_s": 0},
        ])
        self.assertEqual(metrics["first_drop_s"], 12)
        self.assertEqual(metrics["median_gap_s"], 18)
        self.assertEqual(metrics["drops_share_min"], 0.5)

    def test_clipping_and_aircraft_without_a_drop(self):
        first = _decision("DROP", 0, 12, target=[10, 10])
        decisions = [first, _decision("DROP", 0, 80, 1, [20, 10]),
                     _decision("RETURN_TO_REFILL", 12, 70, transit=30),
                     _decision("RETURN_TO_REFILL", 20, 80, 2, transit=45),
                     _decision("HOLD", 30, 80, 3)]
        metrics = fleet_metrics(_replay(decisions, [_drop(first)], fleet_size=5))
        scooping, flying, outbound, holding, idle = metrics["aircraft"]
        self.assertEqual((scooping["to_water_s"], scooping["refilling_s"], scooping["refills"]), (30, 18, 0))
        self.assertEqual((flying["to_target_s"], flying["drops"], flying["first_drop_s"]), (60, 0, None))
        self.assertEqual((outbound["to_water_s"], outbound["refilling_s"], outbound["unaccounted_s"]), (40, 0, 20))
        self.assertEqual((holding["holding_s"], holding["holds"], holding["unaccounted_s"]), (30, 0, 30))
        self.assertEqual((idle["drops"], idle["first_drop_s"], idle["unaccounted_s"]), (0, None, 60))
        self.assertEqual(metrics["drops_share_min"], 0)
        self.assertIsNone(metrics["median_gap_s"])
        empty = fleet_metrics(_replay())
        self.assertIsNone(empty["first_drop_s"])
        self.assertIsNone(empty["drops_share_min"])

    def test_truncated_replay_only_accounts_for_elapsed_time(self):
        replay = _replay([_decision("DROP", 0, 35, target=[10, 10]), _decision("HOLD", 0, 60, 1)])
        replay["pending_observation"] = {"time_s": 12}
        flying, holding = fleet_metrics(replay)["aircraft"]
        self.assertEqual((flying["to_target_s"], flying["unaccounted_s"]), (12, 48))
        self.assertEqual((holding["holding_s"], holding["holds"], holding["unaccounted_s"]), (12, 0, 48))

    def test_fractional_horizon_counts_final_hold_at_rounded_timestamp(self):
        replay = _replay([_decision("HOLD", 0, 35.01)], horizon=35.007, fleet_size=1)
        craft = fleet_metrics(replay)["aircraft"][0]
        self.assertEqual((craft["holding_s"], craft["holds"], craft["unaccounted_s"]), (35.007, 1, 0))

    def test_flight_and_loss_share_the_same_boundary(self):
        for lost_at in (101 / 3, 100 / 3):
            with self.subTest(lost_at=lost_at):
                order = _decision("DROP", 0, round(lost_at, 2), 1, [10, 10])
                replay = _replay([order], [_drop(order)], horizon=180)
                next(state for state in replay["aircraft_initial_state"] if state["index"] == 1)["lost_at_s"] = lost_at
                craft = fleet_metrics(replay)["aircraft"][1]
                self.assertEqual(craft["to_target_s"], lost_at)
                self.assertEqual(craft["lost_s"], 180 - lost_at)
                self.assertEqual(craft["unaccounted_s"], 0)

    def test_drop_classes_use_prior_effective_drops_on_the_target_cell(self):
        orders = [
            _decision("DROP", 0, 5, 1, [21, 11]),
            _decision("DROP", 0, 10, 0, [22, 12]),
            _decision("DROP", 10, 15, 0, [17, 7]),
            _decision("DROP", 5, 20, 1, [23, 12]),
            _decision("DROP", 15, 25, 0, [20, 10]),
            _decision("DROP", 20, 30, 1, [10, 20]),
        ]
        drops = [_drop(orders[0], treated=0), *map(_drop, orders[1:])]
        drops[3]["burning_drop"] = True
        replay = _replay(orders, drops)
        self.assertEqual(fleet_metrics(replay)["drop_classes"], {"no_effect": 1, "first": 2, "repeat_own": 1, "repeat_other": 2})

    def test_overtaken_includes_arrival_at_drop_but_excludes_arrival_at_order(self):
        orders = [_decision("DROP", 5, 10, i, [10 * i, 20]) for i in range(4)]
        replay = _replay(orders, map(_drop, orders), fleet_size=4)
        replay["arrival_time_s"][2] = [10, 5, 11, None]
        self.assertEqual(fleet_metrics(replay)["overtaken"], 1)

    def test_median_gap_is_not_the_mean(self):
        orders = [_decision("DROP", start, end, target=[10, 10]) for start, end in ((0, 5), (5, 8), (8, 12), (12, 40))]
        self.assertEqual(fleet_metrics(_replay(orders, map(_drop, orders)))["median_gap_s"], 4)

    def test_means_use_the_scenarios_where_every_controller_has_a_value(self):
        rule = [{"gap": 1, "aircraft": [{"first": 2}]}, {"gap": 9, "aircraft": [{"first": 4}]}, {"gap": 5, "aircraft": [{"first": 6}]}]
        network = [{"gap": 3, "aircraft": [{"first": None}]}, {"gap": None, "aircraft": [{"first": None}]}, {"gap": 7, "aircraft": [{"first": None}]}]
        self.assertEqual(_means([rule, network]), [
            {"gap": {"mean": 3, "n": 2}, "aircraft": [{"first": {"mean": None, "n": 0}}]},
            {"gap": {"mean": 5, "n": 2}, "aircraft": [{"first": {"mean": None, "n": 0}}]},
        ])

    def test_single_aircraft_omits_index(self):
        order = _decision("DROP", 0, 10, None, [10, 10])
        hold = _decision("HOLD", 10, 60, None)
        metrics = fleet_metrics(_replay([order, hold], [_drop(order)], fleet_size=1))
        self.assertEqual(metrics["aircraft"][0]["drops"], 1)
        self.assertEqual(metrics["aircraft"][0]["holds"], 1)
        self.assertEqual(metrics["first_drop_s"], 10)
        self.assertIsNone(metrics["drops_share_min"])

    def test_drop_requires_matching_aircraft_and_completion_time(self):
        order = _decision("DROP", 0, 10, target=[10, 10])
        for drop in (dict(_drop(order), time_s=11), dict(_drop(order), aircraft_index=1)):
            with self.subTest(drop=drop), self.assertRaisesRegex(ValueError, "no matching DROP order"):
                fleet_metrics(_replay([order], [drop]))

    def test_sample_spans_ordered_scenarios(self):
        scenarios = [{"scenario_id": str(i)} for i in range(10)]
        self.assertEqual(_sample(scenarios, 4), [scenarios[i] for i in (0, 3, 6, 9)])
        self.assertEqual(_sample(scenarios, 1), [scenarios[5]])
        self.assertEqual(_sample(scenarios, 20), scenarios)

    @unittest.skipUnless(find_spec("pyretechnics"), "install requirements-standard.txt")
    def test_real_flight_phases_and_counts(self):
        from pandion.geographic_integrated import run_geographic_integrated
        from tests.test_geographic_integrated import growing_fire_scenario

        scenario = growing_fire_scenario(horizon_s=600.0)
        scenario["aircraft"]["fleet_size"] = 2
        replay = run_geographic_integrated(scenario, "heuristic", _record_observations=False)
        metrics = fleet_metrics(replay)
        for entry in metrics["aircraft"]:
            count = sum(d["aircraft_index"] == entry["aircraft_index"] for d in replay["decisions"])
            phase_total = sum(entry[key] for key in ("to_target_s", "to_water_s", "refilling_s", "holding_s"))
            self.assertAlmostEqual(phase_total, replay["horizon_s"], delta=count * 0.005 + 1e-8)
        totals = replay["aircraft_metrics"]
        self.assertGreater(totals["drops_count"], 0)
        self.assertGreater(totals["refills_count"], 0)
        self.assertEqual(sum(a["drops"] for a in metrics["aircraft"]), totals["drops_count"])
        boundary_refills = sum(d["order"]["type"] == "RETURN_TO_REFILL" and abs(d["completed_at_s"] - replay["horizon_s"]) <= 0.01
                               for d in replay["decisions"])
        self.assertLessEqual(abs(sum(a["refills"] for a in metrics["aircraft"]) - totals["refills_count"]), boundary_refills)

    @unittest.skipUnless(find_spec("pyretechnics"), "install requirements-standard.txt")
    def test_real_flight_phases_include_time_lost_after_order_completion(self):
        from pandion.geographic_integrated import run_geographic_integrated
        from tests.test_geographic_integrated import growing_fire_scenario

        scenario = growing_fire_scenario(horizon_s=150.0)
        scenario["aircraft"].update(fleet_size=2, fleet_available_until_s=[None, 25])
        replay = run_geographic_integrated(scenario, "no_intervention")
        active, lost = fleet_metrics(replay)["aircraft"]
        self.assertEqual((active["holding_s"], active["lost_s"], active["unaccounted_s"]), (150, 0, 0))
        self.assertEqual((lost["holding_s"], lost["lost_s"], lost["unaccounted_s"]), (60, 90, 0))


class FakePool:
    def __init__(self, workers):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def map(self, function, items, chunksize=1):
        return [function(item) for item in items]


@unittest.skipUnless(find_spec("torch"), "PyTorch required")
class TestFleetEvaluation(unittest.TestCase):
    REPORT = {"input_mode": "legacy", "include_ros": True, "include_thermal": True, "action_mode": "tactical", "recurrent": False,
              "slot_features": False, "drop_distances": [0], "action_features": False, "skip_forced": True, "fleet_size": 2,
              "measured_intensity": True, "water_model": {"burning_cells": True, "max_stacked_drops": None}}

    def test_flies_networks_and_rules_like_the_headline_evaluation(self):
        from pandion import headline_eval
        from pandion.policy_artifact import inference_config

        seen, model = [], MagicMock()
        replay = {**_replay(), "outcomes": {"final_burned_ha": 1.0}, "affected_area_ha": 1.0}

        recording = []

        def rollout(network, scenario, replay_out=None, record_observations=True, **options):
            recording.append(record_observations and replay_out is not None)
            seen.append(("network", scenario, options))
            if replay_out is not None:
                replay_out.append(replay)
            return None, {"final_burned_ha": 1.0}

        def fly(scenario, policy, **options):
            seen.append((policy, scenario, options))
            return replay

        scenario = {"scenario_id": "s", "activation_id": "EMSR1", "water_model": {"burning_cells": True}}
        references = {"direct": ("blind_hold_aware_heuristic", "burning_only"), "fair": ("blind_hold_aware_heuristic", None)}
        rest = (Path("imagery"), {"net": Path("net.pt")}, scenario, references)
        flights = []
        with patch("pandion.geographic_ppo.build_policy_model", return_value=model) as build, patch("torch.load"), \
                patch("pandion.geographic_ppo.rollout_geographic", rollout), \
                patch("pandion.geographic_integrated.run_geographic_integrated", fly), \
                patch.dict(headline_eval._MODELS, clear=True), patch.dict(module._MODELS, clear=True):
            for evaluate, config in ((headline_eval._evaluate_row, self.REPORT), (module._evaluate_row, inference_config(self.REPORT))):
                seen.clear()
                row = evaluate((config, *rest))
                self.assertLessEqual({"direct", "fair", "net"}, set(row))
                flights.append([call for call in seen if call[0] not in headline_eval.BASELINES])
        self.assertEqual(flights[0], flights[1])
        self.assertEqual(recording, [False, False])  # neither evaluation reads observations
        self.assertEqual([call[1]["water_model"].get("candidates") for call in flights[1]], ["burning_only", None, None])
        self.assertIs(flights[1][2][2]["skip_forced"], True)
        self.assertEqual(*build.call_args_list)

    def run_command(self, folder, *options):
        flown = []

        def row(item):
            flown.append(item)
            return {**{key: item[3][key] for key in ("scenario_id", "activation_id")},
                    **{name: {"final_burned_ha": 2.0} for name in ("rule", "net")}}

        scenarios = [{"scenario_id": f"s{i}", "activation_id": activation, "aircraft": {}}
                     for i, activation in enumerate(("EMSR1_AOI01", "EMSR1_AOI02", "EMSR2"))]
        for name in ("report.json", "net.pt", "manifest.json"):
            (folder / name).write_text(json.dumps(self.REPORT))
        argv = ["--report", str(folder / "report.json"), "--checkpoint", f"net={folder / 'net.pt'}", "--reference", "rule=heuristic",
                *(part for name in ("learned", "scenarios", "imagery") for part in (f"--{name}-dir", str(folder))), *options]
        with patch("pandion.geographic_split.load_geographic_split", return_value=scenarios) as load, \
                patch.object(module, "_evaluate_row", row), patch.object(module, "get_context") as context:
            context.return_value.Pool = FakePool
            module.main(argv)
        load.assert_called_once_with("development", folder)
        return flown

    def test_command_applies_the_report_and_the_exclusions(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "fleet.json"
            flown = self.run_command(Path(tmp), "--exclude-activations", "EMSR1", "--output", str(output))
            self.assertEqual([item[3]["scenario_id"] for item in flown], ["s2"])
            self.assertEqual(flown[0][3]["aircraft"]["fleet_size"], 2)
            self.assertEqual(flown[0][3]["water_model"], self.REPORT["water_model"])
            result = json.loads(output.read_text())
            self.assertEqual(result["summary"], {name: {"final_burned_ha": {"mean": 2.0, "n": 1}} for name in ("rule", "net")})
            self.assertEqual((result["split"], result["exclude_activations"]), ("development", ["EMSR1"]))

    def test_command_refuses_an_unknown_exclusion_or_folder_before_flying(self):
        with TemporaryDirectory() as tmp:
            for options, message in ((["--exclude-activations", "emsr1", "--output", f"{tmp}/a.json"], "not development incidents: emsr1"),
                                     (["--output", f"{tmp}/missing/a.json"], "folder of --output does not exist")):
                errors = StringIO()
                with self.subTest(message), redirect_stderr(errors), self.assertRaises(SystemExit):
                    self.run_command(Path(tmp), *options)
                self.assertIn(message, errors.getvalue())


if __name__ == "__main__":
    unittest.main()
