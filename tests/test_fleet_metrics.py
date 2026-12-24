"""Replay audit tests with and without the geographic simulator."""
from copy import deepcopy
from importlib.util import find_spec
import unittest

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

    def test_same_target_orders_count_in_flight_overlap_even_if_drop_is_incomplete(self):
        orders = [
            _decision("DROP", 0, 10, 0, [20, 10]),
            _decision("DROP", 0, 8, 1, [21, 11]),
            _decision("DROP", 10, 12, 1, [20, 10]),
            _decision("DROP", 11, 80, 0, [19, 9]),
            _decision("DROP", 12, 14, 1, [20, 20]),
        ]
        self.assertEqual(fleet_metrics(_replay(orders))["same_target_orders"], 2)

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

    def test_summary_preserves_numeric_shape_and_non_null_counts(self):
        values = [{"first_drop_s": None, "aircraft": [{"drops": 0}]}, {"first_drop_s": 8, "aircraft": [{"drops": 3}]}]
        self.assertEqual(_means(values), {"first_drop_s": {"mean": 8, "n": 1}, "aircraft": [{"drops": {"mean": 1.5, "n": 2}}]})
        self.assertEqual(_means([None, None]), {"mean": None, "n": 0})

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


if __name__ == "__main__":
    unittest.main()
