import random
import unittest

from pandion.environment import MOISTURE_KEYS
from pandion.policies import candidate_cells, choose_order


def moist(obs):
    """Attach fuel moisture so the hold-aware branch (not the no-moisture fallback) runs."""
    obs["fuel_moisture"] = dict.fromkeys(MOISTURE_KEYS, 0.08)
    return obs


class StubBehavior:
    """Fixed drops-needed per cell, standing in for ObservedFireBehavior."""

    def __init__(self, needs):
        self.needs = needs

    def needed_at(self, observation, r, c):
        return self.needs[(r, c)]


def observation(*, cells=None, phase="idle", water=100.0, position=(0.0, 0.0), wind=(1.0, 0.0)):
    if cells is None:
        cells = [
            [dict(fire_detected=False), dict(fire_detected=True), dict(fire_detected=False)],
            [dict(fire_detected=False), dict(fire_detected=False), dict(fire_detected=False)],
            [dict(fire_detected=None), dict(fire_detected=False), None],
        ]
    return {
        "fire": {"cells": cells},
        "fuel_model": [["FM1"] * 3 for _ in range(3)],
        "aircraft": {"phase": phase, "water_l": water, "position_m": list(position)},
        "midflame_wind_to_m_s": list(wind),
        "cell_size_m": 10.0,
    }


class PolicyTests(unittest.TestCase):
    def test_candidates_require_observed_unburned_fuel_and_orthogonal_adjacency(self):
        obs = observation()
        obs["fuel_model"][1][1] = "NONE"
        obs["fire"]["cells"][0][0] = None
        self.assertEqual(candidate_cells(obs), [[0, 2]])
        # Center is burning's diagonal and must not be treated as adjacent.
        self.assertNotIn([0, 0], candidate_cells(obs))

    def test_no_intervention_and_empty_unknown_observation_hold(self):
        self.assertEqual(choose_order("no_intervention", observation()), {"type": "HOLD"})
        obs = observation(cells=[[None] * 3 for _ in range(3)])
        self.assertEqual(candidate_cells(obs), [])
        self.assertEqual(choose_order("heuristic", obs), {"type": "HOLD"})

    def test_busy_aircraft_holds_and_empty_idle_aircraft_refills(self):
        self.assertEqual(choose_order("heuristic", observation(phase="to_drop")), {"type": "HOLD"})
        self.assertEqual(choose_order("random_valid", observation(water=0), rng=random.Random(1)),
                         {"type": "RETURN_TO_REFILL"})

    def test_random_policy_is_seeded_and_targets_a_valid_candidate(self):
        obs = observation()
        first = choose_order("random_valid", obs, rng=random.Random(17))
        second = choose_order("random_valid", obs, rng=random.Random(17))
        self.assertEqual(first, second)
        self.assertIn(first["target_m"], [[20.0, 0.0], [10.0, 10.0]])

    def test_heuristic_chooses_downwind_then_proximity_then_coordinate(self):
        obs = observation(position=(20.0, 0.0), wind=(1.0, 0.0))
        # The candidate east of the observed fire is downwind; south is crosswind.
        self.assertEqual(choose_order("heuristic", obs)["target_m"], [20.0, 0.0])
        obs["midflame_wind_to_m_s"] = [0.0, -1.0]
        self.assertEqual(choose_order("heuristic", obs)["target_m"], [20.0, 0.0])
        obs["midflame_wind_to_m_s"] = [0.0, 1.0]
        self.assertEqual(choose_order("heuristic", obs)["target_m"], [10.0, 10.0])
        obs["fire"]["cells"][0][1] = {"fire_detected": False}
        obs["fire"]["cells"][1][1] = {"fire_detected": True}
        self.assertEqual(choose_order("heuristic", obs)["target_m"], [10.0, 20.0])

    def test_policy_output_is_independent_of_unobserved_future_state(self):
        first = observation()
        second = observation()
        # Latent/future fields are deliberately not part of the policy interface.
        first["latent_arrival_time_s"] = [[0, 50, 100]]
        second["latent_arrival_time_s"] = [[999, 0, 0]]
        self.assertEqual(candidate_cells(first), candidate_cells(second))
        self.assertEqual(choose_order("heuristic", first), choose_order("heuristic", second))

    def test_known_treated_cell_is_not_selected_again(self):
        obs = observation()
        obs["known_treated_cells"] = [[0, 2]]
        self.assertEqual(candidate_cells(obs), [[0, 0], [1, 1]])
        self.assertEqual(choose_order("heuristic", obs)["target_m"], [10.0, 10.0])

    def test_missing_random_generator_and_unknown_policy_are_rejected(self):
        with self.assertRaises(ValueError):
            choose_order("random_valid", observation())
        with self.assertRaises(ValueError):
            choose_order("oracle", observation())

    def test_containment_heuristic_selects_valid_candidate_and_is_deterministic(self):
        obs = observation(position=(20.0, 0.0), wind=(1.0, 0.0))
        order1 = choose_order("containment_heuristic", obs)
        order2 = choose_order("containment_heuristic", obs)
        self.assertEqual(order1, order2)
        self.assertEqual(order1["type"], "DROP")
        self.assertIn(order1["target_m"], [[20.0, 0.0], [10.0, 10.0]])

    def test_containment_heuristic_prioritizes_bottleneck(self):
        # Grid 3x3 where cell (0, 1) and (1, 0) are burning.
        # Set (1, 1) to NONE, so (0, 0) is the unique candidate touching both (2 burning neighbors).
        # Candidates (0, 2) and (2, 0) touch only 1 burning neighbor.
        cells = [
            [dict(fire_detected=False), dict(fire_detected=True), dict(fire_detected=False)],
            [dict(fire_detected=True), dict(fire_detected=False), dict(fire_detected=False)],
            [dict(fire_detected=False), dict(fire_detected=False), dict(fire_detected=False)],
        ]
        obs = observation(cells=cells, position=(0.0, 0.0), wind=(0.0, 0.0))
        obs["fuel_model"][1][1] = "NONE"
        order = choose_order("containment_heuristic", obs)
        # Candidate (0, 0) has coordinate x=0, y=0.
        self.assertEqual(order["target_m"], [0.0, 0.0])

    def test_containment_heuristic_uses_observed_refill_location(self):
        obs = observation(position=(10.0, 10.0), wind=(0.0, 0.0))
        obs["fuel_model"] = [["FM1"] * 3 for _ in range(3)]
        obs["fire"]["cells"] = [
            [dict(fire_detected=False), dict(fire_detected=True), dict(fire_detected=False)],
            [dict(fire_detected=False)] * 3,
            [dict(fire_detected=False)] * 3,
        ]
        obs["fuel_model"][1][1] = "NONE"
        obs["water_source_m"] = [0.0, 0.0]
        left = choose_order("containment_heuristic", obs)
        obs["water_source_m"] = [20.0, 0.0]
        right = choose_order("containment_heuristic", obs)
        self.assertEqual(left["target_m"], [0.0, 0.0])
        self.assertEqual(right["target_m"], [20.0, 0.0])

    def test_containment_heuristic_does_not_read_latent_state(self):
        first = observation()
        second = observation()
        first["latent_state"] = {"secret": 123}
        second["latent_state"] = {"secret": 456}
        self.assertEqual(
            choose_order("containment_heuristic", first),
            choose_order("containment_heuristic", second),
        )

    def test_hold_aware_matches_heuristic_when_all_candidates_share_a_tier(self):
        obs = moist(observation(position=(20.0, 0.0), wind=(1.0, 0.0)))
        needs = StubBehavior({(0, 0): 1.0, (0, 2): 1.0, (1, 1): 1.0})
        self.assertEqual(choose_order("hold_aware_heuristic", obs, behavior=needs),
                         choose_order("heuristic", obs))

    def test_hold_aware_skips_a_cell_whose_treated_water_already_holds_the_front(self):
        obs = moist(observation(position=(20.0, 0.0), wind=(1.0, 0.0)))
        obs["max_stacked_drops"] = 3
        obs["known_treated_cells"] = [[0, 2]]  # the heuristic's target, once; it needs one drop
        needs = StubBehavior({(0, 0): 1.0, (0, 2): 1.0, (1, 1): 1.0})
        self.assertEqual(choose_order("heuristic", obs)["target_m"], [20.0, 0.0])
        self.assertNotEqual(choose_order("hold_aware_heuristic", obs, behavior=needs)["target_m"], [20.0, 0.0])

    def test_hold_aware_holds_when_every_candidate_is_already_sufficiently_treated(self):
        obs = moist(observation())
        obs["max_stacked_drops"] = 3
        obs["known_treated_cells"] = [[0, 0], [0, 2], [1, 1]]
        self.assertEqual(candidate_cells(obs), [[0, 0], [0, 2], [1, 1]])
        needs = StubBehavior({(0, 0): 1.0, (0, 2): 1.0, (1, 1): 1.0})
        self.assertEqual(choose_order("hold_aware_heuristic", obs, behavior=needs), {"type": "HOLD"})

    def test_unholdable_candidate_ranks_after_a_holdable_one_even_if_more_downwind(self):
        obs = moist(observation(position=(20.0, 0.0), wind=(1.0, 0.0)))
        self.assertEqual(choose_order("heuristic", obs)["target_m"], [20.0, 0.0])
        needs = StubBehavior({(0, 0): 1.0, (0, 2): float("inf"), (1, 1): 1.0})
        self.assertEqual(choose_order("hold_aware_heuristic", obs, behavior=needs)["target_m"], [10.0, 10.0])

    def test_hold_aware_falls_back_to_heuristic_without_fuel_moisture(self):
        obs = observation(position=(20.0, 0.0), wind=(1.0, 0.0))
        self.assertIsNone(obs.get("fuel_moisture"))
        # The stub raises if consulted, so this also checks that no fire behaviour is read.
        order = choose_order("hold_aware_heuristic", obs, behavior=StubBehavior({}))
        self.assertEqual(order, choose_order("heuristic", obs))

    def test_hold_aware_builds_observed_behaviour_when_none_is_given(self):
        obs = observation(position=(20.0, 0.0), wind=(1.0, 0.0))
        obs["fuel_model"] = [[102] * 3 for _ in range(3)]
        obs["elevation_m"] = [[0.0] * 3 for _ in range(3)]
        obs["fuel_moisture"] = dict.fromkeys(MOISTURE_KEYS, 0.08)
        obs["max_stacked_drops"] = 3
        order = choose_order("hold_aware_heuristic", obs)
        self.assertEqual(order["type"], "DROP")
        self.assertIn(order["target_m"], [[20.0, 0.0], [0.0, 0.0], [10.0, 10.0]])

    def test_hold_aware_is_a_known_policy_name(self):
        with self.assertRaisesRegex(ValueError, "policy must be"):
            choose_order("hold_aware", observation())


def fire_line(*heats, now=600.0, arrivals=None, drops=()):
    """One row of fire on open ground, four cells apart so that no two are neighbours; heat None is unburned ground."""
    cols = 4 * len(heats) + 1
    cells = [[{"fire_detected": False, "visible_state": "unburned", "thermal_byte": None, "arrival_time_s": None}
              for _ in range(cols)] for _ in range(3)]
    for i, heat in enumerate(heats):
        if heat is not None:
            cells[1][4 * i + 1] = {"fire_detected": True, "visible_state": "burning", "thermal_byte": heat,
                                   "arrival_time_s": (arrivals or [0.0] * len(heats))[i]}
    obs = observation(cells=cells, position=(0.0, 100.0), wind=(0.0, 0.0))
    obs.update(fuel_model=[["102"] * cols for _ in range(3)], cell_size_m=100.0, time_s=now, water_on_burning=True,
               max_stacked_drops=None, known_burning_drops=[[1, 4 * i + 1] for i in drops])
    return obs


class FinishStartedTests(unittest.TestCase):
    """Rules that finish a started burning cell before a new one."""

    NAMES = ("finish_dimmest_heuristic", "finish_urgent_heuristic", "finish_limited_heuristic")

    def target(self, policy, obs):
        """Index of the fire of ``fire_line`` that the rule attacks."""
        order = choose_order(policy, obs)
        self.assertEqual(order["type"], "DROP")
        self.assertEqual(order["target_m"][1], 100.0)
        return (order["target_m"][0] / 100.0 - 1) / 4

    def test_the_cell_with_most_drops_goes_first_even_if_brighter_and_farther(self):
        for name in self.NAMES:
            self.assertEqual(self.target(name, fire_line(120, 150, 200)), 0)
            self.assertEqual(self.target(name, fire_line(120, 150, 200, drops=(1,))), 1)
            self.assertEqual(self.target(name, fire_line(120, 150, 200, drops=(1, 2, 2))), 2)

    def test_a_cell_that_went_out_is_left(self):
        for name in self.NAMES:
            obs = fire_line(150, 120, drops=(1, 1))
            obs["fire"]["cells"][1][5]["visible_state"] = "burned"
            self.assertEqual(self.target(name, obs), 0)

    def test_without_started_cells_the_dimmest_and_then_the_nearest(self):
        self.assertEqual(self.target("finish_dimmest_heuristic", fire_line(180, 170, 150)), 2)
        self.assertEqual(self.target("finish_dimmest_heuristic", fire_line(180, 150, 150)), 1)
        # The nearest goes before the most downwind.
        obs = fire_line(150, 150)
        obs["midflame_wind_to_m_s"] = [3.0, 0.0]
        obs["fuel_model"][1][2] = "NONE"
        self.assertEqual(self.target("finish_dimmest_heuristic", obs), 0)

    def test_urgent_trades_one_level_of_brightness_for_one_minute_of_burning(self):
        # Ten minutes older: goes first while it is less than ten levels brighter.
        self.assertEqual(self.target("finish_urgent_heuristic", fire_line(150, 159, now=900.0, arrivals=[600.0, 0.0])), 1)
        self.assertEqual(self.target("finish_urgent_heuristic", fire_line(150, 161, now=900.0, arrivals=[600.0, 0.0])), 0)
        self.assertEqual(self.target("finish_dimmest_heuristic", fire_line(150, 159, now=900.0, arrivals=[600.0, 0.0])), 0)

    def test_with_the_limit_a_cell_still_alight_after_three_drops_goes_last(self):
        for spent in ((0, 0, 0), (0, 0, 0, 0)):
            obs = fire_line(120, 150, 200, drops=spent)
            self.assertEqual(self.target("finish_urgent_heuristic", obs), 0)
            self.assertEqual(self.target("finish_limited_heuristic", obs), 1)
        # Two drops are not the limit, a started cell still goes before a new one, and a spent cell before nothing.
        self.assertEqual(self.target("finish_limited_heuristic", fire_line(150, 120, drops=(0, 0))), 0)
        self.assertEqual(self.target("finish_limited_heuristic", fire_line(120, 150, 200, drops=(0, 0, 0, 2))), 2)
        self.assertEqual(self.target("finish_limited_heuristic", fire_line(120, drops=(0, 0, 0))), 0)

    def test_unburned_cells_are_never_watered_and_with_nothing_burning_it_holds(self):
        obs = fire_line(230)
        self.assertIn([1, 2], candidate_cells(obs))
        for name in self.NAMES:
            self.assertEqual(self.target(name, obs), 0)
            only_unburned = [cell for cell in candidate_cells(obs) if cell != [1, 1]]
            self.assertEqual(choose_order(name, obs, candidates=only_unburned), {"type": "HOLD"})

    def test_a_cell_the_other_aircraft_is_flying_to_is_left_to_it(self):
        obs = fire_line(150, 180, drops=(0,))
        obs.update(aircraft_index=0, fleet=[{"index": 0, "phase": "idle", "target_m": None},
                                           {"index": 1, "phase": "transit_to_drop", "target_m": [100.0, 100.0]}])
        for name in self.NAMES:
            self.assertEqual(self.target(name, obs), 1)

    def test_where_water_does_not_act_on_burning_cells_it_is_the_blind_rule(self):
        obs = fire_line(180, 150)
        obs["water_on_burning"] = False
        for name in self.NAMES:
            self.assertEqual(choose_order(name, obs), choose_order("blind_hold_aware_heuristic", obs))

    def test_it_reads_neither_hidden_state_nor_the_simulator_view_of_a_held_front(self):
        for name in self.NAMES:
            plain, marked = fire_line(150, 180), fire_line(150, 180)
            marked["fire"]["cells"][1][1]["fire_state"] = "burned"  # known only to the simulator
            marked["latent_arrival_time_s"] = [[1.0]]
            self.assertEqual(choose_order(name, plain), choose_order(name, marked))


if __name__ == "__main__":
    unittest.main()
