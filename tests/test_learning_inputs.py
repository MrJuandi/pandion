"""Policy inputs and actions on one small asymmetric scene whose values are worked out by hand."""
from math import hypot, log1p, sqrt
import unittest
from unittest.mock import patch

import numpy as np

from pandion import policy_inputs
from pandion.action_features import (ACTION_FEATURE_NAMES, TARGET_FEATURE_NAMES, ObservedFireBehavior, action_feature_array,
                                     target_feature_array)
from pandion.environment import MOISTURE_KEYS
from pandion.learned_hold import FEATURES as HOLD_FEATURES
from pandion.parametric_actions import (MAX_BURNING_FRONTIER, MAX_FRONTIER, FrontierActionMapper, ParametricActionMapper, action_names,
                                        fire_slots, frontier_cells, slot_masks)
from pandion.policy_inputs import GeographicInputTensorizer, fuel_family

ROWS, COLS, SIZE = 5, 7, 100.0
MOISTURE = dict(zip(MOISTURE_KEYS, (0.03, 0.05, 0.07, 0.11, 0.6, 0.9)))
FUEL = {(2, 4): 122, (3, 3): 145, (1, 1): 183, (0, 6): 0}
BRIGHT = {(2, 2): 200, (2, 3): 90, (1, 2): 60}  # burning cells; (1, 1) has burned out


def height(r, c):
    return 5.0 * c * c + 30.0 * r


def scene(**changes):
    """Five rows (north up) by seven columns, wind to the south-east, two other aircraft."""
    cells = [[{"fire_detected": False, "fire_state": "unburned", "visible_state": "unburned", "arrival_time_s": None,
               "thermal_byte": None} for _ in range(COLS)] for _ in range(ROWS)]
    for (r, c), byte in BRIGHT.items():
        cells[r][c] = {"fire_detected": True, "fire_state": "burning", "visible_state": "burning", "arrival_time_s": 540.0, "thermal_byte": byte}
    cells[1][1] = {"fire_detected": True, "fire_state": "burned", "visible_state": "burned", "arrival_time_s": 180.0, "thermal_byte": None}
    return {"observation_mode": "realtime", "time_s": 900.0, "fire": {"cells": cells}, "cell_size_m": SIZE,
            "fuel_model": [[str(FUEL.get((r, c), 102)) for c in range(COLS)] for r in range(ROWS)],
            "elevation_m": [[height(r, c) for c in range(COLS)] for r in range(ROWS)],
            "midflame_wind_to_m_s": [3.0, -4.0], "fuel_moisture": dict(MOISTURE), "water_source_m": [-300.0, 1200.0],
            "environment_weather": {"station_weather": {"air_temperature_c": 30.0, "relative_humidity_pct": 20.0}},
            "known_treated_cells": [[2, 4], [2, 4], [3, 2]], "max_stacked_drops": 4,
            "aircraft": {"position_m": [600.0, 100.0], "water_l": 6137, "phase": "idle", "refill_remaining_s": 0.0},
            "aircraft_index": 1, "fleet": [], **changes}


def scenario(**aircraft):
    return {"grid": {"rows": ROWS, "cols": COLS, "cell_size_m": SIZE}, "fire": {"horizon_s": 3600.0},
            "aircraft": {"tank_capacity_l": 6137.0, "cruise_speed_m_s": 50.0, **aircraft}}


def tensorizer(**options):
    return GeographicInputTensorizer(scenario(), None, explicit_fire=True, **options)


CELL = {name: i for i, name in enumerate(("elevation", "gradient_east", "gradient_north", *policy_inputs.FUEL_FAMILIES, "treated", "distance"))}


class CellAndVectorTests(unittest.TestCase):
    def test_static_and_aircraft_channels(self):
        cells, _ = tensorizer().extract(scene())
        self.assertAlmostEqual(float(cells[CELL["elevation"], 2, 4]), (80 + 60) / (180 + 120))
        self.assertAlmostEqual(float(cells[CELL["gradient_east"], 2, 4]), (125 - 45) / 200, places=6)
        self.assertAlmostEqual(float(cells[CELL["gradient_north"], 2, 4]), 0.3, places=6)
        for (r, c), family in {(2, 4): "grass_shrub", (3, 3): "shrub", (1, 1): "timber_litter", (0, 6): "nonburnable", (0, 0): "grass"}.items():
            self.assertEqual(cells[CELL[family], r, c], 1.0, family)
        expected = np.zeros((ROWS, COLS))
        expected[2, 4], expected[3, 2] = 2 / 4, 1 / 4
        np.testing.assert_allclose(cells[CELL["treated"]], expected)
        self.assertAlmostEqual(float(cells[CELL["distance"], 4, 2]), 500 / hypot(500, 700), places=6)  # 400 m west, 300 m north

    def test_every_fuel_code_of_the_two_catalogues_has_its_family(self):
        families = [("grass", [1, 2, 3, *range(101, 110)]), ("grass_shrub", range(121, 125)), ("shrub", [4, 5, 6, 7, *range(141, 150)]),
                    ("timber_understory", [10, *range(161, 166)]), ("timber_litter", [8, 9, *range(181, 190)]),
                    ("slash_blowdown", [11, 12, 13, *range(201, 205)]), ("nonburnable", [0, 91, 92, 93, 98, 99])]
        for family, codes in families:
            for code in codes:
                self.assertEqual(policy_inputs.FUEL_FAMILIES[fuel_family(code)], family, code)

    def test_vector_has_each_quantity_in_its_place(self):
        aircraft = {"position_m": [0.0, 0.0], "water_l": 6137 / 4, "phase": "refilling", "refill_remaining_s": 720.0}
        _, vector = tensorizer().extract(scene(aircraft=aircraft))
        np.testing.assert_allclose(vector, [0.3, -0.4, 0.6, 0.2, 1.0, 0.03, 0.05, 0.07, 0.11, 0.6, 0.9, 0.25, 0.0, 0.2, 0.25], rtol=1e-6)
        _, vector = tensorizer().extract(scene(environment_weather=None))
        np.testing.assert_allclose(vector[2:5], [0.0, 0.0, 0.0])
        self.assertEqual(vector[12], 1.0)  # idle

    def test_fire_channels_then_slot_masks_close_the_cell_channels(self):
        observation = scene()
        cells, *_ = tensorizer(focus_slots=True).extract(observation)
        burning, burned, age = cells[-7:-4]
        self.assertEqual({tuple(x) for x in np.argwhere(burning)}, set(BRIGHT))
        self.assertEqual([tuple(x) for x in np.argwhere(burned)], [(1, 1)])
        self.assertAlmostEqual(float(age[2, 3]), 360 / 3600)
        self.assertAlmostEqual(float(age[1, 1]), 720 / 3600)
        self.assertEqual({tuple(x) for x in np.argwhere(cells[-4])}, set(BRIGHT) | {(1, 1)})  # one front, no other
        self.assertFalse(cells[-3:].any())

    def test_fleet_channels_describe_the_other_aircraft_only(self):
        fleet = [{"index": 0, "phase": "transit_to_drop", "target_m": [500.0, 100.0], "position_m": [0.0, 400.0], "water_l": 6137, "busy_remaining_s": 360.0},
                 {"index": 1, "phase": "transit_to_drop", "target_m": [0.0, 0.0], "position_m": [300.0, 300.0], "water_l": 6137, "busy_remaining_s": 0.0},
                 {"index": 2, "phase": "refilling", "target_m": [200.0, 400.0], "position_m": [600.0, 0.0], "water_l": 0, "busy_remaining_s": 1800.0},
                 {"index": 3, "phase": "idle", "target_m": None, "position_m": [600.0, 0.0], "water_l": 0, "busy_remaining_s": 720.0}]
        cells, vector = GeographicInputTensorizer(scenario(), None, explicit_fire=True, fleet_features=True).extract(scene(fleet=fleet))
        distance, targets = cells[CELL["distance"] + 1:CELL["distance"] + 3]
        self.assertEqual([tuple(x) for x in np.argwhere(targets)], [(1, 5)])
        diagonal = hypot(500, 700)
        self.assertAlmostEqual(float(distance[3, 0]), 100 / diagonal, places=6)
        self.assertAlmostEqual(float(distance[1, 5]), hypot(100, 100) / diagonal, places=6)
        np.testing.assert_allclose(vector[-3:], [1 / 3, 1 / 3, 0.1], rtol=1e-6)

    def test_direct_attack_reads_what_the_camera_shows(self):
        observation = scene(water_on_burning=True, known_burning_drops=[[2, 3]])
        observation["fire"]["cells"][2][3]["fire_state"] = "burned"  # the simulator knows that water holds it
        burning = GeographicInputTensorizer({**scenario(), "water_model": {"burning_cells": True}}, None, explicit_fire=True).extract(observation)[0][-3]
        self.assertEqual(burning[2, 3], 1.0)

    def test_thermal_band_shows_the_measured_brightness(self):
        image = np.zeros((ROWS * 2, COLS * 2, 3), np.uint8)
        options = {"include_thermal": True, "measured_intensity": True}
        band = GeographicInputTensorizer(scenario(), image, **options).extract_arrays(scene())[0][3]
        for (r, c), byte in BRIGHT.items():
            self.assertTrue((band[2 * r:2 * r + 2, 2 * c:2 * c + 2] == byte).all())

    def test_frontier_has_room_for_burning_targets_only_with_direct_attack(self):
        options = {"explicit_fire": True, "focus_slots": True, "action_features": True, "frontier": True}
        for burning, ceiling in ((False, MAX_FRONTIER), (True, MAX_BURNING_FRONTIER)):
            built = GeographicInputTensorizer({**scenario(), "water_model": {"burning_cells": burning}}, None, **options)
            self.assertEqual((built.frontier_ceiling, built._action_mapper.num_actions), (ceiling, 2 + ceiling))


class SpreadChannelTests(unittest.TestCase):
    def test_ros_follows_wind_slope_and_moisture(self):
        from pyretechnics import fuel_models, surface_fire
        built = tensorizer(include_ros=True)
        # (wind to, terrain rise per cell east and north, side the wind comes from, side the slope faces)
        cases = (((3.0, 0.0), (30.0, 0.0), 270.0, 270.0), ((3.0, 0.0), (0.0, 30.0), 270.0, 180.0),
                 ((0.0, 3.0), (-30.0, 0.0), 180.0, 90.0), ((0.0, -3.0), (0.0, 30.0), 0.0, 180.0))
        for wind, (east, north), wind_from, faces in cases:
            for dead in (0.03, 0.10):
                built = built if dead != 0.03 else tensorizer(include_ros=True)  # the second moisture meets a filled cache
                observation = scene(midflame_wind_to_m_s=list(wind), fuel_moisture={**MOISTURE, "dead_1h": dead},
                                    elevation_m=[[r * north + c * east for c in range(COLS)] for r in range(ROWS)])
                fuel = fuel_models.moisturize(fuel_models.get_fuel_model(102), (dead, 0.05, 0.07, 0.11, 0.6, 0.9))
                ros = surface_fire.calc_surface_fire_behavior_max(
                    surface_fire.calc_surface_fire_behavior_no_wind_no_slope(fuel), 180.0, wind_from, 0.3, faces)["max_spread_rate"]
                with self.subTest(wind=wind, rise=(east, north), dead=dead):
                    self.assertLess(ros, 100.0)
                    channel = built.extract(observation)[0][CELL["distance"] + 1]
                    self.assertAlmostEqual(float(channel[2, 2]), log1p(ros) / log1p(100.0), places=5)

    def test_learned_speed_is_drawn_in_metres_per_minute_for_the_current_moisture(self):
        built = tensorizer(learned_speed="spread.npz")
        with patch("pandion.learned_spread.cached_head_speed",
                   side_effect=lambda obs, path: np.full((ROWS, COLS), obs["fuel_moisture"]["dead_1h"] * 10)):
            for dead in (0.03, 0.10):
                channel = built.extract(scene(fuel_moisture={**MOISTURE, "dead_1h": dead}))[0][CELL["distance"] + 1]
                self.assertAlmostEqual(float(channel[0, 0]), log1p(600 * dead) / log1p(100.0), places=5)

    def test_arrival_outputs_feed_the_map_channels_and_the_targets(self):
        minutes = np.array([1.0, 3.0, 10.0, 30.0, 1e9])
        probs = np.stack([np.full((ROWS, COLS), p) for p in (0.1, 0.3, 0.5, 0.7, 0.9)])
        with (patch("pandion.learned_burn.load_net", return_value=(None, None, None, minutes)),
              patch("pandion.learned_burn.burn_outputs", return_value=(probs, minutes))):
            built = tensorizer(learned_burn="arrival.npz", focus_slots=True, action_features=True, frontier=True, measured_intensity=True)
            cells, _, actions = built.extract(scene())
        first = CELL["distance"] + 1
        self.assertAlmostEqual(float(cells[first, 0, 0]), 0.9, places=6)      # by the end
        self.assertAlmostEqual(float(cells[first + 1, 0, 0]), 0.5, places=6)  # within ten minutes
        row = next(line for line in actions if line[0] == 2 * COLS + 1)
        flight_min = hypot(500, 100) / 50.0 / 60.0  # cell (2, 1) at 50 m/s
        self.assertAlmostEqual(float(row[-2]), 0.1 * flight_min, places=5)
        self.assertAlmostEqual(float(row[-1]), 0.5, places=6)


class KnownNeed:
    """Drop needs given by cell; it notes the spread each target ahead of the front is asked about."""

    def needed_at(self, observation, r, c):
        return {(2, 4): 3.0, (3, 2): 1.0, (3, 3): float("inf")}.get((r, c), 1.0)

    def needed_from(self, observation, r, c, dr, dc):
        self.asked = getattr(self, "asked", []) + [(r, c, dr, dc)]
        return 1.0


class NeedTests(unittest.TestCase):
    def test_the_need_at_a_cell_is_that_of_the_strongest_spread_entering_it(self):
        def intensity(observation, r, c, dr, dc):
            self.assertEqual((r + dr, c + dc), target)
            return {(2, 3): 2500.0, (2, 2): 700.0, (1, 2): 300.0}[r, c]
        behavior = ObservedFireBehavior()
        with patch.object(behavior, "intensity", side_effect=intensity) as asked:
            for target, sources, need in (((3, 2), {(2, 2), (2, 3)}, 3), ((1, 3), {(1, 2), (2, 2), (2, 3)}, 3), ((0, 3), {(1, 2)}, 1)):
                asked.reset_mock()
                self.assertEqual(behavior.needed_at(scene(), *target), need)
                self.assertEqual({call.args[1:3] for call in asked.call_args_list}, sources)

    def test_intensity_follows_the_moisture_of_the_moment(self):
        behavior = ObservedFireBehavior()
        dry = behavior.intensity(scene(), 2, 2, 0, 1)
        damp = scene(fuel_moisture={**MOISTURE, "dead_1h": 0.12})
        self.assertLess(behavior.intensity(damp, 2, 2, 0, 1), dry)
        self.assertEqual(behavior.intensity(damp, 2, 2, 0, 1), ObservedFireBehavior().intensity(damp, 2, 2, 0, 1))


def by_cell(table, names):
    return {(int(line[0]) // COLS, int(line[0]) % COLS): dict(zip(names, line[1:])) for line in table if line[1]}


class TargetFeatureTests(unittest.TestCase):
    def assert_row(self, row, expected):
        for name, value in expected.items():
            with self.subTest(name):
                self.assertAlmostEqual(float(row[name]), value, places=5)

    def test_action_features_of_three_front_cells(self):
        rows = by_cell(action_feature_array(scene(), FrontierActionMapper(SIZE), KnownNeed()), ACTION_FEATURE_NAMES)
        self.assert_row(rows[2, 4], {"stacked": 2 / 4, "need_one": 0, "need_three": 1, "breach": 0, "remaining": 1 / 3, "sufficient": 0,
                                     "reached_neighbours": 1 / 8, "aircraft_distance": hypot(200, 100) / hypot(500, 700),
                                     "water_distance": hypot(700, 1000) / 20000, "downwind": 3 / 5, "offset": 0})
        self.assert_row(rows[3, 2], {"stacked": 1 / 4, "need_one": 1, "remaining": 0, "sufficient": 1, "reached_neighbours": 2 / 8, "downwind": -4 / 5})
        self.assert_row(rows[3, 3], {"stacked": 0, "need_one": 0, "need_three": 0, "breach": 1, "remaining": 1, "sufficient": 0})

    def test_a_target_ahead_asks_for_the_spread_from_the_cell_behind_it(self):
        mapper, need = ParametricActionMapper(SIZE, (0, 2)), KnownNeed()
        action_feature_array(scene(), mapper, need)
        details = [d for d in mapper.target_details(scene()).values() if d[-1]]
        self.assertTrue(details)
        self.assertEqual(need.asked, [(r - dr, c - dc, dr, dc) for r, c, dr, dc, _ in details])

    def test_target_features_come_from_the_brightest_bordering_cell(self):
        observation = scene()
        rows = by_cell(target_feature_array(observation, FrontierActionMapper(SIZE), fuel_family), TARGET_FEATURE_NAMES)
        # (3, 3) borders (2, 3) below it and (2, 2), the brighter, on its south-west corner.
        self.assert_row(rows[3, 3], {"heat_max": 200 / 255, "heat_mean": 145 / 255, "slope_to": (height(3, 3) - height(2, 2)) / (100 * sqrt(2)),
                                     "wind_to": (3 - 4) / sqrt(2) / 10, "fuel_3": 1, "fuel_1": 0, "downwind": -4 / 5})
        self.assert_row(rows[2, 4], {"heat_max": 90 / 255, "heat_mean": 90 / 255, "slope_to": 0.35, "wind_to": 0.3, "fuel_2": 1, "fuel_1": 0})
        self.assert_row(rows[0, 2], {"heat_max": 60 / 255, "slope_to": -0.3, "wind_to": 0.4, "fuel_1": 1})

    def test_a_target_ahead_looks_back_to_the_front_it_leads(self):
        mapper, checked = ParametricActionMapper(SIZE, (0, 1, 2)), 0
        table = target_feature_array(scene(), mapper, fuel_family)
        for index, (r, c, dr, dc, d) in mapper.target_details(scene()).items():
            if d == 0:
                continue
            source = (r - (d + 1) * dr, c - (d + 1) * dc)
            if source not in BRIGHT:
                continue
            checked += 1
            row = dict(zip(TARGET_FEATURE_NAMES, table[index - 2, 1:]))
            slope = (height(r, c) - height(*source)) / ((d + 1) * SIZE)
            self.assert_row(row, {"heat_max": BRIGHT[source] / 255, "heat_mean": BRIGHT[source] / 255, "offset": d / 2,
                                  "slope_to": max(-1.0, min(1.0, slope)), "wind_to": (3 * dc - 4 * dr) / 10})
        self.assertGreater(checked, 1)

    def test_the_hold_network_gets_its_inputs_in_the_order_it_was_fitted_with(self):
        observation = scene(known_treated_cells=[[3, 3], [3, 3]])
        mapper = FrontierActionMapper(SIZE)
        cells = [cell for cell in mapper.targets(observation).values() if cell != (1, 0)]  # it borders burned ground only
        with patch("pandion.action_features.risk_before_and_after",
                   side_effect=lambda rows, path: (np.linspace(0.9, 0.5, len(rows)), np.linspace(0.3, 0.2, len(rows)))) as predict:
            table = target_feature_array(observation, mapper, fuel_family, "hold.npz", 3600.0)
        inputs = dict(zip(HOLD_FEATURES, predict.call_args.args[0][cells.index((3, 3))], strict=True))
        self.assert_row(inputs, {"heat_max": 200 / 255, "heat_mean": 145 / 255, "burning_share": 2 / 8, "wind_speed": 0.5, "time_left": 0.75,
                                 "slope_to": (height(3, 3) - height(2, 2)) / (100 * sqrt(2)), "wind_to": -1 / sqrt(2) / 10, "drops": 2 / 3,
                                 **MOISTURE, "fuel_3": 1, "fuel_1": 0})
        np.testing.assert_allclose(table[0, -4:], [0.9, 0.3, 0.6, 1.0], rtol=1e-6)
        self.assertEqual([tuple(divmod(int(line[0]), COLS)) for line in table if line[1] and not line[-1]], [(1, 0)])

    def test_arrival_before_the_drop_uses_the_flight_time_to_the_target(self):
        minutes = np.array([1.0, 3.0, 10.0, 30.0, 1e9])
        probs = np.stack([np.full((ROWS, COLS), p) for p in (0.1, 0.3, 0.5, 0.7, 0.9)])
        table = target_feature_array(scene(), FrontierActionMapper(SIZE), fuel_family, arrival=(probs, minutes, 2.0))
        rows = by_cell(table, (*TARGET_FEATURE_NAMES, "by_drop", "by_ten"))
        flight_min = hypot(400, 200) / 2.0 / 60.0  # (3, 2) from (1, 6) at 2 m/s: between the outputs at 3 and 10 minutes
        self.assert_row(rows[3, 2], {"by_drop": 0.3 + 0.2 * (flight_min - 3) / 7, "by_ten": 0.5})


def block(burning, rows=11, cols=12, **changes):
    cells = [[{"fire_detected": (r, c) in burning, "fire_state": "burning" if (r, c) in burning else "unburned"} for c in range(cols)] for r in range(rows)]
    return {"fire": {"cells": cells}, "fuel_model": [["102"] * cols for _ in range(rows)], "known_treated_cells": [], "cell_size_m": SIZE,
            "midflame_wind_to_m_s": [2.0, 0.0], "aircraft": {"position_m": [0.0, 0.0], "water_l": 6137, "phase": "idle"}, **changes}


SQUARE = {(r, c) for r in range(4, 7) for c in range(4, 7)}


class FrontTests(unittest.TestCase):
    def test_cells_that_touch_by_a_corner_are_one_front(self):
        self.assertEqual(fire_slots(block({(2, 2), (3, 3), (7, 8)})), [[(2, 2), (3, 3)], [(7, 8)]])

    def test_equal_fronts_go_by_row_and_then_by_column(self):
        self.assertEqual(fire_slots(block({(8, 1), (2, 9), (2, 4)})), [[(2, 4)], [(2, 9)], [(8, 1)]])

    def test_masks_mark_row_and_column(self):
        self.assertEqual([tuple(x) for x in np.argwhere(np.array(slot_masks(block({(2, 9)}))))], [(0, 2, 9)])


class ParametricTargetTests(unittest.TestCase):
    def aspects(self, observation, distances=(0,)):
        """Target of each action, by the aspect and distance in its name."""
        names = action_names(distances)
        return {names[i].removeprefix("ATTACK_F0_"): cell for i, cell in ParametricActionMapper(SIZE, distances).targets(observation).items()}

    def test_aspects_turn_with_the_wind_and_take_the_nearest_cell(self):
        # From beyond the north-east corner of the square, and then the south-east one: the nearest cell of each side.
        for position, row in (([1100.0, 900.0], 6), ([1100.0, 100.0], 4)):
            north, south, east, west = (7, 6), (3, 6), (row, 7), (row, 3)
            for wind, (head, left, right, rear) in {(2.0, 0.0): (east, north, south, west), (0.0, 2.0): (north, west, east, south),
                                                    (-2.0, 0.0): (west, south, north, east), (0.0, -2.0): (south, east, west, north)}.items():
                aircraft = {"position_m": position, "water_l": 6137, "phase": "idle"}
                self.assertEqual(self.aspects(block(SQUARE, midflame_wind_to_m_s=list(wind), aircraft=aircraft)),
                                 {"HEAD": head, "FLANK_LEFT": left, "FLANK_RIGHT": right, "REAR": rear}, (position, wind))

    def test_distances_step_away_from_the_fire_and_match_the_action_names(self):
        targets = self.aspects(block(SQUARE), (0, 2))
        self.assertEqual(targets, {"HEAD_D0": (4, 7), "HEAD_D2": (4, 9), "FLANK_LEFT_D0": (7, 4), "FLANK_LEFT_D2": (9, 4),
                                   "FLANK_RIGHT_D0": (3, 4), "FLANK_RIGHT_D2": (1, 4), "REAR_D0": (4, 3), "REAR_D2": (4, 1)})

    def test_a_target_ahead_is_never_on_fire_nor_claimed_by_another_aircraft(self):
        self.assertNotIn("HEAD_D2", self.aspects(block(SQUARE | {(4, 9)}), (0, 2)))
        other = {"index": 1, "phase": "transit_to_drop", "target_m": [1000.0, 300.0]}
        targets = self.aspects(block(SQUARE, aircraft_index=0, fleet=[other]), (0, 2))
        self.assertEqual(targets["HEAD_D0"], (4, 7))
        self.assertNotIn("HEAD_D2", targets)

    def test_burning_only_targets_have_no_cells_ahead(self):
        observation = block(SQUARE, water_on_burning=True, water_on_burning_candidates="burning_only")
        self.assertEqual(self.aspects(observation, (0, 2)), {"HEAD_D0": (4, 6), "FLANK_LEFT_D0": (6, 4), "FLANK_RIGHT_D0": (4, 4), "REAR_D0": (5, 4)})

    def test_only_a_partly_full_tank_gives_a_choice_to_refill(self):
        for mapper in (ParametricActionMapper(SIZE), FrontierActionMapper(SIZE)):
            for water, expected in ((6137, [True, False]), (6000, [True, True]), (0, [False, True])):
                mask = mapper.compute_mask(block(SQUARE, aircraft={"position_m": [0.0, 0.0], "water_l": water, "phase": "idle"}))
                self.assertEqual((mask[:2], any(mask[2:])), (expected, water > 0))

    def test_orders_give_east_and_then_north(self):
        self.assertEqual(ParametricActionMapper(SIZE).to_order(2, block(SQUARE)), {"type": "DROP", "target_m": [700.0, 400.0]})


class FrontierTargetTests(unittest.TestCase):
    def test_the_step_comes_from_the_side_the_wind_pushes_from(self):
        corner = {(4, 4), (5, 5)}  # (4, 5) and (5, 4) border both cells
        for wind, step in (([2.0, 1.0], (0, 1)), ([2.0, -3.0], (-1, 0)), ([-1.0, -2.0], (-1, 0)), ([0.5, 2.0], (0, 1))):
            steps = {(r, c): (dr, dc) for r, c, dr, dc in frontier_cells(block(corner, midflame_wind_to_m_s=wind))}
            self.assertEqual(steps[4, 5], step, wind)

    def test_a_low_ceiling_keeps_the_first_candidates_in_row_order(self):
        self.assertEqual([cell[:2] for cell in frontier_cells(block({(5, 5)}), 3)], [(4, 5), (5, 4), (5, 6)])


if __name__ == "__main__":
    unittest.main()
