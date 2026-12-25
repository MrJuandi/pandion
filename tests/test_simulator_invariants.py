"""Properties of the geographic simulator that must hold on any scenario, tried on small random ones.

Each case is identified by its seed. More seeds: PANDION_INVARIANT_SEEDS=start:stop.
"""

from collections import Counter
from copy import deepcopy
from functools import lru_cache
from importlib.util import find_spec
from math import dist, inf, nan
from operator import delitem, setitem
from os import environ
from random import Random
import unittest

from pandion.fleet_metrics import fleet_metrics
from tests.invariant_scenarios import (CAPACITY_L, HOLD, MOISTURE, NEIGHBOURS, REFILL, RULES, cells_of, dry_arrivals, physics,
                                       scenario_for, turned, wild_order)

if find_spec("pyretechnics"):
    from pandion.geographic_integrated import geographic_episode, run_geographic_integrated
    from pandion.geographic_training_env import GeographicTrainingEnv

SEEDS = range(*map(int, environ.get("PANDION_INVARIANT_SEEDS", "0:24").split(":")))
HOLD_LIMITS_KW_M = ((1, 1000), (3, 3200))  # D-74, D-76
WATER_KJ_KG = 4.186 * 80 + 2257  # D-78
# The observation as docs/SCENARIO_FORMAT.md lists it. A new field must be checked for hidden state before it is added here.
OBSERVATION_FIELDS = set("""time_s fire aircraft fuel_model water_sources water_source_m midflame_wind_to_m_s environment_weather weather_status
    fuel_moisture observation_mode cell_size_m elevation_m known_treated_cells max_stacked_drops""".split())
AIRCRAFT_FIELDS = {"position_m", "water_l", "capacity_l", "phase", "target_m", "refill_remaining_s"}
FLEET_FIELDS = {"index", "position_m", "water_l", "capacity_l", "phase", "target_m", "busy_remaining_s"}
REPORT_FIELDS = {"fire_detected", "observed_at_s", "age_s", "source_id"}
REALTIME_FIELDS = REPORT_FIELDS | {"fire_state", "visible_state", "thermal_byte", "arrival_time_s"}
WEATHER_FIELDS = {"start_s", "available_at_s", "midflame_wind_to_m_s", "moisture"}  # and the end, once it has passed


def fly(scenario, policy="no_intervention", *, orders=None, observations=False, mode=None, stop=None):
    return run_geographic_integrated(scenario, policy, policy_seed=scenario["seed"], _actions=orders, _stop_after_steps=stop,
                                     _record_observations=observations, observation_mode=mode)


def fly_wild(scenario, observations=False):
    """A flight of ``wild_order``."""
    rng = Random(scenario["seed"])
    episode = geographic_episode(scenario, "no_intervention", policy_seed=scenario["seed"], record_observations=observations)
    try:
        observation, _, _ = next(episode)
        while True:
            observation, _, _ = episode.send(wild_order(observation, rng))
    except StopIteration as finished:
        return finished.value


def fly_mixed(scenario, observations=False):
    """One seed in two flies wild; the others take the rules in turn."""
    seed = scenario["seed"]
    return fly_wild(scenario, observations) if seed % 2 else fly(scenario, RULES[seed // 2 % len(RULES)], observations=observations)


@lru_cache(maxsize=32)
def flight(seed):
    """The scenario of a seed, its flight by ``fly_mixed`` and its fire without aircraft, shared by the tests that only read them."""
    scenario = scenario_for(seed)
    return scenario, fly_mixed(scenario, observations=True), fly(scenario)


def orders_of(replay):
    return [decision["order"] for decision in replay["decisions"]]


def drop(x, y):
    return {"type": "DROP", "target_m": [x, y]}


def local(scenario, utm):
    return [utm[0] - scenario["grid"]["origin_utm_easting_m"], utm[1] - scenario["grid"]["origin_utm_northing_m"]]


def strip(fuel, *, wind=(1, 0), horizon=1000, forcing=None):
    """A row of cells lit at its western end, with the aircraft and the water at its south-west corner."""
    moisture = dict(zip(MOISTURE, (0.03, 0.04, 0.05, 0.03, 0.3, 0.6)))
    scenario = {
        "scenario_id": "strip", "seed": 0, "grid": {"rows": 1, "cols": len(fuel), "cell_size_m": 100},
        "fire": {"fuel_grid": [list(fuel)], "burn_mask": [[c == 0 for c in range(len(fuel))]], "horizon_s": horizon,
                 "wind_to_m_s": list(wind), "moisture": moisture, "elevation_m": [[0] * len(fuel)]},
        "aircraft": {"initial_position_utm": [0, 0], "water_scooping_utm": [0, 0], "refill_service_time_s": 60}, "water_model": {}}
    if forcing:
        scenario["environment"] = {"schema_version": "nightjar-environment-0.1", "weather_mode": "synthetic_intervals", "forcing": [
            {"start_s": start, "end_s": end, "available_at_s": start, "midflame_wind_to_m_s": list(blow), "moisture": moisture}
            for start, end, blow in forcing]}
    return scenario


@unittest.skipUnless(find_spec("pyretechnics"), "install requirements-standard.txt")
class SimulatorInvariants(unittest.TestCase):
    def assert_seen(self, counts, *names):
        """The seeds did exercise what the test is about."""
        if len(SEEDS) >= 24:
            self.assertEqual([name for name in names if not counts[name]], [], counts)

    def assert_same_times(self, expected, actual, delta):
        for r, c in cells_of(expected):
            self.assertEqual(expected[r][c] is None, actual[r][c] is None, (r, c, expected[r][c], actual[r][c]))
            if expected[r][c] is not None:
                self.assertAlmostEqual(expected[r][c], actual[r][c], delta=delta, msg=(r, c))

    # Fire

    def test_dry_arrivals_match_a_simpler_solver(self):
        reached = 0
        for seed in SEEDS:
            with self.subTest(seed=seed):
                scenario, _, dry = flight(seed)
                expected, actual = dry_arrivals(scenario, physics(scenario)), dry["arrival_time_s"]
                self.assert_same_times([[expected.get((r, c)) for c in range(len(row))] for r, row in enumerate(actual)], actual, 1e-3)
                reached += len(expected)
        self.assertGreater(reached, 20 * len(SEEDS))

    def test_every_cell_burns_at_its_best_open_neighbour(self):
        """With water: which edges it closes and how long it delays the rest, worked out again from the drops alone."""
        seen = Counter()
        for seed in SEEDS:
            with self.subTest(seed=seed):
                scenario, replay, _ = flight(seed)
                model, arrival = physics(scenario), {}
                for r, c in cells_of(replay["arrival_time_s"]):
                    if replay["arrival_time_s"][r][c] is not None:
                        arrival[r, c] = replay["arrival_time_s"][r][c]
                ahead, direct = {}, {}
                for event in replay["drops"]:
                    for cell in event["treated_cells"]:
                        (direct if event.get("burning_drop") else ahead).setdefault(tuple(cell), []).append(event["time_s"])
                drop_times = [event["time_s"] for event in replay["drops"]]
                for r, c in cells_of(scenario["fire"]["fuel_grid"]):
                    q, at = (r, c), arrival.get((r, c), inf)
                    if scenario["fire"]["burn_mask"][r][c]:
                        self.assertEqual(at, 0)
                        continue
                    if any(abs(at - time) < 0.02 for time in drop_times):
                        continue  # the replay rounds drop times to 0.01 s, so the order of the two is unknown
                    ways = [inf]
                    for step in NEIGHBOURS:
                        p = r - step[0], c - step[1]
                        if arrival.get(p, inf) >= at or not model.linked(p, step):
                            continue
                        intensity = model.intensity(p, step, arrival[p])
                        needed = next((drops for drops, limit in HOLD_LIMITS_KW_M if intensity <= limit), inf)
                        stacks = [ahead.get(cell, []) for cell in model.corners(p, step)] + [direct.get(p, [])]
                        if any(sum(time < at for time in stack) >= needed for stack in stacks):
                            seen["held"] += 1
                            continue
                        water = sum(time < at for time in ahead.get(q, [])) * CAPACITY_L * WATER_KJ_KG
                        seen["delayed"] += water > 0
                        ways.append(model.crossing(p, step, arrival[p]) + water / (max(intensity, 1e-6) * model.size))
                    if at < inf:
                        self.assertAlmostEqual(at, min(ways), delta=1e-3, msg=q)
                        seen["reached"] += 1
                    else:
                        self.assertGreater(min(ways), model.horizon - 1e-3, q)
        self.assert_seen(seen, "held", "delayed", "reached")

    def test_a_drop_wets_only_fuel_that_can_take_it(self):
        seen = Counter()
        for seed in SEEDS:
            with self.subTest(seed=seed):
                scenario, replay, _ = flight(seed)
                water, size = scenario["water_model"], scenario["grid"]["cell_size_m"]
                cap = water.get("max_stacked_drops", 3)
                burnable, stacked = physics(scenario).burnable, Counter()
                for event in replay["drops"]:
                    time, (x, y) = event["time_s"], event["target_local_m"]
                    cell = round(y / size), round(x / size)
                    kind = "bare" if cell not in burnable else "failed" if event.get("failed") else "ahead"
                    if kind == "ahead":
                        arrival, end = (replay[key][cell[0]][cell[1]] for key in ("arrival_time_s", "burnout_time_s"))
                        if arrival is not None and min(abs(arrival - time), abs(end - time) if end != time else 1) < 0.02:
                            continue
                        if arrival is not None and arrival < time:
                            # A drop that puts the cell out ends its burning at that same moment.
                            kind = "direct" if water.get("burning_cells") and end > time - 0.006 else "late"
                    wetted = kind in ("ahead", "direct") and (cap is None or stacked[cell, kind] < cap)
                    if not wetted and kind in ("ahead", "direct"):
                        seen["full"] += 1
                    stacked[cell, kind] += 1
                    seen[kind] += 1
                    self.assertEqual(event["treated_cells"], [list(cell)] if wetted else [], (kind, event))
                    self.assertEqual(event["treated_cells_count"], int(wetted))
                    self.assertEqual(event.get("burning_drop"), (wetted and kind == "direct") if water.get("burning_cells") else None)
        self.assert_seen(seen, "ahead", "direct", "late", "bare", "failed", "full")

    def test_water_never_makes_a_cell_burn_earlier(self):
        saved = 0
        for seed in SEEDS:
            with self.subTest(seed=seed):
                _, wet, dry = flight(seed)
                dry, wet = dry["arrival_time_s"], wet["arrival_time_s"]
                for r, c in cells_of(dry):
                    before, after = (inf if grid[r][c] is None else grid[r][c] for grid in (dry, wet))
                    self.assertGreaterEqual(after, before, (r, c))
                    saved += after > before
        self.assertGreater(saved, len(SEEDS))

    def test_every_drop_on_a_front_too_strong_to_hold_adds_the_same_delay(self):
        for fuel, wind in ((102, 7), (104, 4), (145, 3)):
            with self.subTest(fuel=fuel):
                scenario = strip([fuel, fuel], wind=(wind, 0))
                scenario["aircraft"]["refill_service_time_s"] = 1
                scenario["water_model"]["max_stacked_drops"] = None
                heat = physics(scenario).intensity((0, 0), (0, 1), 0)
                times = [fly(scenario, orders=[drop(100, 0), REFILL] * drops)["arrival_time_s"][0][1] for drops in (0, 1, 2, 4)]
                for drops, time in zip((0, 1, 2, 4), times):
                    self.assertAlmostEqual(time - times[0], drops * CAPACITY_L * WATER_KJ_KG / (heat * 100), delta=1e-3)

    def test_one_more_drop_can_deliver_the_front_into_a_stronger_wind(self):
        """Documented (D-74): water holds a front by its strength when it reached the cell, and a drop that only delays it changes that moment."""
        scenario = strip([103, 102, 102], forcing=[(0, 715, (1, 0)), (715, 1000, (12, 0))])
        one, two = (fly(scenario, orders=orders) for orders in ([drop(200, 0)], [drop(200, 0), REFILL, drop(100, 0)]))
        self.assertLess(one["arrival_time_s"][0][1], 715)
        self.assertIsNone(one["arrival_time_s"][0][2])
        self.assertGreater(two["arrival_time_s"][0][1], 715)
        self.assertIsNotNone(two["arrival_time_s"][0][2])

    def test_more_fuel_or_fire_never_shrinks_the_burned_area(self):
        grew = Counter()
        for seed in SEEDS:
            scenario, _, before = flight(seed)
            rng = Random(seed)
            for kind in ("fuel", "ignition"):
                with self.subTest(seed=seed, kind=kind):
                    larger = deepcopy(scenario)
                    fire = larger["fire"]
                    for r, c in cells_of(fire["fuel_grid"]):
                        if kind == "fuel" and fire["fuel_grid"][r][c] in (0, 91, 98):
                            fire["fuel_grid"][r][c] = rng.choice((101, 104, 145))
                        elif kind == "ignition" and rng.random() < 0.03:
                            fire["burn_mask"][r][c] = True
                    after = fly(larger)
                    self.assertGreaterEqual(after["affected_area_ha"], before["affected_area_ha"])
                    grew[kind] += after["affected_area_ha"] > before["affected_area_ha"]
                    for r, c in cells_of(before["arrival_time_s"]):
                        if before["arrival_time_s"][r][c] is not None:
                            self.assertLessEqual(after["arrival_time_s"][r][c], before["arrival_time_s"][r][c] + 1e-6, (r, c))
        self.assert_seen(grew, "fuel", "ignition")

    def test_a_turned_scenario_gives_the_turned_replay(self):
        for seed in SEEDS:
            turns, mirror = seed % 4, seed // 4 % 2 == 1
            if not turns and not mirror:
                continue
            with self.subTest(seed=seed, turns=turns, mirror=mirror):
                scenario, original, _ = flight(seed)
                other, point, raster = turned(scenario, turns, mirror)
                replay = fly(other, orders=[{**order, "target_m": point(order["target_m"])} if order["type"] == "DROP" else order
                                            for order in orders_of(original)])
                self.assertEqual(original["outcomes"], replay["outcomes"])
                self.assertEqual(original["aircraft_metrics"], replay["aircraft_metrics"])
                for key in ("arrival_time_s", "burnout_time_s"):
                    self.assert_same_times(raster(original[key]), replay[key], 0.1)  # Pyretechnics works in single precision
                for key, position in (("aircraft_track", "position_m"), ("drops", "target_local_m")):
                    self.assertEqual(len(original[key]), len(replay[key]))
                    for first, second in zip(original[key], replay[key]):
                        self.assertAlmostEqual(first["time_s"], second["time_s"], delta=0.0101)
                        self.assertEqual(first.get("aircraft_index"), second.get("aircraft_index"))
                        self.assertLess(dist(point(first[position]), second[position]), 0.02)
                        self.assertEqual(first.get("treated_cells_count"), second.get("treated_cells_count"))

    # Aircraft

    def test_no_aircraft_is_in_two_places(self):
        """Every flight worked out again from the orders: positions, times, water, losses and totals."""
        seen = Counter()
        for seed in SEEDS:
            with self.subTest(seed=seed):
                scenario, replay, _ = flight(seed)
                config, horizon = scenario["aircraft"], scenario["fire"]["horizon_s"]
                speed, source = config["cruise_speed_m_s"], local(scenario, config["water_scooping_utm"])
                starts = [config["initial_position_utm"], *config["fleet_initial_positions_utm"]][:config["fleet_size"]]
                fleet = [{"at": local(scenario, start), "free": 0.0, "water": CAPACITY_L, "leg": (0.0, 0.0, [0, 0], [0, 0])} for start in starts]
                tracks = [[(0.0, craft["at"])] for craft in fleet]
                drops, refills, flown = [], 0, 0.0
                for craft in fleet:
                    craft["leg"] = (0.0, 0.0, craft["at"], craft["at"])
                for decision in replay["decisions"]:
                    index, start, order = decision.get("aircraft_index", 0), decision["decision_time_s"], decision["order"]
                    craft, view, kind = fleet[index], decision["observation"], order["type"]
                    seen[kind] += 1
                    self.assertLess(start, horizon)
                    self.assertLess(start, inf if config["fleet_available_until_s"][index] is None else config["fleet_available_until_s"][index])
                    self.assertAlmostEqual(start, craft["free"], delta=1e-8)
                    self.assertLess(dist(craft["at"], view["aircraft"]["position_m"]), 0.008)
                    self.assertEqual((view["aircraft"]["water_l"], view["aircraft"]["phase"]), (craft["water"], "idle"))
                    for other, state in zip(fleet, view.get("fleet", [])):
                        left, arrives, a, b = other["leg"]
                        share = min(1.0, (start - left) / (arrives - left)) if arrives > left else 1.0
                        self.assertLess(dist([p + share * (q - p) for p, q in zip(a, b)], state["position_m"]), 0.008)
                        lost = config["fleet_available_until_s"][state["index"]]
                        if other["free"] > start + 1e-6:
                            self.assertAlmostEqual(state["busy_remaining_s"], other["free"] - start, delta=0.006)
                            self.assertNotEqual(state["phase"], "idle")
                        elif lost is not None and lost <= start:
                            self.assertEqual(state["phase"], "holding")
                    target = {"DROP": order.get("target_m"), "RETURN_TO_REFILL": source, "HOLD": craft["at"]}[kind]
                    arrives = start + dist(craft["at"], target) / speed
                    end = arrives + {"DROP": 0, "RETURN_TO_REFILL": config["refill_service_time_s"], "HOLD": min(60, horizon - start)}[kind]
                    self.assertAlmostEqual(decision["completed_at_s"], end, delta=0.00501)
                    seen[f"{kind} cut"] += end > horizon
                    if kind == "DROP":
                        self.assertEqual(craft["water"], CAPACITY_L)
                    if kind == "DROP" and end <= horizon:
                        craft["water"] = 0
                        drops.append((end, index, target))
                    elif kind == "RETURN_TO_REFILL" and arrives <= horizon:
                        tracks[index].append((arrives, source))
                    if kind == "RETURN_TO_REFILL" and end <= horizon:
                        craft["water"] = CAPACITY_L
                        refills += 1
                    share = min(1.0, (horizon - start) / (arrives - start)) if arrives > start else 1.0
                    flown += share * dist(craft["at"], target)
                    tracks[index].append((min(end, horizon), [p + share * (q - p) for p, q in zip(craft["at"], target)]))
                    craft.update(leg=(start, arrives, craft["at"], target), at=target, free=end)
                for index, craft in enumerate(fleet):
                    track = [entry for entry in replay["aircraft_track"] if entry.get("aircraft_index", 0) == index]
                    self.assertEqual(len(track), len(tracks[index]))
                    for entry, (time, position) in zip(track, tracks[index]):
                        self.assertAlmostEqual(entry["time_s"], time, delta=0.00501)
                        self.assertLess(dist(entry["position_m"], position), 1e-3)
                    lost = config["fleet_available_until_s"][index]
                    lost = None if lost is None or max(lost, craft["free"]) > horizon else max(lost, craft["free"])
                    recorded = replay["aircraft_initial_state"][index]["lost_at_s"]
                    self.assertEqual(recorded is None, lost is None)
                    self.assertAlmostEqual(recorded or 0, lost or 0, delta=1e-6)
                    seen["lost"] += lost is not None
                    if lost is None:
                        self.assertGreaterEqual(craft["free"], horizon - 1e-6)
                drops.sort(key=lambda event: event[0])
                self.assertEqual(len(drops), len(replay["drops"]))
                for (time, index, target), event in zip(drops, replay["drops"]):
                    self.assertAlmostEqual(event["time_s"], time, delta=0.00501)
                    self.assertEqual((event["aircraft_index"], event["water_l"]), (index, CAPACITY_L))
                    self.assertLess(dist(event["target_local_m"], target), 0.008)
                metrics = replay["aircraft_metrics"]
                self.assertEqual((metrics["drops_count"], metrics["refills_count"], metrics["total_water_dropped_l"]),
                                 (len(drops), refills, len(drops) * CAPACITY_L))
                self.assertAlmostEqual(metrics["total_flight_distance_km"], flown / 1000, delta=0.00051)
        self.assert_seen(seen, "DROP", "RETURN_TO_REFILL", "HOLD", "DROP cut", "RETURN_TO_REFILL cut", "lost")

    def test_an_empty_aircraft_cannot_drop(self):
        for seed in SEEDS:
            scenario = scenario_for(seed)
            scenario["aircraft"].update(fleet_size=1, fleet_available_until_s=[None])
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                fly(scenario, orders=[drop(0, 0), HOLD, drop(0, 0)])

    def test_phases_of_each_aircraft_add_up_to_the_horizon(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                replay = flight(seed)[1]
                metrics = fleet_metrics(replay)
                self.assertEqual(sum(craft["drops"] for craft in metrics["aircraft"]), len(replay["drops"]))
                for craft in metrics["aircraft"]:
                    phases = [craft[name] for name in ("to_target_s", "to_water_s", "refilling_s", "holding_s", "lost_s")]
                    self.assertGreaterEqual(min(phases), 0)
                    # Each order is recorded to 0.01 s.
                    self.assertAlmostEqual(sum(phases), replay["horizon_s"], delta=0.01 * len(replay["decisions"]) + 0.01)

    def test_two_aircraft_never_aim_at_overlapping_cells(self):
        """D-63: targets of drops in flight are more than two cells apart, counted along the axes."""
        both_flying = 0
        for seed in SEEDS:
            scenario = scenario_for(seed)
            scenario["aircraft"].update(fleet_size=2, fleet_available_until_s=[None, None], cruise_speed_m_s=25)
            size = scenario["grid"]["cell_size_m"]
            with self.subTest(seed=seed):
                flying = {}
                for decision in fly(scenario, RULES[seed % len(RULES)])["decisions"]:
                    if decision["order"]["type"] != "DROP":
                        continue
                    index, start, target = decision["aircraft_index"], decision["decision_time_s"], decision["order"]["target_m"]
                    end, other = flying.get(1 - index, (0, None))
                    if end > start + 0.01:
                        self.assertGreater(sum(abs(a - b) for a, b in zip(target, other)) / size, 2.001)
                        both_flying += 1
                    flying[index] = decision["completed_at_s"], target
        if len(SEEDS) >= 24:
            self.assertGreater(both_flying, 20)

    # Replay

    def test_recorded_orders_repeat_the_replay(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                scenario, replay, _ = flight(seed)
                again = fly(scenario, orders=orders_of(replay), observations=True)
                again["policy"] = replay["policy"]
                self.assertTrue(replay == again)
                if seed % 4 == 0:
                    self.assertTrue(fly(scenario, "random_valid") == fly(scenario, "random_valid"))

    def test_steps_repeat_the_batch(self):
        for seed in SEEDS[::2]:
            with self.subTest(seed=seed):
                scenario = scenario_for(seed)
                replay = fly(scenario, RULES[seed // 2 % len(RULES)], observations=True)
                env = GeographicTrainingEnv(scenario, drop_bonus_per_cell=0, record_observations=True)
                observation, total, done = env.reset(seed=seed), 0, False
                for decision in replay["decisions"]:
                    self.assertFalse(done)
                    self.assertTrue(observation == decision["observation"])
                    observation, reward, done, _ = env.step(decision["order"])
                    total += reward
                self.assertTrue(done)
                self.assertAlmostEqual(total, -replay["outcomes"]["net_expansion_ha"], places=6)
                stepped = env.replay
                self.assertTrue(all(stepped[key] == replay[key] for key in replay if key not in ("policy", "policy_seed")))

    def test_area_counts_reached_cells_and_the_scenario_is_left_alone(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                scenario = scenario_for(seed)
                before = deepcopy(scenario)
                replay = fly_mixed(scenario, observations=True)
                times = [time for row in replay["arrival_time_s"] for time in row if time is not None]
                cell_ha, lit = scenario["grid"]["cell_size_m"] ** 2 / 10000, sum(map(sum, scenario["fire"]["burn_mask"]))
                self.assertEqual(times.count(0), lit)
                self.assertTrue(0 <= min(times) and max(times) <= scenario["fire"]["horizon_s"] + 1e-6)
                outcomes = replay["outcomes"]
                self.assertEqual(outcomes["burned_cells_count"], len(times))
                for key, cells in (("initial_burned_ha", lit), ("final_burned_ha", len(times)), ("net_expansion_ha", len(times) - lit)):
                    self.assertAlmostEqual(outcomes[key], cells * cell_ha, delta=1e-4)
                self.assertEqual(replay["affected_area_ha"], outcomes["final_burned_ha"])
                self.assertTrue(scenario == before)
                for key in ("fuel_grid", "elevation_m", "water_mask"):
                    replay[key][0][0] = "changed"
                self.assertTrue(scenario == before, "the replay shares a list with the scenario")

    def test_failed_drops_cost_the_trip_and_nothing_else(self):
        """D-130: no failure at 0, no water at 1, and the drops that fail at a rate also fail at a higher one."""
        for seed in SEEDS[::2]:
            with self.subTest(seed=seed):
                scenario = scenario_for(seed)
                scenario["water_model"].pop("drop_failure", None)
                plain = fly_mixed(scenario)
                flights = []
                for rate in (0, 0.2, 0.6, 1):
                    scenario["water_model"]["drop_failure"] = {"rate": rate, "seed": seed}
                    flights.append(fly(scenario, orders=orders_of(plain)))
                self.assertTrue(all(plain[key] == flights[0][key] for key in plain if key != "policy"))
                self.assertTrue(all(plain["aircraft_track"] == flight["aircraft_track"] for flight in flights))
                self.assertTrue(flights[-1]["arrival_time_s"] == fly(scenario)["arrival_time_s"])
                failed = [{i for i, event in enumerate(flight["drops"]) if event.get("failed")} for flight in flights]
                self.assertEqual((failed[0], failed[3]), (set(), set(range(len(plain["drops"])))))
                self.assertTrue(failed[1] <= failed[2])

    # Observation

    def test_observations_do_not_depend_on_the_future(self):
        """Other wind, moisture and losses after a moment leave everything seen and ordered until then as it was."""
        seen = Counter()
        for seed in SEEDS:
            scenario = scenario_for(seed)
            if "environment" not in scenario:
                continue
            scenario["aircraft"].update(fleet_size=2, fleet_available_until_s=[None, None])
            other = deepcopy(scenario)
            later = other["environment"]["forcing"][seed % (len(other["environment"]["forcing"]) - 1) + 1:]
            now = later[0]["start_s"]
            other["aircraft"]["fleet_available_until_s"][seed % 2] = now
            for interval in later:
                interval["midflame_wind_to_m_s"] = [9, -7]
                interval["moisture"]["dead_1h"] = 0.015
            with self.subTest(seed=seed, now=now):
                mode, rule = "scheduled" if seed % 3 == 0 else "realtime", RULES[seed % len(RULES)]
                first, second = (fly(item, rule, observations=True, mode=mode) for item in (scenario, other))
                seen["later fire"] += first["arrival_time_s"] != second["arrival_time_s"]
                first, second = ([item for item in flight["decisions"] if item["decision_time_s"] < now] for flight in (first, second))
                self.assertTrue(first == second)
                seen["drops"] += sum(item["order"]["type"] == "DROP" for item in first)
        self.assert_seen(seen, "later fire", "drops")

    def test_observations_have_only_the_documented_fields(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                scenario = scenario_for(seed)
                mode, water = "scheduled" if seed % 3 == 0 else "realtime", scenario["water_model"]
                fields = OBSERVATION_FIELDS | ({"water_on_burning", "known_burning_drops"} if water.get("burning_cells") else set())
                fields |= {"water_on_burning_candidates"} if water.get("candidates") else set()
                fields |= {"fleet", "aircraft_index"} if scenario["aircraft"]["fleet_size"] > 1 else set()
                for decision in fly(scenario, RULES[seed % len(RULES)], observations=True, mode=mode)["decisions"]:
                    seen = decision["observation"]
                    self.assertEqual(set(seen), fields)
                    self.assertEqual(set(seen["aircraft"]), AIRCRAFT_FIELDS)
                    self.assertTrue(all(set(craft) == FLEET_FIELDS for craft in seen.get("fleet", [])))
                    self.assertEqual(set(seen["fire"]), {"time_s", "cells"})
                    records = [record for row in seen["fire"]["cells"] for record in row if record is not None]
                    self.assertTrue(all(set(record) == (REALTIME_FIELDS if mode == "realtime" else REPORT_FIELDS) for record in records))
                    if seen["environment_weather"] is not None:
                        self.assertEqual(set(seen["environment_weather"]) - {"end_s"}, WEATHER_FIELDS)
                        self.assertLessEqual(seen["environment_weather"].get("end_s", 0), seen["time_s"])
                        self.assertLessEqual(seen["environment_weather"]["available_at_s"], seen["time_s"])

    def test_the_view_shows_the_present_fire_and_not_what_water_holds(self):
        """D-67, D-95: burning until the last way out closes; water ahead of a cell never makes it look out."""
        seen = Counter()
        for seed in SEEDS:
            with self.subTest(seed=seed):
                scenario, replay, _ = flight(seed)
                model = physics(scenario)
                arrival, burnout = replay["arrival_time_s"], replay["burnout_time_s"]
                record_held = scenario["water_model"].get("record_held_burning_drops")
                for decision in replay["decisions"][::3]:
                    view = decision["observation"]
                    now, cells = view["time_s"], view["fire"]["cells"]
                    made = [event for event in replay["drops"] if event["time_s"] < now - 0.01 for _ in event["treated_cells"]]
                    late = any(abs(event["time_s"] - now) <= 0.01 for event in replay["drops"])
                    ahead, direct = ([event["treated_cells"][0] for event in made if event.get("burning_drop", False) == burning]
                                     for burning in (False, True))
                    listed = view.get("known_burning_drops", [])
                    if not late:
                        self.assertEqual(view["known_treated_cells"], ahead)
                        if record_held:
                            self.assertFalse(Counter(map(tuple, direct)) - Counter(map(tuple, listed)))
                            seen["held drop listed"] += len(listed) > len(direct)
                        else:
                            self.assertEqual(listed, direct)
                    for r, c in cells_of(cells):
                        record, at = cells[r][c], arrival[r][c]
                        reached = at is not None and at <= now
                        self.assertEqual((record["fire_detected"], record["arrival_time_s"]), (reached, at if reached else None))
                        self.assertEqual(record["thermal_byte"] is not None, record["visible_state"] == "burning")
                        if not reached:
                            self.assertEqual((record["fire_state"], record["visible_state"]), ("unburned", "unburned"))
                            continue
                        if abs(burnout[r][c] - now) > 0.01:
                            self.assertEqual(record["fire_state"], "burning" if burnout[r][c] > now else "burned", (now, r, c))
                        if [r, c] not in listed:
                            way_out = any(model.linked((r, c), (dr, dc)) and not cells[r + dr][c + dc]["fire_detected"] for dr, dc in NEIGHBOURS)
                            self.assertEqual(record["visible_state"], "burning" if way_out else record["fire_state"], (now, r, c))
                            seen["held but alight"] += record["fire_state"] != record["visible_state"]
                        else:
                            seen["put out"] += record["visible_state"] == "burned"
        self.assert_seen(seen, "held but alight", "put out", "held drop listed")

    def test_a_drop_on_a_held_cell_is_listed_only_if_the_scenario_asks(self):
        """D-129: it changes what the controllers are told and nothing else."""
        scenario = strip([102, 102], horizon=3600)
        orders, flights = [drop(100, 0), REFILL, *[HOLD] * 40, drop(0, 0), HOLD], []
        for listed in (False, True):
            scenario["water_model"] = {"burning_cells": True, "record_held_burning_drops": listed}
            replay = fly(scenario, orders=orders, observations=True)
            before, after = (replay["decisions"][i]["observation"] for i in (42, 43))
            self.assertEqual((before["fire"]["cells"][0][0]["fire_state"], before["fire"]["cells"][0][0]["visible_state"]), ("burned", "burning"))
            self.assertEqual((replay["drops"][1]["treated_cells"], after["known_burning_drops"]), ([], [[0, 0]] if listed else []))
            flights.append(replay)
        self.assertTrue(all(flights[0][key] == flights[1][key] for key in flights[0] if key != "decisions"))

    def test_scheduled_reports_arrive_late_and_cover_their_cells(self):
        for seed in SEEDS[::2]:
            with self.subTest(seed=seed):
                scenario = scenario_for(seed)
                replay = fly(scenario, RULES[seed // 2 % len(RULES)], observations=True, mode="scheduled")
                for decision in replay["decisions"]:
                    now, view = decision["decision_time_s"], decision["observation"]["fire"]["cells"]
                    for r, c in cells_of(view):
                        ready = [(report["observed_at_s"], f"survey-{i}") for i, report in enumerate(scenario["observation_schedule"])
                                 if report["available_at_s"] <= now and ("coverage" in report or [r, c] in report["coverage_cells"])]
                        expected, at = None, replay["arrival_time_s"][r][c]
                        if ready:
                            taken, name = max(ready)
                            expected = {"fire_detected": at is not None and at <= taken, "observed_at_s": taken, "age_s": now - taken,
                                        "source_id": name}
                        self.assertEqual(view[r][c], expected, (now, r, c))

    # Bad scenarios

    def refusals(self, cases):
        """What happened to each broken scenario that was not refused before its first decision with a ValueError that names it."""
        forced = strip([102, 102, 102], forcing=[(0, 500, (1, 0)), (500, 1000, (2, 0))])
        forced["aircraft"].update(fleet_size=2, fleet_available_until_s=[None, None])
        forced["water_model"]["burning_cells"] = True
        constant = {key: value for key, value in forced.items() if key != "environment"}
        for scenario in (forced, constant):
            self.assertEqual(len(fly(scenario, "heuristic", stop=3)["decisions"]), 3)
        wrong = {}
        for name, (part, change) in cases.items():
            broken = deepcopy(forced if part == "forcing" else constant)
            place = broken["environment"]["forcing"][0] if part == "forcing" else broken[part] if part else broken
            change(place)
            try:
                next(geographic_episode(broken, "heuristic"))
                wrong[name] = "accepted"
            except ValueError as error:
                if not str(error).startswith("strip: "):
                    wrong[name] = str(error)
            except Exception as error:
                wrong[name] = type(error).__name__
        return wrong

    def test_bad_scenarios_are_refused(self):
        def fields(part, **values):
            return {f"{part}.{key}={value}": (part, lambda place, key=key, value=value: setitem(place, key, value)) for key, value in values.items()}

        cases = {
            "elevation short": ("fire", lambda fire: fire["elevation_m"].pop()),
            "elevation narrow": ("fire", lambda fire: fire["elevation_m"][0].pop()),
            "elevation NaN": ("fire", lambda fire: setitem(fire["elevation_m"][0], 1, nan)),
            "elevation gap": ("fire", lambda fire: setitem(fire["elevation_m"][0], 1, None)),
            "forcing wind NaN": ("forcing", lambda first: setitem(first["midflame_wind_to_m_s"], 0, nan)),
            "forcing wind short": ("forcing", lambda first: first["midflame_wind_to_m_s"].pop()),
            "forcing moisture NaN": ("forcing", lambda first: first["moisture"].update(dead_1h=nan)),
            "forcing moisture negative": ("forcing", lambda first: first["moisture"].update(dead_1h=-0.1)),
            "more fuel columns than heights": ("grid", lambda grid: grid.update(cols=4)),
            **fields("forcing", start_s=5, end_s=400, available_at_s=100), **fields("fire", spread_distance="up"),
            **fields("aircraft", fleet_size=0, fleet_available_until_s=[None]),
        }
        for value in ([0, 0], [None, nan], [None, -1], [None, "x"], [None, True], None):
            cases.update(fields("aircraft", fleet_available_until_s=value))
        for value in (0, -1, 2.5, True, "3", nan):
            cases.update(fields("water_model", max_stacked_drops=value))
        for value in ({}, {"rate": nan, "seed": 1}, {"rate": -0.1, "seed": 1}, {"rate": 1.1, "seed": 1}, {"rate": 0.1},
                      {"rate": 0.1, "seed": 1.5}, 0.1):
            cases.update(fields("water_model", drop_failure=value))
        cases.update(fields("water_model", record_held_burning_drops=1))
        for value in (0, -1, nan, inf):
            cases[f"refill {value} with unlimited drops"] = (
                None, lambda scenario, value=value: (scenario["aircraft"].update(refill_service_time_s=value),
                                                     scenario["water_model"].update(max_stacked_drops=None)))
        self.assertEqual(self.refusals(cases), {})

    def test_values_out_of_range_are_refused(self):
        cases = {
            "unknown fuel": ("fire", lambda fire: setitem(fire["fuel_grid"][0], 1, 999)),
            "negative fuel": ("fire", lambda fire: setitem(fire["fuel_grid"][0], 1, -1)),
            "fuel as text": ("fire", lambda fire: setitem(fire["fuel_grid"][0], 1, "102")),
            "extra ignition row": ("fire", lambda fire: fire["burn_mask"].append([True] * 3)),
            "ignition as text": ("fire", lambda fire: setitem(fire["burn_mask"][0], 1, "false")),
            "seed as list": (None, lambda scenario: scenario.update(seed=[1])),
            "unknown mode": (None, lambda scenario: scenario.update(observation_mode="live")),
            "report without time": (None, lambda scenario: scenario.update(observation_schedule=[{"available_at_s": 5}])),
        }
        for part, field, values in (
                ("grid", "cell_size_m", (-100, 0, nan, inf, None)), ("grid", "rows", (0, -1, 1.5, inf, True)),
                ("grid", "origin_utm_easting_m", (nan,)),
                ("fire", "horizon_s", (-1, 0, nan, inf, None)),
                ("fire", "wind_to_m_s", ([nan, 0], [1], [1, 2, 3], None)),
                ("fire", "moisture", (None, {})), ("aircraft", "initial_position_utm", ([nan, 0], [1], None)),
                ("aircraft", "fleet_initial_positions_utm", ([[nan, 0]], [[1]])),
                ("aircraft", "cruise_speed_m_s", (-1, 0, nan, inf, None, "80")),
                ("aircraft", "refill_service_time_s", (-1, nan, inf, None)), ("aircraft", "tank_capacity_l", (-1, 0, inf, None)),
                ("aircraft", "fleet_size", (-1, 2.5, None)), ("water_model", "burning_cells", ("false", 1, None)),
                (None, "water_model", (None,)), (None, "aircraft", (None,)), (None, "environment", ([1],))):
            for value in values:
                cases[f"{part}.{field}={value}"] = part, lambda place, field=field, value=value: setitem(place, field, value)
        for value in (-0.1, nan, inf):
            cases[f"moisture {value}"] = "fire", lambda fire, value=value: fire["moisture"].update(dead_1h=value)
        self.assertEqual(self.refusals(cases), {})

    def test_missing_fields_and_wrong_shapes_are_refused(self):
        self.assertEqual(self.refusals({
            "no grid": (None, lambda scenario: delitem(scenario, "grid")),
            "no rows": ("grid", lambda grid: delitem(grid, "rows")),
            "no cell size": ("grid", lambda grid: delitem(grid, "cell_size_m")),
            "no fuel": ("fire", lambda fire: delitem(fire, "fuel_grid")),
            "short fuel": ("fire", lambda fire: fire["fuel_grid"][0].pop()),
            "no ignition": ("fire", lambda fire: delitem(fire, "burn_mask")),
            "short ignition": ("fire", lambda fire: fire["burn_mask"][0].pop()),
            "incomplete moisture": ("fire", lambda fire: delitem(fire["moisture"], "dead_1h")),
            "short water point": ("aircraft", lambda aircraft: aircraft.update(water_scooping_utm=[0])),
            **{f"forcing without {name}": ("forcing", lambda first, name=name: delitem(first, name))
               for name in ("start_s", "end_s", "available_at_s", "midflame_wind_to_m_s", "moisture")},
        }), {})

    def test_the_message_names_the_scenario_and_the_field(self):
        scenario = strip([102, 102])
        scenario["aircraft"]["cruise_speed_m_s"] = 0
        with self.assertRaises(ValueError) as caught:
            fly(scenario)
        self.assertEqual(str(caught.exception), "strip: aircraft.cruise_speed_m_s must be a positive number")

    def test_every_code_of_the_fuel_table_is_accepted(self):
        for code in (0, 1, 13, 91, 92, 93, 98, 99, 101, 204):
            with self.subTest(code=code):
                self.assertEqual(fly(strip([102, code], horizon=60))["fuel_grid"], [[102, code]])


if __name__ == "__main__":
    unittest.main()
