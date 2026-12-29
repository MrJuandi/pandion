"""Another hour, or other fires, for a training episode on the same map with the same aircraft.

A long training meets each fire many times, always with the same wind. These copies draw the weather again as the
scenario family does, so an episode almost never repeats. Training only. The hours stay inside the range of the family.
"""
from __future__ import annotations

from copy import deepcopy
from math import cos, radians, sin
import random

from .geographic_family import canonical_hash
from .ignition_family import ignition_candidates
from .multi_ignition_family import DIRECTION_STEP_DEG, FOCI_RANGE, sample_foci, shifting_wind

SPEED = (0.8, 1.25)  # factor on the usual wind speed of the scenario
MOISTURE_STEP = 0.015  # half the distance between the moisture levels of the family
DEAD_1H = (0.03, 0.12)  # driest and wettest of those levels
MOISTURE_PER_DEAD_1H = {"dead_1h": 1, "dead_10h": 1, "dead_100h": 1, "dead_herbaceous": 1, "live_herbaceous": 10, "live_woody": 10}


def new_fires(scenario: dict, seed: int) -> dict:
    """Copy of ``scenario`` with two to four one-cell fires that start in other places (D-170).

    The family starts them inside the area that Copernicus mapped as burned, which its cases do not keep. Here they
    start in any cell of the map with burnable ground around it, as far apart as in the family."""
    rng = random.Random(f"{scenario['scenario_hash']}:fires:{seed}")
    fuel = scenario["fire"]["fuel_grid"]
    foci = sample_foci(ignition_candidates({"fuel_grid": fuel, "burn_mask": [[True] * len(row) for row in fuel]}),
                       rng.randint(*FOCI_RANGE), rng)
    if len(foci) < FOCI_RANGE[0]:  # too little burnable ground
        return scenario
    out = deepcopy(scenario)
    started = set(foci)
    out["fire"]["burn_mask"] = [[(r, c) in started for c in range(len(row))] for r, row in enumerate(fuel)]
    out["scenario_id"] = f"{scenario['scenario_id']}-fires{seed}"
    out["provenance"].update(
        foci=[{"centre_row_col": [r, c], "radius_cells": 0} for r, c in foci], initial_burned_cells=len(foci),
        foci_sampling="any cell of the map with burnable ground around it; not reported ignition origins",
        new_fires={"seed": seed, "source_scenario_hash": scenario["scenario_hash"], "note": "training-only copy with other fires"})
    out["provenance"].setdefault("assumptions", {})["initial_state"] = "synthetic_multi_focus_anywhere_on_the_map"
    out.pop("scenario_hash")
    out["scenario_hash"] = canonical_hash(out)
    return out


def vary_weather(scenario: dict, seed: int) -> dict:
    """Copy of ``scenario`` with the weather of ``seed``. Measured station weather is returned unchanged."""
    synthetic = scenario["environment"].get("synthetic_wind")
    if synthetic is None:
        return scenario
    rng = random.Random(f"{scenario['scenario_hash']}:weather:{seed}")
    out = deepcopy(scenario)
    fire, environment = out["fire"], out["environment"]
    turn, speed = radians(rng.gauss(0.0, DIRECTION_STEP_DEG)), rng.uniform(*SPEED)
    east, north = synthetic["base_wind_to_m_s"]
    base = (speed * (east * cos(turn) - north * sin(turn)), speed * (east * sin(turn) + north * cos(turn)))
    old = environment["forcing"][0]["moisture"]
    dead = min(max(old["dead_1h"] + rng.uniform(-MOISTURE_STEP, MOISTURE_STEP), DEAD_1H[0]), DEAD_1H[1])
    moisture = {key: round(value + MOISTURE_PER_DEAD_1H[key] * (dead - old["dead_1h"]), 6) for key, value in old.items()}
    environment["forcing"] = shifting_wind(base, float(fire["horizon_s"]), moisture, rng)
    environment["synthetic_wind"]["base_wind_to_m_s"] = [round(value, 4) for value in base]
    fire["wind_to_m_s"] = list(environment["forcing"][0]["midflame_wind_to_m_s"])
    fire["moisture"] = dict(moisture)
    out["scenario_id"] = f"{scenario['scenario_id']}-weather{seed}"
    out["provenance"]["varied_weather"] = {"seed": seed, "source_scenario_hash": scenario["scenario_hash"],
                                           "note": "training-only copy with another synthetic hour"}
    out.pop("scenario_hash")
    out["scenario_hash"] = canonical_hash(out)
    return out
