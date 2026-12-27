"""Scenarios, split and statistics shared by the rule experiments (protocol in README.md)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SELECTION = ("EMSR719", "EMSR892", "EMSR632", "EMSR457")
NEVER_FLOWN = ("EMSR837", "EMSR590", "EMSR592", "EMSR600")
WATER = {"burning_cells": True, "max_stacked_drops": None}
STAGES = ("design", "confirmation", "training", "selection")
REFERENCES = {"fair": ("blind_hold_aware_heuristic", "all"), "direct": ("blind_hold_aware_heuristic", "burning_only")}
GROWTH_BANDS = ((0, 2), (2, 10), (10, 50), (50, float("inf")))


def activation(scenario_or_row: dict) -> str:
    """Copernicus activation code, without the mapped area."""
    return scenario_or_row["activation_id"][:7]


def recorded(runs: Path) -> dict[tuple[str, str, str], float]:
    """Stored areas by (scenario, configuration, policy) of the 2026-11-26 measurement."""
    rows = json.loads((runs / "water-free-20261126/results.json").read_text())
    return {(row["id"], row["config"], row["policy"]): row["ha"] for row in rows}


def load_stage(stage: str, runs: Path) -> list[dict]:
    """Scenarios of one stage with two aircraft and free water, each with its growth without aircraft."""
    from pandion.geographic_split import load_geographic_split, with_fleet, with_water_model

    if stage not in STAGES:
        raise ValueError(f"unknown stage: {stage}")
    stored = recorded(runs)
    scenarios = [s for s in load_geographic_split("development", runs / "geographic-multi-ignition-family-d73-20261006")
                 if activation(s) not in NEVER_FLOWN and (activation(s) in SELECTION) == (stage == "selection")]
    growth: dict[str, list[float]] = {}
    for s in scenarios:
        start = sum(map(sum, s["fire"].get("burn_mask") or s["fire"]["initial_burn_mask"])) * s["grid"]["cell_size_m"] ** 2 / 1e4
        s["_growth"] = stored[s["scenario_id"], "off", "no_intervention"] - start
        growth.setdefault(activation(s), []).append(s["_growth"])
    if stage in ("design", "confirmation"):
        order = sorted(growth, key=lambda key: (-np.mean(growth[key]), key))
        design = {key for i, key in enumerate(order) if i % 4 in (0, 3)}
        scenarios = [s for s in scenarios if (activation(s) in design) == (stage == "design")]
    extra = {s["scenario_id"]: s.pop("_growth") for s in scenarios}
    flown = with_water_model(with_fleet(scenarios, 2), WATER)
    return [{**s, "_growth": extra[s["scenario_id"]]} for s in flown]


def activation_ci(diff: np.ndarray, groups: np.ndarray) -> list[float]:
    """95 % interval of the mean paired difference, resampling whole activations."""
    sums = np.array([[diff[groups == key].sum(), (groups == key).sum()] for key in sorted(set(groups))])
    pick = np.random.default_rng(0).integers(0, len(sums), (10000, len(sums)))
    means = sums[pick, 0].sum(axis=1) / sums[pick, 1].sum(axis=1)
    return [round(float(v), 2) for v in np.percentile(means, [2.5, 97.5])]
