"""Fly the same fires under conditions that no training used: drops that fail, stronger wind, drier fuel.

They ask whether a comparison between controllers depends on the assumptions of the simulator. Each one changes a single
thing in copies of the scenarios, for networks and rules alike.
"""
from __future__ import annotations

from copy import deepcopy

from .environment import DEFAULT_MOISTURE, DEFAULT_WIND_TO_M_S
from .geographic_family import canonical_hash

_FAILURES = {"drops_fail_10": 0.1, "drops_fail_20": 0.2, "drops_fail_30": 0.3}
_WIND = {"wind_x1.25": 1.25, "wind_x1.5": 1.5}
_DEAD_MOISTURE = {"dry_x0.75": 0.75, "dry_x0.5": 0.5}
STRESS_VARIANTS = (*_FAILURES, *_WIND, *_DEAD_MOISTURE)


def _scale(record: dict, wind_key: str, wind: float, dead: float) -> None:
    if wind != 1.0:
        record[wind_key] = [value * wind for value in record[wind_key]]
    if dead != 1.0:
        record["moisture"] = {key: value * dead if key.startswith("dead_") else value for key, value in record["moisture"].items()}


def with_stress(scenarios: list[dict], name: str) -> list[dict]:
    """Return rehashed copies with one named change: the share of drops that fail, the wind or the dead fuel moisture."""
    if name not in STRESS_VARIANTS:
        raise ValueError(f"Unknown stress variant: {name}")
    wind, dead = _WIND.get(name, 1.0), _DEAD_MOISTURE.get(name, 1.0)
    result = []
    for scenario in scenarios:
        copy = deepcopy(scenario)
        if name in _FAILURES:
            copy.setdefault("water_model", {})["drop_failure"] = {"rate": _FAILURES[name], "seed": 0}
        else:
            fire = copy.get("fire", copy)
            forcing = (copy.get("environment") or {}).get("forcing") or []
            if not forcing:
                if wind != 1.0:
                    fire.setdefault("wind_to_m_s", DEFAULT_WIND_TO_M_S)
                if dead != 1.0:
                    fire.setdefault("moisture", DEFAULT_MOISTURE)
            _scale(fire, "wind_to_m_s", wind if "wind_to_m_s" in fire else 1.0, dead if "moisture" in fire else 1.0)
            for interval in forcing:
                _scale(interval, "midflame_wind_to_m_s", wind, dead)
        copy.setdefault("provenance", {})["stress_variant"] = {"name": name, "original_scenario_hash": scenario.get("scenario_hash")}
        copy.pop("scenario_hash", None)
        copy["scenario_hash"] = canonical_hash(copy)
        result.append(copy)
    return result
