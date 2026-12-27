"""Headless step/reset interface for real-world geographic wildfire scenarios.

Couples real-incident CEMS scenarios (Scott & Burgan 40 fuels, georeferenced waterbodies)
with CL-415 aerial operations and continuous-time Rothermel fire spread.
"""

from __future__ import annotations

from copy import deepcopy
import bisect
import pickle
from typing import Any, Callable

from .aircraft import tank_capacity_l
from .geographic_integrated import geographic_episode, run_geographic_integrated
from .identity import content_hash
from .parametric_actions import MAX_BURNING_FRONTIER, MAX_FRONTIER, FrontierActionMapper
from .policies import candidate_cells, share_candidates

REWARD_REFERENCES = ("heuristic", "no_intervention")
_REFERENCE_CACHE: dict[tuple[str, str], tuple[list[float], float]] = {}


def reference_area_curve(scenario: dict, policy: str) -> Callable[[float], float]:
    """Burned area (ha) of ``policy`` in this scenario as a function of time.
    The reference episode never depends on the learner; cached per scenario content, because
    ``scenario_id`` and ``scenario_hash`` are labels a caller may repeat or omit."""
    if policy not in REWARD_REFERENCES:
        raise ValueError(f"reward_reference must be one of {REWARD_REFERENCES}, got {policy!r}")
    key = (content_hash(scenario), policy)
    if key not in _REFERENCE_CACHE:
        if len(_REFERENCE_CACHE) > 4096:
            _REFERENCE_CACHE.clear()
        replay = run_geographic_integrated(scenario, policy=policy, _record_observations=False)
        times = sorted(t for row in replay["arrival_time_s"] for t in row if t is not None)
        cell_ha = float(scenario["grid"]["cell_size_m"]) ** 2 / 10000.0
        _REFERENCE_CACHE[key] = (times, cell_ha)
    times, cell_ha = _REFERENCE_CACHE[key]
    return lambda t: bisect.bisect_right(times, t + 1e-9) * cell_ha


def _copy(observation: dict | None, *, maps: bool = True) -> dict | None:
    """Independent copy of an observation. The grids are copied row by row and cell by cell, because their
    entries are numbers, strings and flat records; the small remaining fields go through pickle.
    Without ``maps`` the grids, which the simulator builds anew for each decision, are passed on as they are."""
    if observation is None:
        return None
    if maps:
        fire = {**observation["fire"], "cells": [[cell and cell.copy() for cell in line]
                                                 for line in observation["fire"]["cells"]]}
        grids = {key: [row[:] for row in observation[key]] for key in ("fuel_model", "elevation_m")}
    else:
        fire, grids = observation["fire"], {key: observation[key] for key in ("fuel_model", "elevation_m")}
    rest = {key: value for key, value in observation.items() if key != "fire" and key not in grids}
    rest = pickle.loads(pickle.dumps(rest, protocol=pickle.HIGHEST_PROTOCOL))
    return {key: fire if key == "fire" else grids[key] if key in grids else rest[key] for key in observation}


def _copy_orders(orders: list[dict]) -> list[dict]:
    return [{**order, "target_m": list(order["target_m"])} if "target_m" in order else dict(order) for order in orders]


def valid_geographic_actions(observation: dict) -> list[dict]:
    """List valid simulator orders available from delivered information and aircraft state."""
    aircraft = observation["aircraft"]
    if aircraft["phase"] != "idle":
        return [{"type": "HOLD"}]
    if aircraft["water_l"] <= 0:
        return [{"type": "RETURN_TO_REFILL"}]
    actions = [{"type": "HOLD"}]
    if aircraft["water_l"] < tank_capacity_l(aircraft):
        actions.append({"type": "RETURN_TO_REFILL"})
    cell_size = float(observation["cell_size_m"])
    actions.extend(
        {"type": "DROP", "target_m": [c * cell_size, r * cell_size]}
        for r, c in candidate_cells(observation)
    )
    return actions


class GeographicTrainingEnv:
    """A deterministic, observation-only training environment over a real geographic scenario.

    Reward is the negative change in cumulative burned area, in hectares,
    between consecutive decision boundaries, plus an optional drop bonus
    for newly blocked cells on the active fire perimeter. With
    ``reward_reference`` (D-81) the reward also adds the reference policy's
    area growth over the same interval, so a full episode sums to the
    reference's final area minus the policy's final area.

    ``record_observations`` stores each delivered observation in the replay for
    inspection. It is off by default because training never reads it back.

    ``share_observations`` returns the environment's own observation instead of a copy, for loops that
    only read it (training); the caller must not change it (recorded observations hold the same grids).
    """

    reward_units = "ha"
    reward_definition = "-(cumulative_burned_area_t_ha - cumulative_burned_area_previous_ha)"

    def __init__(
        self,
        scenario: dict[str, Any],
        *,
        drop_bonus_per_cell: float = 0.25,
        action_mode: str = "tactical",
        drop_distances: Any = (0,),
        reward_reference: str | None = None,
        record_observations: bool = False,
        share_observations: bool = False,
    ):
        if reward_reference is not None and reward_reference not in REWARD_REFERENCES:
            raise ValueError(f"reward_reference must be one of {REWARD_REFERENCES}, got {reward_reference!r}")
        self._scenario = deepcopy(scenario)
        self._drop_distances = tuple(drop_distances)
        self._drop_bonus_per_cell = float(drop_bonus_per_cell)
        self._action_mode = action_mode
        self._reward_reference = reward_reference
        self._record_observations = bool(record_observations)
        self._branch_growth_pending: list[bool] | None = None
        self._share_observations = bool(share_observations)
        self._burning_frontier = action_mode == "frontier" and bool(scenario.get("water_model", {}).get("burning_cells"))
        self.frontier_truncated_decisions = 0
        self._reference: Callable[[float], float] | None = None
        self._reference_time = 0.0
        if reward_reference is not None:
            self.reward_definition += f" + {reward_reference}_policy_area_growth_over_the_same_interval_ha"
        self._episode: Any = None
        self._observation: dict | None = None
        self._valid: tuple[dict | None, list[dict]] = (None, [])  # an observation and its valid orders
        self._replay: dict | None = None
        self._area_ha = 0.0
        self._drop_count = 0
        self._terminated = False

    def _advance(self, order: dict | None) -> tuple[dict | None, float, list[dict]]:
        """Advance the persistent episode; returns (observation or None, area_ha, drops).

        The simulator state is kept between decisions, so a step costs one
        decision interval instead of a replay of the whole prefix. Results are
        identical to replaying the prefix with ``run_geographic_integrated``.
        """
        try:
            observation, area_ha, drops = (next(self._episode) if order is None
                                           else self._episode.send(order))
            return _copy(observation, maps=not self._share_observations), area_ha, drops
        except StopIteration as finished:
            self._replay = finished.value
            return None, self._replay["affected_area_ha"], self._replay.get("drops", [])

    def _mask(self, observation: dict) -> list[dict]:
        valid = valid_geographic_actions(observation)
        if self._action_mode == "parametric" and self._drop_distances != (0,):
            # D-79: drops beyond the front aim at cells that are not fire-adjacent candidates.
            mapper = self.action_mapper()._tactical
            if observation["aircraft"]["phase"] == "idle" and observation["aircraft"]["water_l"] > 0:
                extra = [{"type": "DROP", "target_m": [c * mapper.cell_size_m, r * mapper.cell_size_m]}
                         for r, c in mapper.targets(observation).values()]
                valid += [order for order in extra if order not in valid]
        return valid

    def _valid_orders(self) -> list[dict]:
        """``_mask`` of the current private observation, worked out once per decision."""
        if self._valid[0] is not self._observation:
            self._valid = (self._observation, self._mask(self._observation))
        return self._valid[1]

    @property
    def action_mask(self) -> list[dict]:
        """Valid actions for the observation most recently returned."""
        if self._observation is None:
            raise RuntimeError("call reset() before reading action_mask")
        if self._terminated:
            return []
        return _copy_orders(self._valid_orders())

    @property
    def replay(self) -> dict:
        """Return a defensive copy of the raw simulator replay after termination."""
        if not self._terminated or self._replay is None:
            raise RuntimeError("replay is available after the episode terminates")
        return deepcopy(self._replay)

    def reset(self, *, seed: int | None = None, _branch_return_only: bool = False) -> dict:
        """Reset to the scenario seed; a supplied seed must match its metadata."""
        if seed is not None and seed != self._scenario.get("seed"):
            raise ValueError("reset seed must match scenario seed for reproducible replay")
        self._terminated = False
        self._replay = None
        self.frontier_truncated_decisions = 0
        self._branch_growth_pending = [True] if _branch_return_only and self._drop_bonus_per_cell <= 0 else None
        self._episode = geographic_episode(self._scenario, "heuristic", truncated=True,
                                           record_observations=self._record_observations,
                                           # Delivered as copies, or shared with a caller that must not change them.
                                           _share_unreached=not self._record_observations,
                                           _branch_growth_pending=self._branch_growth_pending)
        observation, self._area_ha, drops = self._advance(None)
        self._drop_count = len(drops)
        self._terminated = observation is None
        self._observation = observation
        self._reference = (reference_area_curve(self._scenario, self._reward_reference)
                           if self._reward_reference else None)
        self._reference_time = float(observation["time_s"]) if observation is not None else 0.0
        return self._delivered()

    def _remaining_branch_reward(self) -> float | None:
        """Return the exact remaining reward when every continuation leaves the fire area fixed."""
        if self._branch_growth_pending is None or self._branch_growth_pending[0]:
            return None
        if self._reference is None:
            return -0.0
        remaining = self._reference(float(self._scenario["fire"]["horizon_s"])) - self._reference(self._reference_time)
        grid = self._scenario["grid"]
        cell_area = float(grid["cell_size_m"]) ** 2 / 10000.0
        # Integral areas below the exact integer limit allow the reference increments to telescope bit for bit.
        if remaining == 0 or (cell_area.is_integer() and grid["rows"] * grid["cols"] * cell_area < 2**52):
            return remaining
        return None

    def _delivered(self) -> dict:
        """The current observation for the caller: a copy, or the very one when it is shared."""
        if not self._share_observations:
            return _copy(self._observation)
        share_candidates(self._observation)
        return self._observation

    def step(self, action: dict) -> tuple[dict, float, bool, dict]:
        """Apply an action from current mask and return (obs, reward, done, info)."""
        if self._observation is None:
            raise RuntimeError("call reset() before step()")
        if self._terminated:
            raise RuntimeError("episode is terminated; call reset() before stepping again")
        valid = self._valid_orders()
        if not isinstance(action, dict) or action not in valid:
            raise ValueError(f"invalid action; choose one of the actions in info['action_mask']: {valid!r}")
        if self._burning_frontier:
            self.frontier_truncated_decisions += sum(order["type"] == "DROP" for order in valid) > MAX_BURNING_FRONTIER

        previous_observation = self._observation
        next_observation, new_area, new_drops = self._advance(deepcopy(action))
        reward = -(new_area - self._area_ha)
        if self._reference is not None:
            end = (float(next_observation["time_s"]) if next_observation is not None
                   else float(self._scenario["fire"]["horizon_s"]))
            reward += self._reference(end) - self._reference(self._reference_time)
            self._reference_time = end
        self._area_ha = new_area

        if self._drop_bonus_per_cell > 0 and len(new_drops) > self._drop_count:
            for drop_record in new_drops[self._drop_count:]:
                treated = len(drop_record.get("treated_cells", []))
                reward += treated * self._drop_bonus_per_cell
        self._drop_count = len(new_drops)

        self._terminated = next_observation is None
        if next_observation is None:
            next_observation = previous_observation
        self._observation = next_observation  # already a private copy from _advance
        delivered = self._delivered()

        info = {
            "action_mask": _copy_orders(self._valid_orders()) if not self._terminated else [],
            "time_s": self._scenario["fire"]["horizon_s"] if self._terminated else self._observation["time_s"],
            "reward_units": self.reward_units,
            "reward_definition": self.reward_definition,
        }
        return delivered, float(reward), self._terminated, info

    def action_mapper(self) -> Any:
        """Return an ActionMapper matched to this geographic scenario's dimensions."""
        from .model import ActionMapper
        grid = self._scenario["grid"]
        if self._burning_frontier:
            return FrontierActionMapper(grid["cell_size_m"], self._drop_distances, ceiling=MAX_BURNING_FRONTIER)
        return ActionMapper(
            rows=int(grid["rows"]),
            cols=int(grid["cols"]),
            cell_size_m=float(grid["cell_size_m"]),
            action_mode=self._action_mode,
            drop_distances=self._drop_distances,
        )

    def observation_tensorizer(self) -> Any:
        """Return an ObservationTensorizer matched to this geographic scenario."""
        from .model import ObservationTensorizer
        grid = self._scenario["grid"]
        fire = self._scenario["fire"]
        return ObservationTensorizer(
            rows=int(grid["rows"]),
            cols=int(grid["cols"]),
            cell_size_m=float(grid["cell_size_m"]),
            horizon_s=float(fire["horizon_s"]),
        )

    def step_discrete(self, action_index: int) -> tuple[dict, float, bool, dict]:
        """Apply a discrete action index from ActionMapper and advance one step."""
        if self._action_mode == "frontier" and self._observation is not None and action_index >= 2:
            # Action 2 + j is the j-th valid drop: both list the candidate cells in row-major order.
            drops = [order for order in self._valid_orders() if order["type"] == "DROP"]
            if action_index - 2 < min(len(drops), MAX_BURNING_FRONTIER if self._burning_frontier else MAX_FRONTIER):
                return self.step(drops[action_index - 2])
        mapper = self.action_mapper()
        order = mapper.to_order(action_index, observation=self._observation)
        return self.step(order)
