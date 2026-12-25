"""One network per aircraft, and controllers that do not see the rest of the fleet.

Every aircraft may be flown by its own ``ImageActorCritic`` (``--team separate``). ``TeamActorCritic``
holds them and behaves like a single policy: the last number of the vector input says which aircraft
decides, and the module reads it, removes it and asks that aircraft's network.

A blind controller (``--blind-team``) gets the observation without its ``fleet``, so every input is the
one of a flight without others. What stays is the airspace rule of D-63: the simulator refuses a drop
that overlaps the one another aircraft is flying to, so those orders are masked for every controller.
The water already dropped stays visible as well: it is on the map, whoever dropped it.
"""
from __future__ import annotations

from typing import Any

from .geographic_training_env import GeographicTrainingEnv
from .image_model import ImageActorCritic
from .parametric_actions import MAX_BURNING_FRONTIER, MAX_FRONTIER, FrontierActionMapper, ParametricActionMapper
from .policies import claimed_cells

try:
    import torch
except ImportError:  # pragma: no cover - only the environment and the mappers work without PyTorch
    torch = None  # type: ignore[assignment]

TEAMS = ("one", "separate")


def check_team(team: str, blind_team: bool, *, fleet_size: int, input_mode: str, action_mode: str,
               recurrent: bool) -> None:
    """Refuse the configurations these options do not cover; nothing to check with the defaults."""
    if team not in TEAMS:
        raise ValueError(f"team must be one of {TEAMS}, got {team!r}")
    if team == "one" and not blind_team:
        return
    if fleet_size < 2:
        raise ValueError("separate networks and blind teams need a fleet of two or more aircraft")
    if input_mode not in ("image", "cells") or action_mode not in ("parametric", "frontier"):
        raise ValueError("separate networks and blind teams need image or cells inputs with parametric or frontier actions")
    if team == "one" and recurrent:
        raise ValueError("a blind team needs separate networks or no recurrence: the memory of one recurrent network "
                         "covers the decisions of every aircraft, so it would still know what the others did")


def alone(observation: dict) -> dict:
    """The observation as if no other aircraft were flying."""
    return {key: value for key, value in observation.items() if key != "fleet"}


class _BlindTargets:
    """Numbers the drops as if no other aircraft were flying, as the blind inputs do, and masks the
    ones the airspace rule forbids."""

    def targets(self, observation: dict) -> dict[int, tuple[int, int]]:
        claimed = claimed_cells(observation)
        return {i: cell for i, cell in super().targets(alone(observation)).items() if cell not in claimed}

    def valid_drops(self, observation: dict) -> dict:
        return self.targets(observation)

    def target_cell(self, action_index: int, observation: dict) -> tuple[int, int]:
        targets = self.targets(observation)
        if action_index not in targets:
            raise ValueError(f"action {action_index} has no valid target cell")
        return targets[action_index]


class BlindParametricMapper(_BlindTargets, ParametricActionMapper):
    @property
    def _tactical(self) -> BlindParametricMapper:  # where the environment looks for the targets beyond the front
        return self


class BlindFrontierMapper(_BlindTargets, FrontierActionMapper):
    pass


class BlindTeamEnv(GeographicTrainingEnv):
    """The same simulator and orders, with the drops numbered by a blind mapper."""

    def action_mapper(self) -> Any:
        size = self._scenario["grid"]["cell_size_m"]
        if self._action_mode == "frontier":
            return BlindFrontierMapper(size, self._drop_distances,
                                       ceiling=MAX_BURNING_FRONTIER if self._burning_frontier else MAX_FRONTIER)
        return BlindParametricMapper(size, self._drop_distances)

    def step_discrete(self, action_index: int) -> tuple[dict, float, bool, dict]:
        return self.step(self.action_mapper().to_order(action_index, observation=self._observation))


def team_env(blind_team: bool) -> type[GeographicTrainingEnv]:
    return BlindTeamEnv if blind_team else GeographicTrainingEnv


def networks_of(model: Any) -> list:
    """The networks a policy is made of: one per aircraft, or the policy itself."""
    return list(model.networks) if isinstance(model, TeamActorCritic) else [model]


class TeamActorCritic(ImageActorCritic):
    """One ``ImageActorCritic`` per aircraft behind the interface of one.

    A network without decisions in a batch takes no part in it, so its parameters get no gradient and
    the optimiser leaves them alone. With recurrence each network keeps its own memory, which advances
    only when its aircraft decides: the state tensors are [batch, aircraft, hidden].
    """

    def __init__(self, networks: list) -> None:
        torch.nn.Module.__init__(self)
        self.networks = torch.nn.ModuleList(networks)
        for name in ("action_mode", "action_dim", "action_feature_dim", "drop_distances", "slot_raw_features", "use_image",
                     "recurrent", "lstm_hidden_dim", "grid_rows", "grid_cols", "px_per_cell"):
            setattr(self, name, getattr(networks[0], name))

    def initial_state(self, batch_size: int = 1, device: Any = None) -> tuple | None:
        if not self.recurrent:
            return None
        zeros = torch.zeros(batch_size, len(self.networks), self.lstm_hidden_dim, device=device)
        return zeros, zeros.clone()

    def _by_aircraft(self, inputs: tuple) -> list[tuple[int, Any, tuple]]:
        """(aircraft, its rows, its inputs without the aircraft number) for every aircraft in the batch."""
        position = len(inputs) - (2 if self.action_feature_dim else 1)
        vector = inputs[position]
        numbers = vector[:, -1].tolist()
        if not set(numbers) <= set(range(len(self.networks))):
            raise ValueError(f"expected aircraft 0 to {len(self.networks) - 1} at the end of the vector input, got {sorted(set(numbers))}")
        inputs = (*inputs[:position], vector[:, :-1], *inputs[position + 1:])
        parts = []
        for aircraft in range(len(self.networks)):
            rows = [i for i, number in enumerate(numbers) if number == aircraft]
            if rows:
                index = torch.tensor(rows, device=vector.device)
                parts.append((aircraft, index, tuple(t if len(rows) == len(numbers) else t[index] for t in inputs)))
        return parts

    @staticmethod
    def _in_order(parts: list, *outputs: list) -> tuple:
        """Join what each network returned, in the order of the batch."""
        order = torch.argsort(torch.cat([index for _, index, _ in parts]))
        return tuple(torch.cat(output)[order] for output in outputs)

    def forward(self, *inputs: Any, state: tuple | None = None) -> tuple:
        parts = self._by_aircraft(inputs)
        if not self.recurrent:
            results = [self.networks[aircraft](*own) for aircraft, _, own in parts]
            return self._in_order(parts, *zip(*results))
        state = self.initial_state(inputs[-1].shape[0], inputs[-1].device) if state is None else state
        after = tuple(memory.clone() for memory in state)
        results = []
        for aircraft, index, own in parts:
            logits, values, memories = self.networks[aircraft](*own, state=tuple(memory[index, aircraft] for memory in state))
            for new, memory in zip(after, memories):
                new[index, aircraft] = memory
            results.append((logits, values))
        return (*self._in_order(parts, *zip(*results)), after)

    def _episode_distribution(self, inputs: list, action_mask: Any, initial_state: tuple | None) -> tuple:
        parts = self._by_aircraft(tuple(inputs))
        results = []
        for aircraft, index, own in parts:
            start = None if initial_state is None else tuple(memory[:, aircraft] for memory in initial_state)
            distribution, values = self.networks[aircraft]._episode_distribution(own, action_mask[index], start)
            results.append((distribution.logits, values))
        logits, values = self._in_order(parts, *zip(*results))
        return torch.distributions.Categorical(logits=logits), values
