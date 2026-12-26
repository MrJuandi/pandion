"""Reinforcement learning pipeline for real-world geographic wildfire suppression.

Implements PPO training, model selection, and evaluation for the Canadair CL-415
using Tactical Action Abstraction (9 macro-actions), Recurrent LSTM memory,
and real-world Copernicus CEMS scenarios (Scott & Burgan 40 fuels, georeferenced waterbodies).
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .training_state import TrainingState

from .identity import scenario_entry, partition_holdout
from .policy_artifact import file_hash, protect_inputs, read_json_object, write_report
from .geographic_benchmark import run_geographic_benchmark
from .geographic_family import canonical_hash
from .cems_catalog import ACTIVATIONS, incidents_for_split
from .geographic_training_env import REWARD_REFERENCES, GeographicTrainingEnv
from .parametric_actions import MAX_BURNING_FRONTIER
from .team_model import TEAMS, TeamActorCritic, check_team, networks_of, team_env
from .vine import allocate_vine_states, choose_vine_decisions, remaining_time_weights, vine_episode
from .model import (
    HAS_TORCH,
    SpatialActorCritic,
    TACTICAL_ACTION_NAMES,
)

if HAS_TORCH:
    import torch
    import torch.nn.functional as F
else:
    torch = None
    F = None

SMOKE_SCHEMA_VERSION = "nightjar-geographic-ppo-smoke-0.1"
SELECTION_SCHEMA_VERSION = "nightjar-geographic-ppo-selection-0.1"
EVAL_SCHEMA_VERSION = "nightjar-geographic-ppo-eval-0.1"
INPUT_MODES = ("legacy", "image", "cells")
_IMAGE_CACHE: dict[tuple[str, str], Any] = {}


TARGET_MODES = ("parametric", "frontier")  # action sets whose drops are described by per-target features
TARGET_STATE_NEEDS = ("--target-state describes drop targets: it needs --action-features, parametric or frontier "
                      "actions and image or cells inputs")


def make_input_tensorizer(
    scenario: dict[str, Any],
    *,
    input_mode: str = "legacy",
    imagery_dir: Path | str | None = None,
    include_ros: bool = False,
    include_thermal: bool = False,
    measured_intensity: bool = False,
    learned_speed: Any = None,
    learned_hold: Any = None,
    learned_burn: Any = None,
    focus_slots: bool = False,
    action_features: bool = False,
    drop_distances: Any = (0,),
    frontier: bool = False,
    blind_team: bool = False,
    aircraft_number: bool = False,
    target_state: bool = False,
) -> Any:
    """Tensorizer for a scenario: legacy rasters, D-49 image inputs, or the no-image
    ablation ``cells`` (same per-cell/vector inputs, fire state as explicit channels).
    Fleet features are added when the scenario has more than one aircraft.
    ``action_features`` (D-82) and ``drop_distances`` apply to image and cells inputs only,
    and so do ``blind_team`` and ``aircraft_number`` (``pandion.team_model``) and ``target_state``."""
    fleet_features = int(scenario.get("aircraft", {}).get("fleet_size", 1)) > 1
    if input_mode == "legacy":
        return GeographicTrainingEnv(scenario).observation_tensorizer()
    if input_mode == "cells":
        from .policy_inputs import GeographicInputTensorizer
        return GeographicInputTensorizer(scenario, None, include_ros=include_ros, explicit_fire=True,
                                         focus_slots=focus_slots, fleet_features=fleet_features,
                                         action_features=action_features, drop_distances=tuple(drop_distances),
                                         measured_intensity=measured_intensity, learned_speed=learned_speed, learned_hold=learned_hold, learned_burn=learned_burn,
                                         frontier=frontier, blind_team=blind_team, aircraft_number=aircraft_number,
                                         target_state=target_state)
    if input_mode != "image":
        raise ValueError(f"Unknown input_mode: {input_mode}")
    if imagery_dir is None:
        raise ValueError("image inputs need imagery_dir (output of pandion.imagery_acquire)")
    from .imagery_acquire import load_activation_image
    from .policy_inputs import GeographicInputTensorizer

    transform = (scenario.get("augmentation") or {}).get("transform", 0)
    key = (str(imagery_dir), scenario["activation_id"], transform)
    if key not in _IMAGE_CACHE:
        image = load_activation_image(imagery_dir, scenario)
        if transform:
            from .augmentation import augment_image
            image = augment_image(image, transform)
        _IMAGE_CACHE[key] = image
    return GeographicInputTensorizer(scenario, _IMAGE_CACHE[key], include_ros=include_ros,
                                     include_thermal=include_thermal, focus_slots=focus_slots,
                                     fleet_features=fleet_features, action_features=action_features,
                                     drop_distances=tuple(drop_distances),
                                     measured_intensity=measured_intensity, learned_speed=learned_speed, learned_hold=learned_hold, learned_burn=learned_burn,
                                     frontier=frontier, blind_team=blind_team, aircraft_number=aircraft_number,
                                     target_state=target_state)


def _check_target_state(model: Any, state_dict: dict, prefix: str, *_: Any) -> None:
    """Weights and model must agree on ``target_state``; the shapes alone would not say why they differ."""
    built = "target_state" in model._buffers
    if built != (prefix + "target_state" in state_dict):
        raise RuntimeError(f"the weights were trained {'without' if built else 'with'} --target-state and the model was "
                           f"built {'with' if built else 'without'} it")


def build_policy_model(
    scenario: dict[str, Any],
    *,
    input_mode: str = "legacy",
    action_mode: str = "tactical",
    recurrent: bool = True,
    imagery_dir: Path | str | None = None,
    include_ros: bool = False,
    include_thermal: bool = False,
    measured_intensity: bool = False,
    learned_speed: Any = None,
    learned_hold: Any = None,
    learned_burn: Any = None,
    slot_features: bool = False,
    drop_distances: Any = (0,),
    action_features: bool = False,
    action_skip: bool = False,
    team: str = "one",
    blind_team: bool = False,
    target_state: bool = False,
) -> Any:
    """Construct the actor-critic matching an input/action configuration.

    ``team="separate"`` builds one network per aircraft, one after the other from the same random stream.
    The model remembers in ``team_inputs`` which inputs it needs, so whoever flies it need not say so."""
    _require_torch()
    fleet_size = int(scenario.get("aircraft", {}).get("fleet_size", 1))
    check_team(team, blind_team, fleet_size=fleet_size, input_mode=input_mode, action_mode=action_mode, recurrent=recurrent)
    if target_state and not (action_features and action_mode in TARGET_MODES and input_mode != "legacy"):
        raise ValueError(TARGET_STATE_NEEDS)
    grid = scenario["grid"]
    rows, cols = int(grid["rows"]), int(grid["cols"])
    if input_mode == "legacy":
        if action_mode != "tactical":
            raise ValueError("legacy geographic inputs support tactical actions only")
        return SpatialActorCritic(grid_rows=rows, grid_cols=cols,
                                  action_dim=len(TACTICAL_ACTION_NAMES), recurrent=recurrent)
    from .image_model import ImageActorCritic

    tensorizer = make_input_tensorizer(scenario, input_mode=input_mode, imagery_dir=imagery_dir,
                                       include_ros=include_ros, include_thermal=include_thermal,
                                       measured_intensity=measured_intensity, learned_speed=learned_speed, learned_hold=learned_hold, learned_burn=learned_burn,
                                       focus_slots=action_mode in TARGET_MODES, frontier=action_mode == "frontier",
                                       action_features=action_features and action_mode in TARGET_MODES,
                                       drop_distances=drop_distances, target_state=target_state)
    networks = [ImageActorCritic(cell_channels=tensorizer.num_cell_channels,
                                 vector_dim=tensorizer.num_vector_features,
                                 px_per_cell=max(tensorizer.px_per_cell, 1), grid_rows=rows, grid_cols=cols,
                                 action_mode=action_mode, recurrent=recurrent,
                                 use_image=input_mode == "image",
                                 image_channels=getattr(tensorizer, "image_channels", 3),
                                 slot_raw_features=slot_features and action_mode == "parametric",
                                 drop_distances=tuple(drop_distances) if action_mode in TARGET_MODES else (0,),
                                 action_feature_dim=tensorizer.num_action_features, action_skip=action_skip,
                                 frontier_ceiling=tensorizer.frontier_ceiling)
                for _ in range(fleet_size if team == "separate" else 1)]
    model = TeamActorCritic(networks) if team == "separate" else networks[0]
    model.team_inputs = {**({"blind_team": True} if blind_team else {}), **({"aircraft_number": True} if team == "separate" else {}),
                         **({"target_state": True} if target_state else {})}
    model.register_load_state_dict_pre_hook(_check_target_state)
    if target_state:
        model.register_buffer("target_state", torch.tensor(True))
    if blind_team:
        # The shapes do not tell a blind network from one that sees: a loader that forgets the option must fail.
        model.register_buffer("blind_team", torch.tensor(True))
    return model


def save_checkpoint(state: dict, path: Path | str) -> None:
    """Write a state dict atomically: a crash mid-write never leaves a truncated checkpoint at ``path``."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    torch.save(state, tmp)
    os.replace(tmp, path)


def candidate_checkpoint(checkpoint: Path | None, seed: int, candidates: int) -> Path | None:
    """Where one ``--select`` candidate writes its intermediate weights: its own file when there are several."""
    return checkpoint if checkpoint is None or candidates == 1 else Path(f"{checkpoint}.seed{seed}")


def evaluation_checkpoint(checkpoint: Path | str, update: int) -> Path:
    """Where ``--keep-last-evaluations`` writes the weights that the evaluation of ``update`` flew."""
    return Path(f"{checkpoint}.update{update}")


def last_evaluation_updates(updates: int, eval_every: int, keep: int) -> list[int]:
    """Updates of the last ``keep`` periodic evaluations of a run of ``updates``, the final one included."""
    if keep <= 0 or eval_every <= 0:
        return []
    return [u for u in range(1, updates + 1) if u % eval_every == 0 or u == updates][-keep:]


def publish_best(source: Path, target: Path) -> None:
    """Copy the selected candidate's ``.best`` weights over ``target`` atomically."""
    if source == target:
        return
    tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    shutil.copyfile(source, tmp)
    os.replace(tmp, target)


def _write_training_weights(weights: dict, path: Path, state: TrainingState | None) -> None:
    if state is None:
        save_checkpoint(weights, path)
    else:
        from .training_state import save_atomic

        # A file stream gives the archive a stable name across restarts.
        save_atomic({key: value.detach().cpu() for key, value in weights.items()}, path)


def with_fleet(scenarios: list[dict[str, Any]], fleet_size: int) -> list[dict[str, Any]]:
    """Copies of ``scenarios`` flown by ``fleet_size`` identical aircraft (rehashed).

    Additional aircraft start at the water source unless the scenario lists
    ``aircraft.fleet_initial_positions_utm``. Size 1 returns the scenarios unchanged.
    """
    if fleet_size == 1:
        return scenarios
    if fleet_size < 1:
        raise ValueError("fleet_size must be at least 1")
    out = []
    for scenario in scenarios:
        copy = deepcopy(scenario)
        copy["aircraft"]["fleet_size"] = fleet_size
        copy.setdefault("provenance", {})["fleet_override"] = {
            "fleet_size": fleet_size, "original_scenario_hash": scenario.get("scenario_hash")}
        copy.pop("scenario_hash", None)
        copy["scenario_hash"] = canonical_hash(copy)
        out.append(copy)
    return out


def with_water_model(scenarios: list[dict[str, Any]], overrides: dict) -> list[dict[str, Any]]:
    """Apply explicit water settings, preserving other settings and the input scenarios."""
    if not overrides:
        return scenarios
    out = []
    for scenario in scenarios:
        copy = deepcopy(scenario)
        copy.setdefault("water_model", {}).update(deepcopy(overrides))
        copy.setdefault("provenance", {})["water_model_override"] = {
            "water_model": deepcopy(overrides), "original_scenario_hash": scenario.get("scenario_hash")}
        copy.pop("scenario_hash", None)
        copy["scenario_hash"] = canonical_hash(copy)
        out.append(copy)
    return out


def parse_drop_cap(value: str) -> int | None:
    if value.lower() == "none":
        return None
    try:
        cap = int(value)
    except ValueError:
        cap = 0
    if cap < 1:
        raise argparse.ArgumentTypeError("drop cap must be a positive integer or none")
    return cap


def resolve_device(name: str = "cpu") -> str:
    """Map a --device choice to an available torch device string."""
    _require_torch()
    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is not available on this machine")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this machine")
    return name


def _require_torch() -> None:
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for Geographic PPO; install requirements-rl.txt (torch>=2.6).")


def scenario_inputs(directory: Path, *splits: str) -> list[Path]:
    """Files that a command reads from a scenario family."""
    return [directory / "manifest.json", *(path for split in splits for path in (directory / split).glob("*.json"))]


def load_geographic_split(
    split: str, scenarios_dir: Path | str = "runs/geographic-family-real-v2", *, synthetic: bool = False
) -> list[dict]:
    """Load a manifest-verified split; synthetic fixtures must already exist and be explicitly selected."""
    if split not in ("development", "validation", "reserved"):
        raise ValueError(f"Unknown geographic split: {split}")
    scenarios_dir = Path(scenarios_dir)
    split_dir = scenarios_dir / split
    manifest_path = scenarios_dir / "manifest.json"
    if not split_dir.is_dir():
        if synthetic:
            raise FileNotFoundError(f"Synthetic mode requires an existing explicitly generated split directory: {split_dir}")
        raise FileNotFoundError(f"Geographic split directory not found: {split_dir}")
    paths = sorted(split_dir.glob("*.json"))
    if not paths:
        raise ValueError(f"Geographic split contains no scenario JSON files: {split_dir}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Geographic family manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid geographic family manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid geographic family manifest object: {manifest_path}")
    manifest_scenarios = manifest.get("scenarios")
    if not isinstance(manifest_scenarios, dict):
        raise ValueError(f"Manifest has no valid scenario split mapping: {manifest_path}")
    split_entries = manifest_scenarios.get(split)
    if not isinstance(split_entries, list) or any(not isinstance(entry, dict) or "scenario_id" not in entry for entry in split_entries):
        raise ValueError(f"Invalid or missing manifest entries for split '{split}' in {manifest_path}")
    expected = {entry["scenario_id"]: entry for entry in split_entries}
    if len(expected) != len(split_entries):
        raise ValueError(f"Duplicate scenario IDs in manifest split '{split}': {manifest_path}")
    designated = set(incidents_for_split(split))
    scenarios = []
    seen_ids = set()
    for path in paths:
        try:
            scenario = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid scenario JSON {path}: {exc}") from exc
        if not isinstance(scenario, dict):
            raise ValueError(f"Scenario JSON must contain an object: {path}")
        sid = scenario.get("scenario_id")
        entry = expected.get(sid)
        if entry is None:
            raise ValueError(f"Scenario is absent from manifest: {path}")
        if sid in seen_ids:
            raise ValueError(f"Duplicate scenario ID in split directory: {sid!r} ({path})")
        seen_ids.add(sid)
        activation_id = scenario.get("activation_id")
        if (not isinstance(activation_id, str) or scenario.get("split") != split
                or activation_id != entry.get("activation_id")
                or activation_id not in designated or entry.get("activation_id") not in designated):
            raise ValueError(f"Scenario split/activation does not match requested '{split}' partition: {path}")
        actual_hash = canonical_hash({k: v for k, v in scenario.items() if k != "scenario_hash"})
        if scenario.get("scenario_hash") != actual_hash or entry.get("hash") != actual_hash:
            raise ValueError(f"Scenario embedded or manifest hash mismatch: {path}")
        kind = scenario.get("source_kind")
        provenance = scenario.get("provenance")
        if not isinstance(provenance, dict):
            raise ValueError(f"Scenario has invalid provenance object: {path}")
        source_hash = provenance.get("source_zip_sha256")
        stage = provenance.get("source_stage")
        product = ACTIVATIONS[activation_id]["products"].get(stage) if isinstance(stage, str) else None
        valid_source = (kind == "synthetic_fixture" and source_hash is None) or (
            kind == "copernicus_cems" and product is not None
            and source_hash == product["sha256"]
            and provenance.get("source_product_code") == product["product_code"]
            and provenance.get("source_product_filename") == product["vector_filename"]
            and provenance.get("image_acquired_at_utc") == product["acquired_at_utc"]
        )
        if (kind != manifest.get("source_kind") or kind != entry.get("source_kind")
                or source_hash != entry.get("source_zip_sha256") or not valid_source
                or kind not in (("synthetic_fixture",) if synthetic else ("copernicus_cems",))):
            raise ValueError(f"Unexpected or unregistered source provenance in {path}: {kind!r}")
        scenarios.append(scenario)
    if set(expected) != {scenario["scenario_id"] for scenario in scenarios}:
        raise ValueError(f"Scenario membership does not match manifest for {split_dir}")
    return scenarios


def _dataset_report(scenarios_dir: Path | str, splits: dict[str, list[dict]]) -> dict[str, Any]:
    return {
        "scenarios_dir": str(Path(scenarios_dir)),
        "splits": {
            split: [scenario_entry(scenario) for scenario in scenarios]
            for split, scenarios in splits.items()
        },
    }


def returns_and_advantages(
    rewards: list[float],
    values: list[float],
    gamma: float = 0.99,
    *,
    gae_lambda: float | None = None,
    normalize: bool = True,
) -> tuple[Any, Any]:
    """Returns and advantages for one terminated episode.

    ``gae_lambda=None`` (default) uses Monte Carlo discounted returns and
    advantage = return - value. Otherwise generalized advantage estimation:
    delta_t = r_t + gamma * V_{t+1} - V_t (V = 0 after termination),
    A_t = sum_k (gamma * lambda)^k delta_{t+k}, and the value target is A_t + V_t.
    ``normalize`` standardizes advantages within the episode (legacy behaviour);
    batch-level normalization is done in ``ppo_update_geographic`` instead.
    """
    _require_torch()
    value_tensor = torch.tensor(values, dtype=torch.float32)
    if gae_lambda is None:
        returns = []
        running = 0.0
        for reward in reversed(rewards):
            running = reward + gamma * running
            returns.append(running)
        returns.reverse()
        result = torch.tensor(returns, dtype=torch.float32)
        advantage = result - value_tensor
    else:
        advantages = [0.0] * len(rewards)
        running = 0.0
        for t in reversed(range(len(rewards))):
            next_value = values[t + 1] if t + 1 < len(values) else 0.0
            delta = rewards[t] + gamma * next_value - values[t]
            running = delta + gamma * gae_lambda * running
            advantages[t] = running
        advantage = torch.tensor(advantages, dtype=torch.float32)
        result = advantage + value_tensor
    if not normalize or advantage.numel() == 0:
        return result, advantage
    std = advantage.std(unbiased=False)
    norm_advantage = (advantage - advantage.mean()) / (std + 1e-8) if std > 1e-6 else (advantage - advantage.mean())
    return result, norm_advantage


class RewardScaler:
    """Divide rewards by the running standard deviation of discounted returns.

    Same idea as Gymnasium's ``NormalizeReward``: keeps value targets near unit
    scale so the critic loss does not swamp the policy term. The trainer updates
    the statistics with each collected batch before computing its targets.
    """

    def __init__(self, gamma: float = 0.99, epsilon: float = 1e-8) -> None:
        self.gamma, self.epsilon = gamma, epsilon
        self.count, self.mean, self.m2 = 0, 0.0, 0.0

    @property
    def scale(self) -> float:
        if self.count < 2:
            return 1.0
        return 1.0 / ((self.m2 / self.count) ** 0.5 + self.epsilon)

    def update(self, rewards: list[float]) -> None:
        running = 0.0
        for reward in rewards:
            running = running * self.gamma + reward
            self.count += 1
            delta = running - self.mean
            self.mean += delta / self.count
            self.m2 += delta * (running - self.mean)


def rollout_geographic(
    model: Any,
    scenario: dict[str, Any],
    *,
    device: Any = None,
    deterministic: bool = False,
    drop_bonus_per_cell: float = 0.25,
    input_mode: str = "legacy",
    imagery_dir: Path | str | None = None,
    include_ros: bool = False,
    include_thermal: bool = False,
    measured_intensity: bool = False,
    learned_speed: Any = None,
    learned_hold: Any = None,
    learned_burn: Any = None,
    gamma: float = 0.99,
    gae_lambda: float | None = None,
    reward_scale: float = 1.0,
    normalize_advantages: bool = True,
    skip_forced: bool = False,
    inference_only: bool = False,
    replay_out: list[dict] | None = None,
    record_observations: bool = True,
    reward_reference: str | None = None,
    trail: list | None = None,
) -> tuple[list[dict], dict[str, Any]]:
    """Execute a single rollout of the CL-415 in a geographic scenario.

    With ``reward_reference`` (D-81) each step's reward also adds the reference
    policy's ("heuristic" or "no_intervention") burned-area growth over the same
    interval, so the episode's rewards sum to reference minus policy final area.
    With ``skip_forced`` (D-64), steps whose mask allows a single action are
    executed without querying the model and are not training records; their
    reward is added to the preceding decision (or the first one), so returns
    are unchanged while forward passes and BPTT length shrink. The recurrent
    state then advances only at real decisions, in training and evaluation alike.

    Value targets and advantages use rewards multiplied by ``reward_scale``;
    ``metrics["total_reward"]`` and each record's ``reward`` stay unscaled.

    The model's ``action_mode`` (tactical by default) selects the action mapper;
    ``input_mode`` selects legacy rasters or D-49 image inputs. ``trail`` receives, for each decision, what
    ``vine_episode`` needs to branch there without asking the network again. ``replay_out`` receives
    the replay, with each decision's observation unless ``record_observations`` is False.
    """
    _require_torch()
    action_mode = getattr(model, "action_mode", "tactical")
    water_model = getattr(model, "_pandion_inference", {}).get("water_model")
    if water_model and scenario.get("provenance", {}).get("water_model_override", {}).get("water_model") != water_model:
        scenario = with_water_model([scenario], water_model)[0]
    team_inputs = getattr(model, "team_inputs", {})
    env = team_env(team_inputs.get("blind_team", False))(
        scenario, drop_bonus_per_cell=drop_bonus_per_cell, action_mode=action_mode,
        drop_distances=getattr(model, "drop_distances", (0,)), reward_reference=reward_reference,
        record_observations=record_observations and replay_out is not None, share_observations=True)
    observation = env.reset(seed=scenario.get("seed"))
    mapper = env.action_mapper()
    tensorizer = make_input_tensorizer(scenario, input_mode=input_mode, imagery_dir=imagery_dir,
                                       include_ros=include_ros, include_thermal=include_thermal,
                                       measured_intensity=measured_intensity, learned_speed=learned_speed, learned_hold=learned_hold, learned_burn=learned_burn,
                                       focus_slots=action_mode in TARGET_MODES, frontier=action_mode == "frontier",
                                       action_features=getattr(model, "action_feature_dim", 0) > 0,
                                       drop_distances=getattr(model, "drop_distances", (0,)), **team_inputs)

    records: list[dict] = []
    rewards: list[float] = []
    value_tensors: list[Any] = []
    total_reward = 0.0
    carried = 0.0  # forced-step reward seen before the first decision
    done = False
    state = None
    is_recurrent = getattr(model, "recurrent", False)
    kept = {} if trail is None else {"trail": trail}

    while not done:
        if skip_forced:
            valid = mapper.compute_mask(observation)
            if sum(valid) == 1:
                observation, reward, done, _ = env.step_discrete(valid.index(True))
                total_reward += reward
                if rewards:
                    rewards[-1] += reward
                else:
                    carried += reward
                continue
        inputs = tuple(tensorizer.to_torch(observation, device=device))
        mask = mapper.to_mask_torch(observation, device=device)

        with torch.no_grad():
            if is_recurrent:
                action, log_prob, _, value, next_state = model.get_action(
                    *inputs, mask, deterministic=deterministic, state=state, **kept
                )
                state = next_state
            else:
                action, log_prob, _, value = model.get_action(
                    *inputs, mask, deterministic=deterministic, **kept
                )

        decision_time_s = float(observation["time_s"])
        next_obs, reward, done, _ = env.step_discrete(int(action.item()))

        if not inference_only:
            records.append({
                "time_s": decision_time_s,
                "inputs": tuple(t.squeeze(0) for t in inputs),
                "mask": mask.squeeze(0),
                "action": action.squeeze(0),
                "log_prob": log_prob.squeeze(0),
            })
        rewards.append(reward + carried)
        carried = 0.0
        total_reward += reward
        value_tensors.append(value.squeeze(0))
        observation = next_obs

    if not inference_only:
        values = torch.stack(value_tensors).cpu().tolist() if value_tensors else []
        returns, advantages = returns_and_advantages([r * reward_scale for r in rewards], values, gamma,
                                                     gae_lambda=gae_lambda, normalize=normalize_advantages)
        returns, advantages = returns.to(device), advantages.to(device)
        for record, ret, adv, reward in zip(records, returns, advantages, rewards):
            record["return"] = ret
            record["advantage"] = adv
            record["reward"] = reward
        for record, value in zip(records, values):
            record["value"] = value

    replay = env.replay
    if replay_out is not None:
        replay_out.append(replay)
    metrics = {
        "scenario_id": scenario.get("scenario_id", "geo-scenario"),
        "initial_burned_ha": replay["outcomes"]["initial_burned_ha"],
        "final_burned_ha": replay["outcomes"]["final_burned_ha"],
        "net_expansion_ha": replay["outcomes"]["net_expansion_ha"],
        "affected_area_ha": replay["affected_area_ha"],
        "drops_count": replay["aircraft_metrics"]["drops_count"],
        "refills_count": replay["aircraft_metrics"]["refills_count"],
        "water_dropped_l": replay["aircraft_metrics"]["total_water_dropped_l"],
        "flight_distance_km": replay["aircraft_metrics"]["total_flight_distance_km"],
        "rejected_orders": replay["aircraft_metrics"]["rejected_orders"],
        "total_reward": round(float(total_reward), 4),
        "steps_count": len(records),
    }
    if action_mode == "frontier" and scenario.get("water_model", {}).get("burning_cells"):
        metrics["frontier_truncated_decisions"] = env.frontier_truncated_decisions
    return records, metrics


def _stack_inputs(records: list[dict]) -> tuple:
    return tuple(torch.stack(parts) for parts in zip(*(r["inputs"] for r in records)))


def _pack_episode(records: list[dict]) -> dict:
    """Prepare immutable rollout tensors once, reused across PPO epochs."""
    packed = {"inputs": _stack_inputs(records),
              **{key: torch.stack([r[key] for r in records]).detach()
                 for key in ("mask", "action", "log_prob", "return", "advantage")}}
    branched = [(t, r["vine"]) for t, r in enumerate(records) if "vine" in r]
    if branched:
        device = packed["action"].device
        packed["vine_index"] = torch.tensor([t for t, _ in branched], dtype=torch.long, device=device)
        for key in ("action", "log_prob", "advantage"):
            packed[f"vine_{key}"] = torch.stack([v[key] for _, v in branched]).to(device).detach()
    return packed


def ppo_update_geographic(
    model: Any,
    optimizer: Any,
    records: list[dict] | list[list[dict]],
    clip_ratio: float = 0.2,
    *,
    epochs: int = 1,
    minibatches: int = 1,
    normalize_advantages: bool = False,
    target_kl: float | None = None,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    diagnostics: dict[str, Any] | None = None,
    validate_finite: bool = False,
) -> float:
    """Clipped PPO over rollout episodes, with BPTT if recurrent.

    Each optimizer step minimizes the mean over its steps of the clipped policy
    term + ``value_coef`` × squared value error − ``entropy_coef`` × entropy.
    Gradients are accumulated one episode at a time (sums divided by the
    minibatch step count), equal to one batched backward with one episode's
    activations in memory. Minibatches are groups of whole episodes, so
    recurrent sequences stay intact; ``epochs`` passes reuse the same rollouts.
    ``normalize_advantages`` standardizes advantages over the whole batch.
    ``target_kl`` stops further epochs once the mean approximate KL over all
    samples of an epoch exceeds 1.5 × target. ``diagnostics`` receives the last
    epoch's KL and sample count, epochs run, and whether training stopped early.
    The defaults (1 epoch, 1 minibatch) are the original single-step update.
    Gradients are clipped to norm 0.5, for each network of a team on its own.
    Returns the mean loss over optimizer steps.

    Branched mode (D-85): when any record carries ``"vine"`` (sampled actions, their
    log-probabilities at collection and branched advantages), the policy term is the
    clipped surrogate over those branched samples only, averaged over the samples of
    the minibatch; the value and entropy terms still cover every step.
    """
    _require_torch()
    if diagnostics is not None:
        diagnostics.update(approx_kl=None, kl_samples=0, epochs_run=0, stopped_early=False)
    if not records:
        return 0.0

    episodes = [ep for ep in ([records] if isinstance(records[0], dict) else records) if ep]
    if not episodes:
        return 0.0
    branched = any("vine" in r for ep in episodes for r in ep)
    adv_key = "vine" if branched else "advantage"
    adv_mean, adv_std = 0.0, 1.0
    if normalize_advantages:
        all_adv = torch.cat([r["vine"]["advantage"] if branched else r["advantage"].reshape(1)
                             for ep in episodes for r in ep if adv_key in r])
        adv_mean, adv_std = float(all_adv.mean()), float(all_adv.std(unbiased=False)) + 1e-8
    minibatches = max(1, min(minibatches, len(episodes)))
    packed = [_pack_episode(ep) for ep in episodes]
    losses = []
    max_epochs = max(1, epochs)
    for epoch in range(1, max_epochs + 1):
        order = torch.randperm(len(episodes)).tolist() if minibatches > 1 else list(range(len(episodes)))
        groups = [order[i::minibatches] for i in range(minibatches)]
        kl_sum = 0.0
        kl_samples = 0
        for group in groups:
            group_steps = sum(len(episodes[i]) for i in group)
            group_samples = (sum(packed[i]["vine_action"].numel() for i in group if "vine_action" in packed[i])
                             if branched else group_steps)
            optimizer.zero_grad()
            group_loss = 0.0
            for index in group:
                tensors = packed[index]
                inputs, masks, actions = tensors["inputs"], tensors["mask"], tensors["action"]
                old_log_probs, returns = tensors["log_prob"], tensors["return"]

                if branched:
                    all_log_probs, entropy, values = model.evaluate_log_probs(*inputs, masks)
                    if "vine_index" in tensors:
                        rows = all_log_probs[tensors["vine_index"]]
                        log_probs = rows.gather(1, tensors["vine_action"])
                        old_log_probs = tensors["vine_log_prob"]
                        advantages = (tensors["vine_advantage"] - adv_mean) / adv_std
                    else:
                        log_probs = old_log_probs = advantages = torch.zeros(0, device=all_log_probs.device)
                else:
                    log_probs, entropy, values = model.evaluate_actions(*inputs, masks, actions)
                    advantages = (tensors["advantage"] - adv_mean) / adv_std
                log_ratio = log_probs - old_log_probs
                ratio = log_ratio.exp()
                clipped_ratio = ratio.clamp(1.0 - clip_ratio, 1.0 + clip_ratio)
                policy_sum = -torch.minimum(ratio * advantages, clipped_ratio * advantages).sum()
                value_sum = ((values - returns) ** 2).sum()
                loss = (policy_sum / max(group_samples, 1)
                        + (value_coef * value_sum - entropy_coef * entropy.sum()) / group_steps)
                loss_value = float(loss.item())
                if validate_finite and not math.isfinite(loss_value):
                    raise FloatingPointError(f"Non-finite PPO loss: {loss_value}")
                loss.backward()
                group_loss += loss_value
                samples = log_ratio.numel()
                if samples:
                    with torch.no_grad():
                        sample_kl = float(((ratio - 1.0) - log_ratio).mean())
                    if validate_finite and not math.isfinite(sample_kl):
                        raise FloatingPointError(f"Non-finite PPO KL divergence: {sample_kl}")
                    kl_sum += sample_kl * samples
                    kl_samples += samples
            for network in networks_of(model):
                torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=0.5, error_if_nonfinite=validate_finite)
            optimizer.step()
            losses.append(group_loss)
        approx_kl = kl_sum / kl_samples if kl_samples else None
        stopped_early = (epoch < max_epochs and target_kl is not None
                         and approx_kl is not None and approx_kl > 1.5 * target_kl)
        if stopped_early:
            break
    if diagnostics is not None:
        diagnostics.update(approx_kl=approx_kl, kl_samples=kl_samples, epochs_run=epoch, stopped_early=stopped_early)
    return sum(losses) / len(losses)


def holdout_evaluation(
    model: Any,
    scenarios: list[dict[str, Any]],
    *,
    device: Any = None,
    **rollout_options: Any,
) -> dict[str, Any]:
    """Score a selected policy and the baselines on scenarios used neither for
    training nor for selection (D-68)."""
    policy = evaluate_geographic_policy(model, scenarios, device=device, **rollout_options)
    names = ("no_intervention", "heuristic", "containment_heuristic", "hold_aware_heuristic", "random_valid_mean")
    rows = []
    for scenario, metrics in zip(scenarios, policy):
        bench = run_geographic_benchmark(scenario, random_seeds=(42, 43))["policies"]
        rows.append({**scenario_entry(scenario), "policy_ha": metrics["final_burned_ha"],
                     **({"frontier_truncated_decisions": metrics["frontier_truncated_decisions"]}
                        if "frontier_truncated_decisions" in metrics else {}),
                     **{f"{name}_ha": bench[name]["final_burned_ha"] for name in names}})
    count = max(len(rows), 1)
    return {
        "activation_ids": sorted({s["activation_id"] for s in scenarios}),
        "scenarios": len(rows),
        "policy_mean_ha": round(sum(r["policy_ha"] for r in rows) / count, 4),
        "baselines_mean_ha": {name: round(sum(r[f"{name}_ha"] for r in rows) / count, 4) for name in names},
        "policy_better_than_heuristic": sum(r["policy_ha"] < r["heuristic_ha"] for r in rows),
        "policy_equal_to_heuristic": sum(r["policy_ha"] == r["heuristic_ha"] for r in rows),
        "rows": rows,
    }


def evaluate_geographic_policy(
    model: Any,
    scenarios: list[dict[str, Any]],
    *,
    device: Any = None,
    **input_options: Any,
) -> list[dict[str, Any]]:
    """Deterministically evaluate the model policy across a set of scenarios."""
    _require_torch()
    model.eval()
    results = []
    with torch.no_grad():
        for sc in scenarios:
            _, metrics = rollout_geographic(model, sc, device=device, deterministic=True, inference_only=True, **input_options)
            results.append(metrics)
    model.train()
    return results


def _selection_reference(scenarios: list[dict], cache_path: Path | None) -> dict:
    from .geographic_integrated import run_geographic_integrated

    policy = "finish_limited_heuristic"
    entries = [scenario_entry(scenario) for scenario in scenarios]

    def fly() -> dict:
        rows = [{**entry, "final_burned_ha": run_geographic_integrated(
            scenario, policy, _record_observations=False)["outcomes"]["final_burned_ha"]}
            for entry, scenario in zip(entries, scenarios)]
        return {"policy": policy, "rows": rows,
                "mean_burned_ha": sum(row["final_burned_ha"] for row in rows) / len(rows)}

    if cache_path is None:
        return fly()

    import sqlite3
    import platform
    from contextlib import closing
    from .policy_artifact import execution_provenance

    code = execution_provenance()
    identity = {"version": 1, "policy": policy, "scenarios": [row["scenario_hash"] for row in entries],
                "source": code["source_sha256"], "packages": code["packages"],
                "python": code["python"], "platform": platform.platform()}
    key = canonical_hash(identity)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(cache_path, timeout=300)) as db, db:
        # Reserve the write before reading. Two seeds arriving together share one flight per case.
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS selection_reference "
                   "(key TEXT PRIMARY KEY, identity TEXT, result TEXT, sha256 TEXT)")
        saved = db.execute("SELECT identity, result, sha256 FROM selection_reference WHERE key = ?",
                           (key,)).fetchone()
        if saved is not None:
            result = json.loads(saved[1])
            if json.loads(saved[0]) != identity or canonical_hash(result) != saved[2]:
                raise ValueError(f"{cache_path}: selection reference failed its hash check")
            return result
        result = fly()
        db.execute("INSERT INTO selection_reference VALUES (?, ?, ?, ?)",
                   (key, json.dumps(identity), json.dumps(result), canonical_hash(result)))
        return result


_WORKER_MODELS: dict[str, Any] = {}


def _worker_model(build_kwargs: dict, state_dict: dict, scenario: dict) -> Any:
    """This worker's CPU model with the current weights."""
    torch.set_num_threads(1)
    key = repr((sorted(build_kwargs.items()), bool(scenario.get("water_model", {}).get("burning_cells"))))
    model = _WORKER_MODELS.get(key)
    if model is None:
        model = build_policy_model(scenario, **build_kwargs)
        _WORKER_MODELS[key] = model
    model.load_state_dict({key: torch.from_numpy(value) for key, value in state_dict.items()})
    return model


def _rollout_task(task: tuple) -> tuple[list[dict], dict[str, Any]]:
    """Worker-process rollout on CPU with the current weights (D-64)."""
    build_kwargs, state_dict, scenario, rollout_kwargs, seed = task
    model = _worker_model(build_kwargs, state_dict, scenario)
    torch.manual_seed(seed)
    kwargs = {"deterministic": False, **rollout_kwargs}
    with torch.no_grad():
        return rollout_geographic(model, scenario, device=None, **kwargs)


def _pack_records(records: list[dict]) -> dict[str, Any]:
    """Decision records as one array per field: far cheaper to send to another process and to the GPU than one
    tensor per field and decision (D-148)."""
    return {key: (tuple(torch.stack(part).numpy() for part in zip(*(r[key] for r in records))) if key == "inputs"
                  else torch.stack([r[key] for r in records]).numpy() if torch.is_tensor(value)
                  else [r[key] for r in records])
            for key, value in (records[0].items() if records else ())}


def _unpack_records(packed: dict[str, Any], device: Any = None) -> list[dict]:
    """The records of ``_pack_records``, as views of one tensor per field on ``device``."""
    fields = {key: (list(zip(*(torch.from_numpy(part).to(device) for part in value))) if key == "inputs"
                    else torch.from_numpy(value).to(device).unbind() if hasattr(value, "dtype") else value)
              for key, value in packed.items()}
    return [dict(zip(fields, values)) for values in zip(*fields.values())]


def _pack_trail(trail: list) -> tuple:
    """Log-probabilities, next recurrent states and probabilities of an episode, as arrays."""
    if not trail:
        return None, None, None
    log_probs, states, probs = zip(*trail)
    return (torch.stack(log_probs).numpy(),
            None if states[0] is None else tuple(torch.stack(part).numpy() for part in zip(*states)),
            torch.stack(probs).numpy())


def _unpack_trail(packed: tuple) -> list:
    log_probs, states, probs = packed
    if log_probs is None:
        return []
    return list(zip(torch.from_numpy(log_probs).unbind(),
                    [None] * len(log_probs) if states is None else zip(*(torch.from_numpy(part).unbind() for part in states)),
                    torch.from_numpy(probs).unbind()))


def _prepare_task(task: tuple) -> dict[str, dict]:
    """What an episode needs and does not depend on the weights: the flight of the reference rule and the learned speed
    maps. The workers do it for the next update while the GPU learns (D-148)."""
    from .geographic_training_env import _REFERENCE_CACHE, reference_area_curve
    from .learned_spread import _SPEED_CACHE, keep_scenario_speeds

    scenario, reward_reference, learned_speed = task
    torch.set_num_threads(1)
    _SPEED_CACHE.clear()
    _REFERENCE_CACHE.clear()
    if reward_reference:
        reference_area_curve(scenario, reward_reference)
    if learned_speed:
        keep_scenario_speeds(scenario, learned_speed)
    return {"speed_maps": dict(_SPEED_CACHE), "reference": dict(_REFERENCE_CACHE)}


def _collect_task(task: tuple) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """``_rollout_task`` with packed records that also returns what the branches of the episode would compute again
    (D-147): the network's answer at each decision, the learned speed maps and the reference curve, with the seconds
    that the episode took. The task may bring what ``_prepare_task`` worked out."""
    from .geographic_training_env import _REFERENCE_CACHE
    from .learned_spread import _SPEED_CACHE

    started = time.monotonic()
    _SPEED_CACHE.clear()  # what is left afterwards belongs to this episode
    _REFERENCE_CACHE.clear()
    trail: list = []
    build_kwargs, state_dict, scenario, rollout_kwargs, seed, prepared = task
    if prepared:
        _SPEED_CACHE.update(prepared["speed_maps"])
        _REFERENCE_CACHE.update(prepared["reference"])
    records, metrics = _rollout_task((build_kwargs, state_dict, scenario, {**rollout_kwargs, "trail": trail}, seed))
    return _pack_records(records), metrics, {"trail": _pack_trail(trail), "speed_maps": dict(_SPEED_CACHE), "reference": dict(_REFERENCE_CACHE),
                              "seconds": time.monotonic() - started}


def _vine_task(task: tuple) -> list[dict[str, Any]]:
    """Worker-process branching of one collected episode on CPU (D-85)."""
    from .geographic_training_env import _REFERENCE_CACHE
    from .learned_spread import keep_speed_maps

    build_kwargs, state_dict, scenario, decision_actions, chosen, vine_kwargs, known = task
    model = _worker_model(build_kwargs, state_dict, scenario)
    model.eval()
    keep_speed_maps(known["speed_maps"])
    _REFERENCE_CACHE.update(known["reference"])
    # Workers run on CPU, so branches can be forked from one replay (D-90); results are identical.
    snapshot = hasattr(os, "fork")
    return vine_episode(model, scenario, decision_actions, chosen, snapshot=snapshot, advantages_only=True,
                        trail=_unpack_trail(known["trail"]) if snapshot else None, **vine_kwargs)


def attach_vine_samples(records: list[dict], branches: list[dict[str, Any]], device: Any = None) -> int:
    """Store branched samples on the decision records they belong to; returns the sample count.

    Each branched decision gets ``record["vine"] = {"action", "log_prob", "advantage"}``
    with the leave-one-out advantage of every sampled action, in hectares (D-85)."""
    from .vine import leave_one_out_advantages
    count = 0
    for branch in branches:
        records[branch["decision"]]["vine"] = {
            "action": torch.tensor(branch["actions"], dtype=torch.long, device=device),
            "log_prob": torch.tensor(branch["log_probs"], dtype=torch.float32, device=device),
            "advantage": torch.tensor(leave_one_out_advantages(branch["returns"]), dtype=torch.float32,
                                      device=device),
        }
        count += len(branch["actions"])
    return count


def _to_device(records: list[dict], device: Any) -> list[dict]:
    for record in records:
        for key, value in list(record.items()):
            if key == "inputs":
                record[key] = tuple(t.to(device) for t in value)
            elif torch.is_tensor(value):
                record[key] = value.to(device)
    return records


def train_geographic_ppo(
    dev_scenarios: list[dict[str, Any]],
    *,
    updates: int = 1,
    episodes_per_update: int = 1,
    lr: float = 3e-4,
    recurrent: bool = True,
    device: Any = None,
    resume_checkpoint: Path | str | None = None,
    input_mode: str = "legacy",
    action_mode: str = "tactical",
    imagery_dir: Path | str | None = None,
    include_ros: bool = False,
    include_thermal: bool = False,
    measured_intensity: bool = False,
    learned_speed: Any = None,
    learned_hold: Any = None,
    learned_burn: Any = None,
    checkpoint_path: Path | str | None = None,
    checkpoint_every: int = 0,
    ppo_epochs: int = 1,
    minibatches: int = 1,
    gae_lambda: float | None = None,
    reward_scaling: bool = False,
    target_kl: float | None = None,
    entropy_coef: float = 0.01,
    entropy_coef_final: float | None = None,
    skip_forced: bool = False,
    drop_bonus_per_cell: float = 0.25,
    rollout_workers: int = 1,
    image_checkpoint_chunk: int | None = None,
    augment: bool = False,
    slot_features: bool = False,
    drop_distances: Any = (0,),
    selection_scenarios: list[dict[str, Any]] | None = None,
    eval_every: int = 0,
    async_selection: bool = False,
    keep_last_evaluations: int = 0,
    history: list[dict[str, Any]] | None = None,
    update_diagnostics: list[dict[str, Any]] | None = None,
    rollout_envs: int = 1,
    gamma: float = 1.0,
    reward_reference: str | None = None,
    action_features: bool = False,
    action_skip: bool = False,
    team: str = "one",
    blind_team: bool = False,
    target_state: bool = False,
    vine_states: int = 0,
    vine_actions: int = 4,
    vine_allocation: str = "uniform",
    vine_weighting: str = "uniform",
    scenario_weights: dict[str, float] | None = None,
    training_state: TrainingState | None = None,
) -> tuple[Any, list[float]]:
    """Train a geographic policy (legacy SpatialActorCritic or D-49 ImageActorCritic).

    With ``checkpoint_every > 0`` the weights are written to ``<checkpoint_path>.partial``
    every that many updates, for restarting from weights with ``--resume``.
    With ``eval_every > 0`` and ``selection_scenarios`` (D-66) the policy is
    evaluated deterministically every ``eval_every`` updates and at the end; the
    weights with the lowest mean final burned area are restored before
    returning and saved to ``<checkpoint_path>.best``. Each evaluation is appended
    to ``history`` when given. With ``async_selection``, CPU rollout workers fly the
    frozen snapshot during the next PPO update. ``keep_last_evaluations`` also writes the weights of that many
    last evaluations to ``<checkpoint_path>.update<N>``. Each PPO update appends its KL and epoch details
    to ``update_diagnostics`` when given. With ``augment`` (D-65) each episode uses one of the eight rotations/mirrors
    of its scenario, chosen at random. With ``rollout_envs == 1`` and
    ``rollout_workers > 1`` the existing CPU model-copy collector is retained.
    With ``rollout_envs > 1`` only the parent owns the model/device; workers own
    simulation and tensorization. The update itself runs on ``device``. The entropy bonus decays linearly from ``entropy_coef`` to
    ``entropy_coef_final`` over the updates (constant when the latter is None).
    ``rollout_envs`` batches policy inference over independent episodes;
    ``rollout_workers`` optionally moves CPU environments into persistent
    spawned processes. Policy weights stay fixed throughout collection.
    ``gamma`` discounts returns per decision (D-80); 1.0, the default, optimises the final burned area.
    Serial collection remains the default for seeded trajectory compatibility.
    ``reward_reference`` (D-81) trains on hectares saved relative to a reference
    policy in the same scenario; it applies to training collection only, not selection.
    ``action_features`` (D-82) gives the parametric head features of each action's target cell.
    With ``vine_states > 0`` (D-85) up to that many decisions of every collected episode
    are branched: ``vine_actions`` actions are sampled from the policy there and each is
    followed to the end with common random numbers; the policy term then uses these
    branched samples and their leave-one-out advantages instead of Monte Carlo ones.
    ``vine_allocation="growth"`` (D-89) keeps the budget of ``vine_states`` per episode for the
    batch but gives each episode one branched decision and the rest in proportion to how much its
    fire grew (final minus initial burned area), so branching goes to fires a decision can change.
    ``vine_weighting="remaining"`` (D-88) draws the branched decisions of an episode with
    probability proportional to the simulated time left instead of uniformly.
    ``team`` and ``blind_team`` (``pandion.team_model``) give each aircraft its own network and hide the other aircraft.
    """
    _require_torch()
    if rollout_envs < 1 or rollout_workers < 0:
        raise ValueError("rollout_envs must be positive and rollout_workers nonnegative")
    if vine_states < 0 or (vine_states and vine_actions < 2):
        raise ValueError("vine_states must be nonnegative and vine_actions at least 2")
    if vine_allocation not in ("uniform", "growth"):
        raise ValueError("vine_allocation must be uniform or growth")
    if vine_weighting not in ("uniform", "remaining"):
        raise ValueError("vine_weighting must be uniform or remaining")
    if vine_states and (rollout_envs != 1 or gamma != 1.0 or input_mode not in ("image", "cells")):
        raise ValueError("vine sampling needs serial or worker collection (rollout_envs 1), gamma 1 "
                         "and image or cells inputs")
    if keep_last_evaluations < 0 or (keep_last_evaluations and not (eval_every > 0 and selection_scenarios and checkpoint_path)):
        raise ValueError("keep_last_evaluations must be nonnegative and needs periodic evaluation and checkpoint_path")
    if episodes_per_update < 1 or updates < 0:
        raise ValueError("episodes_per_update must be positive and updates nonnegative")
    if training_state is not None:
        from .training_state import capture_rng, restore_rng

        rng_device = torch.device(device or "cpu")
        # Keep the curves even for a caller without external report lists.
        history = [] if history is None else history
        update_diagnostics = [] if update_diagnostics is None else update_diagnostics
    input_options = {"input_mode": input_mode, "imagery_dir": imagery_dir, "include_ros": include_ros,
                     "include_thermal": include_thermal, "measured_intensity": measured_intensity,
                     "learned_speed": learned_speed, "learned_hold": learned_hold, "learned_burn": learned_burn}
    build_kwargs = {"action_mode": action_mode, "recurrent": recurrent, "slot_features": slot_features,
                    "drop_distances": tuple(drop_distances), "action_features": action_features,
                    **({"action_skip": True} if action_skip else {}), **({"team": team} if team != "one" else {}),
                    **({"blind_team": True} if blind_team else {}), **({"target_state": True} if target_state else {}),
                    **input_options}
    augmented: dict[tuple[str, int], dict[str, Any]] = {}
    model = build_policy_model(dev_scenarios[0], **build_kwargs).to(device)
    burning_frontier = action_mode == "frontier" and dev_scenarios[0].get("water_model", {}).get("burning_cells")
    if burning_frontier:
        model.training_frontier_truncated_decisions = 0
    for network in networks_of(model):
        if hasattr(network, "IMAGE_CHUNK"):
            network.IMAGE_CHUNK = image_checkpoint_chunk
    pool = None

    if resume_checkpoint is not None and (training_state is None or training_state.active is None):
        resume_path = Path(resume_checkpoint)  # not checkpoint_path: that one names where this run saves
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint file not found: {resume_path}")
        missing, unexpected = model.load_state_dict(torch.load(resume_path, weights_only=True, map_location=device),
                                                    strict=False)
        if unexpected or any(not k.startswith("target_skip.") for k in missing):
            raise RuntimeError(f"resume checkpoint does not match the model: missing {missing}, unexpected {unexpected}")
        # A zero-initialised linear path (D-101) may be added to a resumed model; nothing else may differ.
        print(f"Resumed model weights from {resume_checkpoint}" + (" (new: " + ", ".join(missing) + ")" if missing else ""))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []

    partial_path = Path(f"{checkpoint_path}.partial") if checkpoint_path and checkpoint_every > 0 else None
    best_state: dict[str, Any] | None = None
    best_score = float("inf")
    pending_selection: tuple[int, dict[str, Any]] | None = None
    kept_updates = last_evaluation_updates(updates, eval_every, keep_last_evaluations)
    last_weights: dict[int, dict[str, Any]] = {}  # update: what its evaluation flew
    eval_kwargs = {"deterministic": True, "skip_forced": skip_forced, "drop_bonus_per_cell": drop_bonus_per_cell,
                   **input_options}

    def selection_tasks(weights: dict) -> list:
        arrays = {key: value.detach().cpu().numpy() for key, value in weights.items()}
        return [(build_kwargs, arrays, scenario, {**eval_kwargs, "inference_only": True}, 0)
                for scenario in selection_scenarios]

    def write_evaluation(update_number: int) -> None:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        _write_training_weights(last_weights[update_number], evaluation_checkpoint(checkpoint_path, update_number),
                                training_state)

    def record_selection(update_number: int, results: list[dict], weights: dict) -> None:
        nonlocal best_state, best_score
        if update_number in kept_updates:
            last_weights[update_number] = {k: v.detach().clone() for k, v in weights.items()}
            write_evaluation(update_number)
        score = sum(r["final_burned_ha"] for r in results) / len(results)
        improved = score < best_score
        if improved:
            best_score = score
            best_state = {k: v.detach().clone() for k, v in weights.items()}
            if checkpoint_path:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                _write_training_weights(best_state, Path(f"{checkpoint_path}.best"), training_state)
        selection_truncations = {}
        if burning_frontier:
            selection_truncations["frontier_truncated_decisions"] = sum(
                r["frontier_truncated_decisions"] for r in results)
        if history is not None:
            history.append({"update": update_number, "mean_final_burned_ha": round(score, 4), "best": improved,
                            **selection_truncations})
        suffix = (f" [frontier truncated decisions: {selection_truncations['frontier_truncated_decisions']}]"
                  if burning_frontier else "")
        print(f"  [Select @ {update_number}] mean burned {score:.2f} ha{' (best)' if improved else ''}{suffix}", flush=True)

    def select(update_number: int) -> None:
        weights = model.state_dict()
        if pool is not None:
            results = [metrics for _, metrics in pool.map(_rollout_task, selection_tasks(weights))]
        else:
            model.eval()
            try:
                if backend is not None:
                    _, results = rollout_geographic_batch(
                        model, selection_scenarios, device=device, rollout_envs=rollout_envs,
                        backend=backend, **eval_kwargs)
                else:
                    with torch.no_grad():
                        results = [rollout_geographic(model, scenario, device=device, **eval_kwargs)[1]
                                   for scenario in selection_scenarios]
            finally:
                model.train()
        record_selection(update_number, results, weights)

    def selection_snapshot(update_number: int) -> tuple[int, dict[str, Any]]:
        return update_number, {key: value.detach().to(device="cpu", copy=True)
                               for key, value in model.state_dict().items()}

    scaler = RewardScaler(gamma) if reward_scaling else None
    start_update = 0

    def save_state(update_number: int) -> None:
        training_state.save({
            "update": update_number, "weights": model.state_dict(), "optimizer": optimizer.state_dict(),
            "rng": capture_rng(rng_device), "reward_scaler": vars(scaler) if scaler is not None else None,
            "losses": losses, "history": history, "diagnostics": update_diagnostics,
            "best_weights": best_state, "best_score": best_score,
            "frontier_truncations": getattr(model, "training_frontier_truncated_decisions", 0),
            **({"selection_pending": True} if pending_selection is not None else {}),
            **({"last_weights": last_weights} if kept_updates else {}),
        })

    # Legacy defaults keep per-episode advantage normalization; the improved
    # update normalizes over the batch instead.
    batch_normalized = ppo_epochs > 1 or minibatches > 1 or gae_lambda is not None or reward_scaling
    from .geographic_rollouts import RolloutBackend, rollout_geographic_batch
    with ExitStack() as resources:
        if training_state is not None:
            resources.enter_context(training_state.protect_update())
            restored = training_state.active
            if restored is None:
                save_state(0)
            else:
                start_update = restored["update"]
                model.load_state_dict(restored["weights"])
                optimizer.load_state_dict(restored["optimizer"])
                if scaler is not None:
                    vars(scaler).update(restored["reward_scaler"])
                losses.extend(restored["losses"])
                history[:] = restored["history"]
                update_diagnostics[:] = restored["diagnostics"]
                best_state, best_score = restored["best_weights"], restored["best_score"]
                last_weights.update(restored.get("last_weights", {}))
                if restored.get("selection_pending"):
                    # The saved training weights are also the weights of this selection flight.
                    pending_selection = selection_snapshot(start_update)
                if burning_frontier:
                    model.training_frontier_truncated_decisions = restored["frontier_truncations"]
                restore_rng(restored["rng"], rng_device)
                training_state.active = None
                del restored
                save_state(start_update)
                if checkpoint_path and best_state is not None:
                    _write_training_weights(best_state, Path(f"{checkpoint_path}.best"), training_state)
                for kept in last_weights:
                    write_evaluation(kept)
                if partial_path is not None and start_update and start_update % checkpoint_every == 0:
                    _write_training_weights(model.state_dict(), partial_path, training_state)
        backend = None
        if start_update < updates and rollout_envs > 1:
            backend = resources.enter_context(RolloutBackend(
                action_mode=action_mode, input_options={**input_options, **getattr(model, "team_inputs", {})},
                workers=min(rollout_workers, rollout_envs, episodes_per_update),
                skip_forced=skip_forced, drop_bonus_per_cell=drop_bonus_per_cell,
                drop_distances=tuple(drop_distances),
                action_features=action_features and action_mode in TARGET_MODES,
                reward_reference=reward_reference))
        elif start_update < updates and rollout_workers > 1:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            pool = resources.enter_context(ProcessPoolExecutor(
                rollout_workers, mp_context=multiprocessing.get_context("spawn")))

        def draw_scenarios() -> list[dict]:
            """The fires of an update, turned or mirrored with ``augment``."""
            if scenario_weights:  # D-103: oversample some training fires; unlisted ones weigh 1
                chosen = random.choices(dev_scenarios, k=episodes_per_update, weights=[
                    float(scenario_weights.get(sc["scenario_id"], 1.0)) for sc in dev_scenarios])
            else:
                chosen = [random.choice(dev_scenarios) for _ in range(episodes_per_update)]
            if augment:
                from .augmentation import NUM_TRANSFORMS, augment_scenario
                keys = [(sc["scenario_id"], random.randrange(NUM_TRANSFORMS)) for sc in chosen]
                # Only the last draw is kept: the next update asks again for the fires it looked ahead to.
                drawn: dict[tuple[str, int], dict[str, Any]] = {}
                for sc, key in zip(chosen, keys):
                    if key not in drawn:
                        drawn[key] = augmented[key] if key in augmented else augment_scenario(sc, key[1])
                augmented.clear()
                augmented.update(drawn)
                chosen = [augmented[key] for key in keys]
            return chosen

        ahead: dict[int, Any] = {}  # id of a scenario object: what the workers prepared for its episode
        for update_idx in range(start_update, updates):
            started = time.monotonic()
            batch_records, batch_metrics = [], []
            rollout_kwargs = {"gae_lambda": gae_lambda, "normalize_advantages": not batch_normalized, "gamma": gamma,
                              "skip_forced": skip_forced, "drop_bonus_per_cell": drop_bonus_per_cell,
                              "reward_reference": reward_reference, **input_options}
            chosen = draw_scenarios()
            vine_kwargs = {"branch_actions": vine_actions, "skip_forced": skip_forced,
                           "drop_bonus_per_cell": drop_bonus_per_cell, "reward_reference": reward_reference,
                           **input_options}

            def vine_job(records: list[dict], scenario: dict, states: int) -> tuple:
                """Actions of the episode, decisions to branch and seed; drawn in the order of the episodes."""
                times = None if vine_weighting == "uniform" else remaining_time_weights(
                    [r["time_s"] for r in records], scenario["fire"]["horizon_s"])
                return ([int(r["action"]) for r in records], choose_vine_decisions(len(records), states, random, times),
                        random.randrange(2 ** 31))

            branching: dict[int, Any] = {}  # episode: its branches, asked of the workers
            if backend is not None:
                batch_records, batch_metrics = rollout_geographic_batch(
                    model, chosen, device=device, rollout_envs=rollout_envs,
                    backend=backend, **rollout_kwargs)
            elif pool is not None:
                # Arrays travel to a worker as plain bytes; every tensor would open a shared file of its own.
                state_dict = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
                tasks = [(build_kwargs, state_dict, sc, rollout_kwargs, random.randrange(2**31))
                         for sc in chosen]
                if not vine_states:
                    for records, metrics in pool.map(_rollout_task, tasks):
                        batch_records.append(_to_device(records, device))
                        batch_metrics.append(metrics)
                else:
                    waiting: dict[int, tuple] = {}  # episode: (expected seconds, task)

                    def branch_longest() -> None:
                        index = max(waiting, key=lambda i: waiting[i][0])
                        branching[index] = pool.submit(_vine_task, waiting.pop(index)[1])

                    def wait_for_worker(index: int, records: list[dict], known: dict, states: int) -> None:
                        actions, picked, seed = vine_job(records, chosen[index], states)
                        steps = sum(len(records) - decision for decision in picked)
                        waiting[index] = (steps * known["seconds"] / max(len(records), 1),
                                          (build_kwargs, state_dict, chosen[index], actions, picked,
                                           {**vine_kwargs, "seed": seed}, known))

                    all_known = []
                    for index, collected in enumerate([
                            pool.submit(_collect_task, (*task, ahead[id(task[2])].result() if id(task[2]) in ahead else None))
                            for task in tasks]):
                        packed, metrics, known = collected.result()
                        records = _unpack_records(packed)
                        if vine_allocation == "uniform":
                            wait_for_worker(index, records, known, vine_states)
                            if len(tasks) - index <= rollout_workers:  # no episode left to start: this worker is free
                                branch_longest()
                        else:
                            all_known.append(known)
                        batch_records.append(_unpack_records(packed, device))
                        batch_metrics.append(metrics)
                    if vine_allocation == "growth":
                        growth = [m["final_burned_ha"] - m["initial_burned_ha"] for m in batch_metrics]
                        for index, states in enumerate(allocate_vine_states([len(r) for r in batch_records], growth, vine_states)):
                            wait_for_worker(index, batch_records[index], all_known[index], states)
                    while waiting:
                        branch_longest()
            else:
                for scenario in chosen:
                    records, metrics = rollout_geographic(model, scenario, device=device, deterministic=False,
                                                          **rollout_kwargs)
                    batch_records.append(records)
                    batch_metrics.append(metrics)
            if device is not None and str(device).startswith("mps"):
                torch.mps.synchronize()
            elif device is not None and str(device).startswith("cuda"):
                torch.cuda.synchronize(device)
            rollout_seconds = time.monotonic() - started
            if scaler is not None:
                for records in batch_records:
                    scaler.update([r["reward"] for r in records])
                for records in batch_records:
                    returns, advantages = returns_and_advantages(
                        [r["reward"] * scaler.scale for r in records], [r["value"] for r in records], gamma,
                        gae_lambda=gae_lambda, normalize=False)
                    returns, advantages = returns.to(device), advantages.to(device)
                    for record, ret, adv in zip(records, returns, advantages):
                        record["return"] = ret
                        record["advantage"] = adv
            vine_seconds = 0.0
            if vine_states:
                vine_started = time.monotonic()
                if branching:
                    branches = [branching[index].result() for index in range(len(batch_records))]
                else:
                    if vine_allocation == "growth":
                        growth = [m["final_burned_ha"] - m["initial_burned_ha"] for m in batch_metrics]
                        per_episode = allocate_vine_states([len(r) for r in batch_records], growth, vine_states)
                    else:
                        per_episode = [vine_states] * len(batch_records)
                    jobs = [vine_job(records, scenario, states)
                            for scenario, records, states in zip(chosen, batch_records, per_episode)]
                    with torch.no_grad():
                        branches = [vine_episode(model, scenario, actions, picked, seed=seed, device=device, **vine_kwargs)
                                    for scenario, (actions, picked, seed) in zip(chosen, jobs)]
                for records, episode_branches in zip(batch_records, branches):
                    attach_vine_samples(records, episode_branches, device)
                vine_seconds = time.monotonic() - vine_started
            progress = update_idx / max(updates - 1, 1)
            current_entropy = (entropy_coef if entropy_coef_final is None
                               else entropy_coef + (entropy_coef_final - entropy_coef) * progress)
            if pool is not None and vine_states and update_idx + 1 < updates:
                # The next fires are known by looking ahead in the random numbers, which are then put back.
                before = random.getstate()
                following = {id(sc): sc for sc in draw_scenarios()}
                random.setstate(before)
                ahead = {key: pool.submit(_prepare_task, (sc, reward_reference, input_options.get("learned_speed")))
                         for key, sc in following.items()}
            selection_jobs = []
            if pending_selection is not None:
                selection_jobs = [pool.submit(_rollout_task, task)
                                  for task in selection_tasks(pending_selection[1])]
            diagnostics: dict[str, Any] = {}
            loss = ppo_update_geographic(model, optimizer, batch_records, epochs=ppo_epochs,
                                         minibatches=minibatches, normalize_advantages=batch_normalized,
                                         target_kl=target_kl, entropy_coef=current_entropy, diagnostics=diagnostics,
                                         validate_finite=training_state is not None)
            losses.append(loss)
            if update_diagnostics is not None:
                update_diagnostics.append(diagnostics)
            elapsed = time.monotonic() - started
            suffix = ""
            if burning_frontier:
                truncated = sum(m["frontier_truncated_decisions"] for m in batch_metrics)
                model.training_frontier_truncated_decisions += truncated
                suffix = f" [frontier truncated decisions: {truncated}]"
            kl = diagnostics["approx_kl"]
            kl_text = f"{kl:.6g}" if kl is not None else "n/a"
            print(f"  [Update {update_idx + 1:2d}/{updates}] PPO Loss: {loss:9.4f} "
                  f"[KL {kl_text}, samples {diagnostics['kl_samples']}, "
                  f"epochs {diagnostics['epochs_run']}, stopped early {diagnostics['stopped_early']}] "
                  f"(episodes: {len(batch_records)}, {elapsed:.1f} s) "
                  f"[rollout {rollout_seconds:.2f} s; "
                  f"{f'vine {vine_seconds:.2f} s; ' if vine_states else ''}"
                  f"update {elapsed - rollout_seconds - vine_seconds:.2f} s]{suffix}",
                  flush=True)
            update_number = update_idx + 1
            if pending_selection is not None:
                selected_update, selected_weights = pending_selection
                record_selection(selected_update, [job.result()[1] for job in selection_jobs], selected_weights)
                pending_selection = None
            if partial_path is not None and update_number % checkpoint_every == 0:
                partial_path.parent.mkdir(parents=True, exist_ok=True)
                _write_training_weights(model.state_dict(), partial_path, training_state)
            if eval_every > 0 and selection_scenarios and (update_number % eval_every == 0 or update_number == updates):
                if async_selection and pool is not None and update_number < updates:
                    pending_selection = selection_snapshot(update_number)
                else:
                    select(update_number)
            if training_state is not None and (update_number % training_state.every == 0 or update_number == updates):
                save_state(update_number)

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, losses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run a fast 1-update smoke check")
    parser.add_argument("--train", action="store_true", help="Train PPO on development scenarios")
    parser.add_argument("--select", action="store_true", help="Train candidates and select on validation")
    parser.add_argument("--eval", action="store_true", help="Evaluate checkpoint against baselines")
    parser.add_argument("--split", choices=("development", "validation", "reserved"), default="development")
    parser.add_argument("--scenarios-dir", type=Path, default=Path("runs/geographic-family-real-v2"))
    parser.add_argument("--synthetic", action="store_true", help="load an explicitly generated synthetic family")
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--episodes-per-update", type=int, default=1)
    parser.add_argument("--rollout-envs", type=int, default=1,
                        help="active episodes per policy inference batch (default: serial)")
    parser.add_argument("--candidates", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42, help="Seed Python and PyTorch before training")
    parser.add_argument("--feedforward", action="store_true", help="Use feedforward instead of LSTM")
    parser.add_argument("--input-mode", choices=INPUT_MODES, default="legacy",
                        help="legacy rasters, D-49 image inputs (needs --imagery-dir), or the no-image ablation 'cells'")
    parser.add_argument("--action-mode", choices=("tactical", "spatial", "parametric", "frontier"), default="tactical",
                        help="tactical macro-actions, one drop action per cell, or focus x aspect "
                             "parameterised actions (D-61); the latter two need image or cells inputs")
    parser.add_argument("--imagery-dir", type=Path, help="output directory of pandion.imagery_acquire")
    parser.add_argument("--ros", action="store_true", help="add the Rothermel ROS channel (image inputs)")
    parser.add_argument("--measured-intensity", action="store_true",
                        help="thermal band shows the brightness a camera reads on burning cells and the drop-need action "
                             "features are dropped (D-94); use without --ros to keep the formula out")
    parser.add_argument("--action-skip", action="store_true",
                        help="add a zero-initialised linear path from the action features to the target logit (D-101)")
    parser.add_argument("--learned-burn", type=Path, default=None,
                        help="npz of pandion.learned_burn: adds a per-cell channel with the learned probability that each cell "
                             "burns by the end (D-100); needs --measured-intensity")
    parser.add_argument("--learned-hold", type=Path, default=None,
                        help="npz of pandion.learned_hold: adds to each target feature the predicted risk of burning with "
                             "the water it has and with one more drop (D-98); needs --measured-intensity")
    parser.add_argument("--learned-speed", type=Path, default=None,
                        help="npz of pandion.learned_spread: adds its head speed as a per-cell channel (D-92); excludes --ros")
    parser.add_argument("--thermal", action="store_true",
                        help="add a simulated thermal band as a 4th image channel (image inputs, D-58)")
    parser.add_argument("--eval-scenarios", type=int, default=None, help="Limit number of validation scenarios to evaluate")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--training-report", type=Path, help="Load evaluation architecture and verified weights binding from this report")
    parser.add_argument("--resume", type=Path, help="Path to checkpoint to resume weights from")
    # Without a default, so that an evaluation knows which ones were asked for.
    parser.add_argument("--fleet-size", type=int, default=argparse.SUPPRESS,
                        help="number of identical aircraft (D-62; default: 1); extra aircraft start at the water source")
    parser.add_argument("--team", choices=TEAMS, default=argparse.SUPPRESS,
                        help="one network flies every aircraft (default), or each aircraft has a network of its own; "
                             "separate needs --fleet-size of two or more")
    parser.add_argument("--blind-team", action="store_true", default=argparse.SUPPRESS,
                        help="the inputs do not show the other aircraft; the simulator still refuses a drop that overlaps "
                             "the one another aircraft is flying to; with --team one it also needs --feedforward")
    parser.add_argument("--water-on-burning", action="store_true", help="enable direct drops on burning cells")
    parser.add_argument("--drop-cap", type=parse_drop_cap, default=argparse.SUPPRESS, metavar="N|none",
                        help="override stacked drops per cell; none allows unlimited drops")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda", "auto"), default="cpu",
                        help="torch device; auto picks cuda, then Apple mps, then cpu")
    parser.add_argument("--ppo-epochs", type=int, default=1, help="passes over each batch of rollouts")
    parser.add_argument("--minibatches", type=int, default=1, help="episode groups per epoch")
    parser.add_argument("--gae-lambda", type=float, help="GAE lambda (default: Monte Carlo returns)")
    parser.add_argument("--reward-scaling", action="store_true",
                        help="divide rewards by the running std of discounted returns")
    parser.add_argument("--target-kl", type=float, help="stop epochs when approx KL exceeds 1.5x this")
    parser.add_argument("--entropy-coef", type=float, default=0.01, help="entropy bonus coefficient")
    parser.add_argument("--drop-bonus", type=float, default=0.25,
                        help="training reward per newly treated cell (0 = burned-area change only)")
    parser.add_argument("--image-checkpoint-chunk", type=int,
                        help="checkpoint the image encoder in chunks of N frames to save memory (slower)")
    parser.add_argument("--eval-every", type=int, default=0,
                        help="with --select: evaluate on the selection scenarios every N updates and keep the "
                             "best weights (D-66)")
    parser.add_argument("--keep-last-evaluations", type=int, default=0, metavar="K",
                        help="with --select and --eval-every: also keep the weights of the last K evaluations, the final "
                             "one included, in <checkpoint>.update<N>")
    parser.add_argument("--selection-reference", action="store_true",
                        help="report finish_limited_heuristic on the same explicit selection cases")
    parser.add_argument("--async-selection", action="store_true",
                        help="fly periodic selection on CPU workers during the next learner update")
    parser.add_argument("--selection-reference-cache", type=Path,
                        help="share a hashed selection reference cache across runs of the same family")
    parser.add_argument("--augment", action="store_true",
                        help="train on random rotations/mirrors of each scenario (D-65)")
    parser.add_argument("--drop-distances", type=int, nargs="+", default=[0],
                        help="parametric drops may aim these many cells beyond the front (D-79); default 0 only")
    parser.add_argument("--slot-features", action="store_true",
                        help="parametric head also sees each focus slot's raw input averages and area (D-65)")
    parser.add_argument("--holdout-activation",
                        help="leave this development incident out of training; after selection on the validation "
                             "split, report the selected policy and the baselines on it (clean holdout, D-68)")
    parser.add_argument("--rollout-workers", type=int, default=1,
                        help="CPU workers; with --rollout-envs > 1 they own environments with central device inference")
    parser.add_argument("--skip-forced", action="store_true",
                        help="do not query or train on single-action steps (D-64); applies to evaluation too")
    parser.add_argument("--gamma", type=float, default=1.0,
                        help="discount per decision (D-80); 1.0 optimises the final burned area")
    parser.add_argument("--reward-reference", choices=REWARD_REFERENCES, default=None,
                        help="train on hectares saved relative to this policy in the same scenario (D-81)")
    parser.add_argument("--selection-activations", nargs="+", metavar="ACTIVATION",
                        help="with --select: leave these development incidents out of training and choose the "
                             "weights on them instead of on the validation split (D-84)")
    parser.add_argument("--exclude-activations", nargs="+", metavar="ACTIVATION",
                        help="leave these development incidents out of training without flying them (D-126)")
    parser.add_argument("--action-features", action="store_true",
                        help="parametric head also sees features of each action's target cell (D-82)")
    parser.add_argument("--target-state", action="store_true",
                        help="add to each drop action what the finishing rules read about the cell that gets the water")
    parser.add_argument("--vine-states", type=int, default=0,
                        help="branch this many decisions of each training episode and train the policy on "
                             "branched advantages with common random numbers (D-85); 0 = Monte Carlo/GAE")
    parser.add_argument("--vine-actions", type=int, default=4,
                        help="actions sampled from the policy at each branched decision (D-85)")
    parser.add_argument("--vine-allocation", choices=("uniform", "growth"), default="uniform",
                        help="uniform: --vine-states decisions in every episode (D-85); growth: same budget per "
                             "batch, one per episode and the rest by how much each episode's fire grew (D-89)")
    parser.add_argument("--vine-weighting", choices=("uniform", "remaining"), default="uniform",
                        help="how branched decisions are chosen: uniformly, or with probability "
                             "proportional to the simulated time left in the episode (D-88)")
    parser.add_argument("--scenario-weights", type=Path,
                        help="JSON {scenario_id: weight}: training fires are drawn with these weights, "
                             "unlisted ones weigh 1 (D-103)")
    parser.add_argument("--entropy-coef-final", type=float,
                        help="decay the entropy bonus linearly to this value over the updates")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="also save weights to <checkpoint>.partial every N updates")
    parser.add_argument("--state", type=Path, help="atomically save full training state to PATH")
    parser.add_argument("--state-every", type=int, metavar="N",
                        help="save the training state every N updates (default: 1)")
    parser.add_argument("--continue-state", action="store_true", help="continue from --state if it exists")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    team_defaults = {"fleet_size": 1, "team": "one", "blind_team": False}
    team_asked = {name: getattr(args, name) for name in team_defaults if hasattr(args, name)}
    vars(args).update({**team_defaults, **team_asked})
    trains = args.train or args.select or args.smoke or not args.eval
    if args.selection_reference and (not args.select or not args.selection_activations):
        parser.error("--selection-reference requires --select and explicit --selection-activations")
    if args.selection_reference_cache is not None and not args.selection_reference:
        parser.error("--selection-reference-cache requires --selection-reference")
    if args.async_selection and (not args.select or args.rollout_workers < 2 or args.rollout_envs != 1):
        parser.error("--async-selection requires --select and at least two CPU rollout workers")
    if args.keep_last_evaluations < 0 or (args.keep_last_evaluations
                                          and not (args.select and args.eval_every > 0 and args.checkpoint)):
        parser.error("--keep-last-evaluations needs a nonnegative K, --select, --eval-every and --checkpoint")
    if trains and args.target_state and not (args.action_features and args.action_mode in TARGET_MODES
                                             and args.input_mode != "legacy"):
        parser.error(TARGET_STATE_NEEDS)
    if args.rollout_envs < 1 or args.rollout_workers < 0:
        parser.error("--rollout-envs must be positive and --rollout-workers nonnegative")
    try:
        if trains or not args.training_report:  # otherwise the report has the last word, below
            check_team(args.team, args.blind_team, fleet_size=args.fleet_size, input_mode=args.input_mode,
                       action_mode=args.action_mode, recurrent=not args.feedforward)
    except ValueError as exc:
        parser.error(str(exc))
    if args.state is None and (args.continue_state or args.state_every is not None):
        parser.error("--continue-state and --state-every require --state")
    if args.state_every is not None and args.state_every < 1:
        parser.error("--state-every must be positive")
    inputs = [args.training_report, args.resume, args.scenario_weights, args.learned_speed, args.learned_hold, args.learned_burn]
    weights = []
    if args.checkpoint is not None:
        candidates = [candidate_checkpoint(args.checkpoint, args.seed + i, args.candidates) for i in range(args.candidates)] if args.select else []
        weights = [Path(f"{path}{suffix}") for path in (args.checkpoint, *candidates) for suffix in ("", ".partial", ".best", ".artifact.json")]
        weights += [evaluation_checkpoint(path, u) for path in candidates
                    for u in last_evaluation_updates(args.updates, args.eval_every, args.keep_last_evaluations)]
    try:
        read = []
        if args.output is not None or trains and weights or args.state is not None:
            from .imagery_acquire import imagery_inputs

            trained = read_json_object(args.training_report) if args.eval and args.training_report else {}
            read = [*scenario_inputs(args.scenarios_dir, "development", args.split if args.eval else "validation"),
                    *(trained.get(key) for key in ("learned_speed", "learned_hold", "learned_burn")),
                    *imagery_inputs(args.imagery_dir or trained.get("imagery_dir"))]
        if trains:  # training writes the weights; among what it reads, only those it resumes from may be replaced
            for path in weights:
                protect_inputs(path, *(source for source in inputs if source is not args.resume), *read)
        protect_inputs(args.state, args.output, *inputs, *weights, *read)
        protect_inputs(args.output, *inputs, *weights, *read)
        protect_inputs(args.selection_reference_cache, args.output, args.state, *inputs, *weights, *read)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.state is not None:
        import numpy as np

        if args.eval or sum((args.smoke, args.train, args.select)) > 1:
            parser.error("--state needs a single training mode")

    _require_torch()
    device = torch.device(resolve_device(args.device))
    recurrent = not args.feedforward
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    water_model = {}
    if args.water_on_burning:
        water_model["burning_cells"] = True
    if hasattr(args, "drop_cap"):
        water_model["max_stacked_drops"] = args.drop_cap

    def load_split(split: str, fleet_size: int, overrides: dict) -> list[dict]:
        scenarios = load_geographic_split(split, args.scenarios_dir, synthetic=args.synthetic)
        return with_water_model(with_fleet(scenarios, fleet_size), overrides)

    dev_scenarios = load_split("development", args.fleet_size, water_model)
    input_options = {"input_mode": args.input_mode, "imagery_dir": args.imagery_dir, "include_ros": args.ros,
                     "include_thermal": args.thermal, "measured_intensity": args.measured_intensity,
                     "learned_speed": args.learned_speed, "learned_hold": args.learned_hold, "learned_burn": args.learned_burn}
    optional_inputs = {**({"team": args.team} if args.team != "one" else {}), **({"blind_team": True} if args.blind_team else {}),
                       **({"target_state": True} if args.target_state else {})}
    model_options = {"action_mode": args.action_mode, "slot_features": args.slot_features,
                     "drop_distances": tuple(args.drop_distances), "action_features": args.action_features,
                     **({"action_skip": True} if args.action_skip else {}), **optional_inputs, **input_options}
    holdout_scenarios = []
    if args.holdout_activation:
        dev_scenarios, holdout_scenarios = partition_holdout(dev_scenarios, args.holdout_activation)
    selection_scenarios: list[dict[str, Any]] = []
    for activation in args.selection_activations or []:
        # D-84: selection incidents are development incidents used neither for training nor as the holdout.
        dev_scenarios, chosen = partition_holdout(dev_scenarios, activation)
        selection_scenarios += chosen
    for activation in args.exclude_activations or []:
        # An incident already held out or used for selection is an error, not a silent no-op.
        dev_scenarios, _ = partition_holdout(dev_scenarios, activation)
    rollout_options = {**input_options, "skip_forced": args.skip_forced}
    ppo_options = {"ppo_epochs": args.ppo_epochs, "minibatches": args.minibatches, "gae_lambda": args.gae_lambda,
                   "reward_scaling": args.reward_scaling, "target_kl": args.target_kl,
                   "entropy_coef": args.entropy_coef, "entropy_coef_final": args.entropy_coef_final,
                   "skip_forced": args.skip_forced, "drop_bonus_per_cell": args.drop_bonus,
                   "rollout_workers": args.rollout_workers, "augment": args.augment,
                   "slot_features": args.slot_features, "eval_every": args.eval_every,
                   "image_checkpoint_chunk": args.image_checkpoint_chunk, "gamma": args.gamma,
                   "reward_reference": args.reward_reference,
                   "vine_states": args.vine_states, "vine_actions": args.vine_actions,
                   "vine_allocation": args.vine_allocation, "vine_weighting": args.vine_weighting,
                   "scenario_weights": json.loads(args.scenario_weights.read_text()) if args.scenario_weights else None}
    train_options = {**model_options, **ppo_options,
                     "checkpoint_path": args.checkpoint, "checkpoint_every": args.checkpoint_every,
                     **({"async_selection": True} if args.async_selection else {}),
                     **({"keep_last_evaluations": args.keep_last_evaluations} if args.keep_last_evaluations else {}),
                     "rollout_envs": args.rollout_envs, "rollout_workers": args.rollout_workers}
    config_report = {"ppo": {"epochs": args.ppo_epochs, "minibatches": args.minibatches,
                             "gae_lambda": args.gae_lambda, "reward_scaling": args.reward_scaling,
                             "target_kl": args.target_kl, "entropy_coef": args.entropy_coef,
                             "entropy_coef_final": args.entropy_coef_final, "gamma": args.gamma,
                             "reward_reference": args.reward_reference,
                             "vine_states": args.vine_states, "vine_actions": args.vine_actions,
                             "vine_allocation": args.vine_allocation, "vine_weighting": args.vine_weighting,
                             "scenario_weights": str(args.scenario_weights) if args.scenario_weights else None}, "input_mode": args.input_mode, "action_mode": args.action_mode, "include_ros": args.ros, "include_thermal": args.thermal, "measured_intensity": args.measured_intensity, "learned_speed": str(args.learned_speed) if args.learned_speed else None, "learned_hold": str(args.learned_hold) if args.learned_hold else None, "learned_burn": str(args.learned_burn) if args.learned_burn else None, "fleet_size": args.fleet_size, "holdout_activation": args.holdout_activation,
                     "drop_distances": list(args.drop_distances), "action_features": args.action_features, "action_skip": args.action_skip,
                     "selection_activations": args.selection_activations, **optional_inputs,
                     **({"excluded_activations": args.exclude_activations} if args.exclude_activations else {}),
                     "imagery_dir": str(args.imagery_dir) if args.imagery_dir else None,
                     "collection": {"rollout_envs": args.rollout_envs, "rollout_workers": args.rollout_workers},
                     "slot_features": args.slot_features, "skip_forced": args.skip_forced,
                     "updates": args.updates, "episodes_per_update": args.episodes_per_update,
                     "training_settings": {"learning_rate": args.lr, "augment": args.augment,
                         "drop_bonus_per_cell": args.drop_bonus, "eval_every": args.eval_every,
                         **({"async_selection": True} if args.async_selection else {}),
                         "image_checkpoint_chunk": args.image_checkpoint_chunk,
                         "resume_checkpoint_sha256": hashlib.sha256(args.resume.read_bytes()).hexdigest() if args.resume else None}}
    if water_model:
        config_report["water_model"] = water_model
    burning_frontier = args.action_mode == "frontier" and water_model.get("burning_cells")
    if burning_frontier:
        config_report["frontier_ceiling"] = MAX_BURNING_FRONTIER

    def state_for(splits: dict) -> dict:
        if args.state is None:
            return {}
        from .training_state import TrainingState, training_identity

        np.random.seed(args.seed % 2**32)
        options = {k: v for k, v in vars(args).items() if k not in ("state", "continue_state")}
        if not args.async_selection:
            options.pop("async_selection")
        options.pop("selection_reference_cache")
        options["state_every"] = args.state_every or 1
        identity = training_identity(options, splits, device)
        return {"training_state": TrainingState(args.state, args.state_every or 1, identity, resume=args.continue_state)}

    def continuation_report(state_options: dict) -> dict:
        return state_options["training_state"].report() if state_options else {}

    if args.smoke or (not args.train and not args.select and not args.eval):
        print(f"Running Geographic PPO smoke test (recurrent={recurrent})...")
        smoke_scenarios = dev_scenarios[:2]
        state_options = state_for({"development": smoke_scenarios})
        update_diagnostics = []
        model, losses = train_geographic_ppo(
            smoke_scenarios,
            updates=1,
            episodes_per_update=1,
            lr=args.lr,
            recurrent=recurrent,
            device=device,
            resume_checkpoint=args.resume,
            update_diagnostics=update_diagnostics,
            **train_options, **state_options,
        )
        if args.checkpoint:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            _write_training_weights(model.state_dict(), args.checkpoint, state_options.get("training_state"))
            print(f"Saved trained checkpoint -> {args.checkpoint}")
        _, metrics = rollout_geographic(model, dev_scenarios[0], device=device, deterministic=True,
                                        **rollout_options)
        report = {
            "schema_version": SMOKE_SCHEMA_VERSION,
            "dataset": _dataset_report(args.scenarios_dir, {"development": smoke_scenarios}),
            "seed": args.seed,
            "recurrent": recurrent,
            **config_report, "device": str(device),
            "updates": 1, "episodes_per_update": 1,
            "loss": losses[0],
            "update_diagnostics": update_diagnostics,
            "evaluation_metrics": metrics,
            **continuation_report(state_options),
        }
        if burning_frontier:
            report["training_frontier_truncated_decisions"] = model.training_frontier_truncated_decisions
        rendered = json.dumps(report, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_report(report, args.output, args.checkpoint, bind_best=False)
            print(f"Wrote smoke artifact -> {args.output}")
        else:
            print(rendered)
        return

    if args.train:
        print(f"Training Geographic PPO (updates={args.updates}, episodes_per_update={args.episodes_per_update}, recurrent={recurrent})...")
        update_diagnostics = []
        state_options = state_for({"development": dev_scenarios})
        model, losses = train_geographic_ppo(
            dev_scenarios,
            updates=args.updates,
            episodes_per_update=args.episodes_per_update,
            lr=args.lr,
            recurrent=recurrent,
            device=device,
            resume_checkpoint=args.resume,
            update_diagnostics=update_diagnostics,
            **train_options, **state_options,
        )
        if args.checkpoint:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            _write_training_weights(model.state_dict(), args.checkpoint, state_options.get("training_state"))
            print(f"Saved trained checkpoint -> {args.checkpoint}")

        _, eval_m = rollout_geographic(model, dev_scenarios[0], device=device, deterministic=True,
                                        **rollout_options)
        report = {
            "schema_version": "nightjar-geographic-ppo-train-0.1",
            "dataset": _dataset_report(args.scenarios_dir, {"development": dev_scenarios}),
            "seed": args.seed,
            "recurrent": recurrent,
            **config_report, "device": str(device),
            "updates": args.updates,
            "final_loss": losses[-1] if losses else 0.0,
            "update_diagnostics": update_diagnostics,
            "evaluation": eval_m,
            **continuation_report(state_options),
        }
        if burning_frontier:
            report["training_frontier_truncated_decisions"] = model.training_frontier_truncated_decisions
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_report(report, args.output, args.checkpoint, bind_best=False)
            print(f"Wrote training report -> {args.output}")
        elif state_options:
            print(json.dumps(report, indent=2))
        return

    if args.select:
        selection_split = "selection" if selection_scenarios else "validation"
        val_scenarios = selection_scenarios or load_split("validation", args.fleet_size, water_model)
        if args.eval_scenarios is not None:
            val_scenarios = val_scenarios[:args.eval_scenarios]
        state_options = state_for({"development": dev_scenarios, selection_split: val_scenarios,
                                   **({"holdout": holdout_scenarios} if holdout_scenarios else {})})
        state = state_options.get("training_state")
        print(f"Training {args.candidates} candidates on {len(dev_scenarios)} development scenarios...")
        best_candidate = None
        best_mean_burned = float("inf")
        selected_seed = None
        selected_best: Path | None = None
        candidate_reports = []
        previous_weights = None
        if state is not None and state.completed_selection:
            previous = state.completed_selection
            best_mean_burned = previous["score"]
            selected_seed = previous["seed"]
            candidate_reports = previous["reports"]
            previous_weights = previous["weights"]
            if previous["has_best"] and args.checkpoint is not None:
                selected_best = Path(f"{candidate_checkpoint(args.checkpoint, selected_seed, args.candidates)}.best")

        for c_idx in range(state.candidate_index if state is not None else 0, args.candidates):
            c_seed = args.seed + c_idx
            random.seed(c_seed)
            torch.manual_seed(c_seed)
            if state is not None:
                np.random.seed(c_seed % 2**32)
                state.candidate_index = c_idx
            print(f"\n--- Candidate {c_idx + 1}/{args.candidates} (seed={c_seed}) ---")

            selection_history: list[dict[str, Any]] = []
            update_diagnostics = []
            candidate_path = candidate_checkpoint(args.checkpoint, c_seed, args.candidates)
            cand_model, c_losses = train_geographic_ppo(
                dev_scenarios,
                updates=args.updates,
                episodes_per_update=args.episodes_per_update,
                lr=args.lr,
                recurrent=recurrent,
                device=device,
                selection_scenarios=val_scenarios,
                history=selection_history,
                update_diagnostics=update_diagnostics,
                resume_checkpoint=args.resume,
                **{**train_options, "checkpoint_path": candidate_path}, **state_options,
            )

            # Evaluate candidate on validation scenarios
            val_results = evaluate_geographic_policy(cand_model, val_scenarios, device=device, **rollout_options)
            mean_burned = sum(r["final_burned_ha"] for r in val_results) / max(len(val_results), 1)
            total_drops = sum(r["drops_count"] for r in val_results)

            candidate_reports.append({
                "dataset": _dataset_report(args.scenarios_dir, {"development": dev_scenarios, selection_split: val_scenarios}),
                "candidate_index": c_idx,
                "seed": c_seed,
                "mean_burned_ha": round(mean_burned, 2),
                "total_drops": total_drops,
                "losses": c_losses,
                "update_diagnostics": update_diagnostics,
                "selection_history": selection_history,
            })
            if args.keep_last_evaluations:
                candidate_reports[-1]["last_evaluations"] = [
                    {"update": u, "checkpoint": path.name, "sha256": file_hash(path)}
                    for u in last_evaluation_updates(args.updates, args.eval_every, args.keep_last_evaluations)
                    for path in (evaluation_checkpoint(candidate_path, u),)]
            if burning_frontier:
                candidate_reports[-1]["training_frontier_truncated_decisions"] = cand_model.training_frontier_truncated_decisions
                candidate_reports[-1]["selection_frontier_truncated_decisions"] = sum(
                    result["frontier_truncated_decisions"] for result in val_results)

            print(f"Candidate {c_idx + 1} {selection_split} mean burned: {mean_burned:.2f} ha (total drops: {total_drops})")

            if mean_burned < best_mean_burned:
                best_mean_burned = mean_burned
                best_candidate = cand_model
                selected_seed = c_seed
                selected_best = Path(f"{candidate_path}.best") if candidate_path and selection_history else None
                previous_weights = None

            if state is not None and c_idx + 1 < args.candidates:
                state.completed_selection = {
                    "score": best_mean_burned, "seed": selected_seed, "reports": candidate_reports,
                    "weights": best_candidate.state_dict() if best_candidate is not None else previous_weights,
                    "has_best": selected_best is not None,
                }

        if best_candidate is None and previous_weights is not None:
            best_candidate = build_policy_model(dev_scenarios[0], recurrent=recurrent, **model_options).to(device)
            best_candidate.load_state_dict(previous_weights)
            if selected_best is not None:
                _write_training_weights(previous_weights, selected_best, state)

        if args.checkpoint and best_candidate is not None:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            _write_training_weights(best_candidate.state_dict(), args.checkpoint, state)
            print(f"\nSaved best candidate checkpoint -> {args.checkpoint}")
            if selected_best is not None:
                publish_best(selected_best, Path(f"{args.checkpoint}.best"))

        holdout_report = None
        if holdout_scenarios and best_candidate is not None:
            holdout_report = holdout_evaluation(best_candidate, holdout_scenarios, device=device, **rollout_options)
            print(f"Holdout {args.holdout_activation}: policy {holdout_report['policy_mean_ha']:.2f} ha | "
                  f"heuristic {holdout_report['baselines_mean_ha']['heuristic']:.2f} | "
                  f"containment {holdout_report['baselines_mean_ha']['containment_heuristic']:.2f} | "
                  f"hold-aware {holdout_report['baselines_mean_ha']['hold_aware_heuristic']:.2f} | "
                  f"no intervention {holdout_report['baselines_mean_ha']['no_intervention']:.2f}")

        report = {
            "schema_version": SELECTION_SCHEMA_VERSION,
            "holdout": holdout_report,
            "dataset": _dataset_report(args.scenarios_dir, {"development": dev_scenarios, selection_split: val_scenarios,
                                                            **({"holdout": holdout_scenarios} if holdout_scenarios else {})}),
            "seed": args.seed,
            "recurrent": recurrent,
            **config_report, "device": str(device),
            "candidates_count": args.candidates, "selected_seed": selected_seed,
            "best_mean_burned_ha": round(best_mean_burned, 2),
            "candidates": candidate_reports,
            **continuation_report(state_options),
        }
        if args.selection_reference:
            reference = _selection_reference(val_scenarios, args.selection_reference_cache)
            report["selection_reference"] = reference
            print(f"Selection {reference['policy']}: {reference['mean_burned_ha']:.2f} ha")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_report(report, args.output, args.checkpoint, bind_best=selected_best is not None)
            print(f"Wrote selection report -> {args.output}")
        elif state_options:
            print(json.dumps(report, indent=2))
        return

    if args.eval:
        if not args.checkpoint or not args.checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint file required for --eval: {args.checkpoint}")
        config = {**model_options, "recurrent": recurrent, "fleet_size": args.fleet_size,
                  "skip_forced": args.skip_forced, "water_model": water_model}
        if burning_frontier:
            config["frontier_ceiling"] = MAX_BURNING_FRONTIER
        artifact_info = None
        if args.training_report:
            from .policy_artifact import load_policy_artifact
            model, artifact_info = load_policy_artifact(args.checkpoint, args.training_report,
                load_geographic_split("development", args.scenarios_dir, synthetic=args.synthetic),
                imagery_dir=args.imagery_dir, device=str(device), skip_forced=True if args.skip_forced else None)
            config = model._pandion_inference
            configured_water = config.get("water_model", {})
            if any(key not in configured_water or configured_water[key] != value for key, value in water_model.items()):
                parser.error("water model flags conflict with the training report")
            for name, value in team_asked.items():
                if value != (trained_with := config.get(name) or team_defaults[name]):
                    parser.error(f"--{name.replace('_', '-')} {value} conflicts with the training report ({trained_with})")
            if args.target_state and not config.get("target_state"):
                parser.error("--target-state conflicts with the training report (trained without it)")
        target_scenarios = load_split(args.split, config["fleet_size"], config.get("water_model", {}))
        if args.eval_scenarios is not None:
            target_scenarios = target_scenarios[:args.eval_scenarios]
        if not args.training_report:
            model = build_policy_model(target_scenarios[0], recurrent=recurrent, **model_options).to(device)
            model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location=device))
            model.eval()

        input_mode = config["input_mode"]
        rollout_options = {
            "input_mode": input_mode,
            "imagery_dir": config["imagery_dir"] if input_mode == "image" else None,
            "include_ros": input_mode != "legacy" and config["include_ros"],
            "include_thermal": input_mode == "image" and config["include_thermal"],
            "measured_intensity": input_mode != "legacy" and config.get("measured_intensity", False),
            **{key: config.get(key) if input_mode != "legacy" else None
               for key in ("learned_speed", "learned_hold", "learned_burn")},
            "skip_forced": config["skip_forced"],
        }
        evaluation_config = {
            **{key: str(value) if isinstance(value, Path) else value for key, value in rollout_options.items()},
            "device": str(device), "recurrent": model.recurrent, "fleet_size": config["fleet_size"],
            "action_mode": getattr(model, "action_mode", "tactical"),
            "drop_distances": list(getattr(model, "drop_distances", (0,))),
            "slot_features": getattr(model, "slot_raw_features", False),
            "action_features": getattr(model, "action_feature_dim", 0) > 0,
            "action_skip": hasattr(networks_of(model)[0], "target_skip"),
        }
        if artifact_info is not None:
            evaluation_config["training_artifact"] = artifact_info
        for key in ("water_model", "frontier_ceiling", "team", "blind_team", "target_state"):
            if config.get(key):
                evaluation_config[key] = config[key]

        print(f"Evaluating {args.checkpoint} against baselines on split '{args.split}' ({len(target_scenarios)} scenarios)...")
        eval_reports = []
        for sc in target_scenarios:
            bm = run_geographic_benchmark(sc, random_seeds=(42, 43))
            _, rl_metrics = rollout_geographic(model, sc, device=device, deterministic=True, inference_only=True, **rollout_options)
            no_int_ha = bm["policies"]["no_intervention"]["final_burned_ha"]
            heur_ha = bm["policies"]["heuristic"]["final_burned_ha"]
            cont_ha = bm["policies"]["containment_heuristic"]["final_burned_ha"]
            hold_ha = bm["policies"]["hold_aware_heuristic"]["final_burned_ha"]
            rand_ha = bm["policies"]["random_valid_mean"]["final_burned_ha"]
            rl_ha = rl_metrics["final_burned_ha"]
            area_saved = round(no_int_ha - rl_ha, 2)
            eval_reports.append({
                "scenario_id": sc["scenario_id"],
                "no_intervention_ha": no_int_ha,
                "heuristic_ha": heur_ha,
                "containment_ha": cont_ha,
                "hold_aware_ha": hold_ha,
                "random_valid_ha": rand_ha,
                "ppo_rl_ha": rl_ha,
                "area_saved_ha": area_saved,
                "drops_count": rl_metrics["drops_count"],
                "flight_km": rl_metrics["flight_distance_km"],
                "rejected_orders": rl_metrics["rejected_orders"],
                **({"frontier_truncated_decisions": rl_metrics["frontier_truncated_decisions"]}
                   if "frontier_truncated_decisions" in rl_metrics else {}),
            })

        print("\n========================= Geographic Evaluation Summary =========================")
        print(f"{'Scenario':<28} {'No Interv':<12} {'Heuristic':<12} {'Contain':<12} {'PPO (RL)':<12} {'Saved (ha)':<10}")
        print("-" * 88)
        for r in eval_reports:
            print(f"{r['scenario_id']:<28} {r['no_intervention_ha']:<12.1f} {r['heuristic_ha']:<12.1f} {r['containment_ha']:<12.1f} {r['ppo_rl_ha']:<12.1f} {r['area_saved_ha']:<10.1f}")

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_report({"schema_version": EVAL_SCHEMA_VERSION, "seed": args.seed, **evaluation_config,
                          "dataset": _dataset_report(args.scenarios_dir, {args.split: target_scenarios}),
                          "reports": eval_reports}, args.output, args.checkpoint, attach_sidecar=False)
            print(f"Wrote evaluation report -> {args.output}")
        return



if __name__ == "__main__":
    main()
