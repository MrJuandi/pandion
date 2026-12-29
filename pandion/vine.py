"""Branched ("vine") advantage estimates for PPO (D-85).

A Monte Carlo return credits every decision of an episode with the outcome of
the whole episode, and in this environment the spread caused by the policy's
own later choices is larger than the effect of most single decisions. Vine
sampling (Schulman et al., 2015, "Trust Region Policy Optimization", section
5.2) instead branches the simulator at a few decisions of each collected
episode: several actions are sampled from the current policy at that state and
each is followed to the end of the episode by the same policy, with common
random numbers so that every branch draws the same sequence of random numbers
for its later choices. The difference between branch returns is then due to
the branched action and the simulator, not to sampling noise in the
continuation.

The simulator cannot be copied mid-episode, so each branch replays the prefix:
recorded decision actions in order, with single-action steps taken as forced
when ``skip_forced`` is set (exactly as in collection). The recurrent state
after a decision does not depend on the action taken there, so all branches
continue from the same state. Only the controller observation is used; the
branch returns are training targets, never policy inputs.
"""

from __future__ import annotations

import math
import os
import pickle
import random
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - torch is required by the callers
    torch = None


def choose_vine_decisions(num_decisions: int, states: int, rng: random.Random,
                          weights: list[float] | None = None) -> list[int]:
    """Indices of up to ``states`` decisions of an episode without replacement, sorted.

    Uniform when ``weights`` is None; otherwise each draw picks a remaining decision with
    probability proportional to its weight (Efraimidis-Spirakis keys), so decisions with
    zero weight are taken only when the positive ones run out.
    """
    if states <= 0 or num_decisions <= 0:
        return []
    count = min(states, num_decisions)
    if weights is None:
        return sorted(rng.sample(range(num_decisions), count))
    if len(weights) != num_decisions or any(w < 0 for w in weights):
        raise ValueError("weights must be nonnegative, one per decision")
    keys = [(rng.random() ** (1.0 / w) if w > 0 else -1.0 - rng.random(), i) for i, w in enumerate(weights)]
    return sorted(i for _, i in sorted(keys, reverse=True)[:count])


def remaining_time_weights(times_s: list[float], horizon_s: float) -> list[float]:
    """Weight of each decision: simulated time left until the horizon (D-88)."""
    return [max(float(horizon_s) - float(t), 0.0) for t in times_s]


def allocate_vine_states(decision_counts: list[int], weights: list[float], per_episode: int,
                         floor: int = 1) -> list[int]:
    """Branched decisions per episode for a batch, with the budget of ``per_episode`` per episode (D-89).

    Every episode gets ``floor`` (or all its decisions if fewer); the rest of the budget
    ``per_episode * len(decision_counts)`` goes to episodes in proportion to ``weights``
    (largest remainders), never above an episode's decision count. When no episode with
    room has a positive weight the rest is shared equally. The total is the budget unless
    the batch has fewer decisions than that.
    """
    if per_episode < 0 or floor < 0 or len(weights) != len(decision_counts):
        raise ValueError("per_episode and floor must be nonnegative, one weight per episode")
    counts = [max(int(c), 0) for c in decision_counts]
    alloc = [min(floor, c) for c in counts]
    left = per_episode * len(counts) - sum(alloc)
    while left > 0:
        room = [c - a for c, a in zip(counts, alloc)]
        open_ = [i for i, r in enumerate(room) if r > 0]
        if not open_:
            break
        w = {i: max(float(weights[i]), 0.0) for i in open_}
        if sum(w.values()) <= 0:
            w = {i: 1.0 for i in open_}
        total = sum(w.values())
        shares = {i: left * w[i] / total for i in open_}
        full = [i for i in open_ if shares[i] >= room[i]]
        if full:  # these take all their room; the others share what is left again
            add = {i: room[i] for i in full}
        else:
            add = {i: int(math.floor(shares[i])) for i in open_}
            by_remainder = sorted(open_, key=lambda i: (add[i] - shares[i], i))
            for i in by_remainder[:left - sum(add.values())]:
                add[i] += 1
        for i, a in add.items():
            alloc[i] += a
        left = per_episode * len(counts) - sum(alloc)
    return alloc


def leave_one_out_advantages(returns: list[float]) -> list[float]:
    """A_i = R_i - mean of the other branches' returns; zeros for a single branch."""
    count = len(returns)
    if count < 2:
        return [0.0] * count
    total = sum(returns)
    return [r - (total - r) / (count - 1) for r in returns]


def policy_advantages(actions: list[int], log_probs: list[float], returns: list[float]) -> list[float]:
    """A_i = R_i - what the policy itself expects among the distinct tested actions (D-170).

    With actions that the policy would not take in the set, the mean of the others is no longer what the policy
    gets there: an action worse than its own could still look good."""
    tested = {a: (math.exp(p), r) for a, p, r in zip(actions, log_probs, returns)}
    weight = sum(p for p, _ in tested.values())
    if weight <= 0:
        return leave_one_out_advantages(returns)
    expected = sum(p * r for p, r in tested.values()) / weight
    return [r - expected for r in returns]


def _sample_actions(log_probs: Any, valid: list[bool], own: int, even: int, seed: int) -> list[int]:
    """``own`` actions sampled from the policy and ``even`` drawn evenly from all the valid ones, with replacement."""
    generator = torch.Generator().manual_seed(seed)
    actions = torch.multinomial(log_probs.exp().cpu(), own, replacement=True, generator=generator).tolist()
    if even:
        choices = [a for a, ok in enumerate(valid) if ok]
        actions += [choices[i] for i in torch.randint(len(choices), (even,), generator=generator).tolist()]
    return actions


def _luck_seeds(seed: int, decision: int, lucks: int) -> list[int]:
    """Seeds of the later random choices, one per time that each order is followed to the end."""
    return [_mix(int(seed) + k * 2 ** 31, decision, 1) for k in range(lucks)]


def _mix(seed: int, decision: int, stream: int) -> int:
    """Deterministic generator seed (Python's hash of strings varies between processes)."""
    return (int(seed) * 1_000_003 + decision * 2 + stream) % (2 ** 63)


def _forward(model: Any, inputs: tuple, state: Any) -> tuple[Any, Any]:
    """Masked-free logits and next recurrent state (None for feedforward models)."""
    if getattr(model, "recurrent", False):
        logits, _, next_state = model.forward(*inputs, state=state)
        return logits, next_state
    logits, _ = model.forward(*inputs)
    return logits, None


def _new_env(scenario: dict, model: Any, options: dict) -> tuple[Any, dict, Any, Any]:
    from .geographic_ppo import make_input_tensorizer
    from .team_model import team_env
    action_mode = getattr(model, "action_mode", "tactical")
    drop_distances = getattr(model, "drop_distances", (0,))
    team_inputs = getattr(model, "team_inputs", {})
    env = team_env(team_inputs.get("blind_team", False))(
        scenario, drop_bonus_per_cell=options["drop_bonus_per_cell"],
                                action_mode=action_mode, drop_distances=drop_distances,
                                reward_reference=options.get("reward_reference"), share_observations=True)
    observation = env.reset(seed=scenario.get("seed"), _branch_return_only=options.get("_branch_return_only", False))
    tensorizer = make_input_tensorizer(scenario, input_mode=options.get("input_mode", "legacy"),
                                       imagery_dir=options.get("imagery_dir"),
                                       include_ros=options.get("include_ros", False),
                                       include_thermal=options.get("include_thermal", False),
                                       measured_intensity=options.get("measured_intensity", False),
                                       learned_speed=options.get("learned_speed"), learned_hold=options.get("learned_hold"), learned_burn=options.get("learned_burn"),
                                       focus_slots=action_mode in ("parametric", "frontier"),
                                       frontier=action_mode == "frontier",
                                       action_features=getattr(model, "action_feature_dim", 0) > 0,
                                       drop_distances=drop_distances, **team_inputs)
    return env, observation, env.action_mapper(), tensorizer


def _valid_actions(mapper: Any, observation: dict, skip_forced: bool) -> tuple[list[bool], int | None]:
    """The action mask and, with ``skip_forced``, the action when it is the only one."""
    valid = mapper.compute_mask(observation)
    return valid, valid.index(True) if skip_forced and sum(valid) == 1 else None


def _mask_tensor(valid: list[bool], device: Any) -> Any:
    return torch.tensor(valid, dtype=torch.bool, device=device).unsqueeze(0)


def vine_episode(
    model: Any,
    scenario: dict,
    decision_actions: list[int],
    chosen: list[int],
    *,
    branch_actions: int,
    seed: int,
    skip_forced: bool,
    drop_bonus_per_cell: float,
    reward_reference: str | None = None,
    device: Any = None,
    snapshot: bool = False,
    trail: list | None = None,
    advantages_only: bool = False,
    even_actions: int = 0,
    lucks: int = 1,
    **input_options: Any,
) -> list[dict[str, Any]]:
    """Branch one collected episode at the decisions ``chosen`` (indices into ``decision_actions``).

    Returns one entry per chosen decision: ``{"decision", "actions", "log_probs", "returns"}``
    with ``branch_actions`` actions sampled with replacement from the policy at that
    decision, their log-probabilities, and each branch's summed reward from that
    decision to the end of the episode (gamma 1). Identical actions share one
    simulation, since a branch is deterministic given its action and random numbers.

    ``even_actions`` adds that many actions drawn evenly from all the valid ones, which the policy may never take;
    ``lucks`` follows every action that many times with other random numbers and returns the mean (D-170).

    With ``snapshot`` the episode is replayed once and every branch runs in a forked copy
    of the process at its decision, instead of rebuilding and replaying the simulator per
    branch (D-90). The results are identical; it needs ``os.fork`` and a CPU-only process
    (rollout workers), since a forked child must not use the GPU. ``trail`` holds the probabilities, their logarithms and
    the next recurrent state of every decision, kept while the episode was collected with the same weights on the
    same kind of process: the replay then only moves the simulator and does not ask the network again.

    With ``advantages_only`` a forked decision whose sampled actions are all the same is not flown and its returns are
    0: they are equal, so its leave-one-out advantages are 0 whatever they are. Only where rewards are whole hectares,
    whose differences have no rounding.

    A forked branch stops once the fire can reach no new cell with the water it has, and a forked decision where that
    already holds is not flown: its returns are the exact reward left. Without ``snapshot`` every branch is flown to
    the end.
    """
    if torch is None:  # pragma: no cover
        raise ImportError("vine sampling requires PyTorch")
    if not chosen:
        return []
    options = {"drop_bonus_per_cell": drop_bonus_per_cell, "reward_reference": reward_reference, **input_options}
    if snapshot:
        return _vine_episode_forked(model, scenario, decision_actions, chosen, branch_actions, seed,
                                    skip_forced, options, device, trail,
                                    advantages_only and drop_bonus_per_cell == 0 and _whole_hectares(scenario),
                                    even_actions, lucks)

    # Pass 1: replay the episode up to the last chosen decision to get the policy and
    # recurrent state at each chosen decision.
    env, observation, mapper, tensorizer = _new_env(scenario, model, options)
    targets: dict[int, dict[str, Any]] = {}
    state, decision, last = None, 0, max(chosen)
    with torch.no_grad():
        while decision <= last:
            valid, forced = _valid_actions(mapper, observation, skip_forced)
            if forced is not None:
                observation, _, done, _ = env.step_discrete(forced)
                if done:
                    raise RuntimeError("episode ended before a recorded decision; replay diverged")
                continue
            inputs = tuple(tensorizer.to_torch(observation, device=device))
            mask = _mask_tensor(valid, device)
            logits, next_state = _forward(model, inputs, state)
            if decision in chosen:
                log_probs = torch.log_softmax(model._masked(logits, mask), dim=-1)[0]
                sampled = _sample_actions(log_probs, valid, branch_actions, even_actions, _mix(seed, decision, 0))
                targets[decision] = {"actions": sampled, "log_probs": [float(log_probs[a]) for a in sampled],
                                     "next_state": next_state}
            if decision == last:
                break
            observation, _, done, _ = env.step_discrete(decision_actions[decision])
            if done:
                raise RuntimeError("episode ended before a recorded decision; replay diverged")
            state, decision = next_state, decision + 1

    # Pass 2: one simulation per distinct action, with common random numbers.
    results = []
    for decision in chosen:
        target = targets[decision]
        returns_by_action = {a: sum(_branch_return(model, scenario, decision_actions[:decision], a,
                                                   target["next_state"], luck, skip_forced, options, device)
                                    for luck in _luck_seeds(seed, decision, lucks)) / lucks
                             for a in dict.fromkeys(target["actions"])}
        results.append({"decision": decision, "actions": target["actions"], "log_probs": target["log_probs"],
                        "returns": [returns_by_action[a] for a in target["actions"]]})
    return results


def _whole_hectares(scenario: dict) -> bool:
    return (float(scenario["grid"]["cell_size_m"]) ** 2 / 10000.0).is_integer()


def _vine_episode_forked(model: Any, scenario: dict, decision_actions: list[int], chosen: list[int],
                         branch_actions: int, seed: int, skip_forced: bool, options: dict,
                         device: Any, trail: list | None = None, skip_certain: bool = False,
                         even_actions: int = 0, lucks: int = 1) -> list[dict[str, Any]]:
    """``vine_episode`` with one replay: each branch is a forked child of the replaying process."""
    if not hasattr(os, "fork"):
        raise RuntimeError("snapshot branching needs os.fork")
    env, observation, mapper, tensorizer = _new_env(scenario, model, {**options, "_branch_return_only": True})
    # What the network answered after each sequence of decisions: probabilities and next recurrent state. The simulator
    # is deterministic, so the sequence fixes the observation and the state. This episode and these weights only.
    answers = {} if trail is None else {tuple(decision_actions[:i]): (probs, after)
                                        for i, (_, after, probs) in enumerate(trail)}
    results = []
    wanted = set(chosen)
    state, decision, last = None, 0, max(chosen)
    with torch.no_grad():
        while decision <= last:
            valid, forced = _valid_actions(mapper, observation, skip_forced)
            if forced is not None:
                observation, _, done, _ = env.step_discrete(forced)
                if done:
                    raise RuntimeError("episode ended before a recorded decision; replay diverged")
                continue
            if trail is not None:
                log_probs, next_state, _ = trail[decision]
            else:
                inputs = tuple(tensorizer.to_torch(observation, device=device))
                logits, next_state = _forward(model, inputs, state)
                masked = model._masked(logits, _mask_tensor(valid, device))
                log_probs = torch.log_softmax(masked, dim=-1)[0]
                answers[tuple(decision_actions[:decision])] = torch.softmax(masked, dim=-1)[0].cpu(), next_state
            if decision in wanted:
                if trail is not None and not results:
                    tensorizer.to_torch(observation)  # builds the tables of the map once, before the copies are made
                sampled = _sample_actions(log_probs, valid, branch_actions, even_actions, _mix(seed, decision, 0))
                remaining_reward = getattr(env, "_remaining_branch_reward", None)
                settled = remaining_reward() if remaining_reward is not None else None
                if settled is not None:  # every branch returns it, so none is flown
                    returns_by_action = dict.fromkeys(sampled, float(settled))
                elif skip_certain and len(set(sampled)) == 1:
                    returns_by_action = {sampled[0]: 0.0}
                else:
                    returns_by_action = {
                        a: sum(_forked_return(lambda a=a, luck=luck: _continue(
                            model, env, mapper, tensorizer, a, next_state, luck, skip_forced, device, answers,
                            tuple(decision_actions[:decision])), answers) for luck in _luck_seeds(seed, decision, lucks)) / lucks
                        for a in dict.fromkeys(sampled)}
                results.append({"decision": decision, "actions": sampled,
                                "log_probs": [float(log_probs[a]) for a in sampled],
                                "returns": [returns_by_action[a] for a in sampled]})
            if decision == last:
                break
            observation, _, done, _ = env.step_discrete(decision_actions[decision])
            if done:
                raise RuntimeError("episode ended before a recorded decision; replay diverged")
            state, decision = next_state, decision + 1
    order = {d: i for i, d in enumerate(chosen)}
    return sorted(results, key=lambda r: order[r["decision"]])


def _each(state: Any, change: Any) -> Any:
    """``change`` applied to every part of a recurrent state: tensors cross the pipe far faster as arrays."""
    return None if state is None else tuple(change(part) for part in state)


def _forked_return(run: Any, answers: dict | None = None) -> float:
    """Run ``run()`` in a forked child and return its float result; the parent's state is untouched.

    The learned speed maps the child had to compute come back too, so the next branch does not repeat
    them: they are a pure function of the observed map, wind and moisture that key them. So do the network's
    answers that the child added to ``answers``."""
    from .learned_spread import _SPEED_CACHE, keep_speed_maps
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:  # child: compute, report, exit without running the parent's cleanup
        code = 0
        try:
            os.close(read_fd)
            known, asked = set(_SPEED_CACHE), set(answers or ())
            value = float(run())
            added = {k: (probs.numpy(), _each(state, lambda t: t.numpy() if torch.is_tensor(t) else t))
                     for k, (probs, state) in (answers or {}).items() if k not in asked}
            payload = pickle.dumps((value, {k: v for k, v in _SPEED_CACHE.items() if k not in known}, added))
        except BaseException:  # noqa: BLE001 - any failure is reported to the parent
            payload, code = b"", 1
        try:
            with os.fdopen(write_fd, "wb") as pipe:
                pipe.write(payload)
        finally:
            os._exit(code)
    os.close(write_fd)
    with os.fdopen(read_fd, "rb") as pipe:
        payload = pipe.read()
    _, status = os.waitpid(pid, 0)
    if status != 0 or not payload:
        raise RuntimeError(f"forked vine branch failed (status {status})")
    value, maps, added = pickle.loads(payload)
    keep_speed_maps(maps)
    for key, (probs, state) in added.items():
        answers[key] = torch.tensor(probs), _each(state, lambda a: torch.tensor(a) if hasattr(a, "dtype") else a)
    return value


def _continue(model: Any, env: Any, mapper: Any, tensorizer: Any, action: int, state: Any, crn_seed: int,
              skip_forced: bool, device: Any, answers: dict | None = None, taken: tuple = ()) -> float:
    """Take ``action`` and finish the episode with the policy (common random numbers); summed reward.

    ``taken`` holds the decisions before ``action``; with ``answers`` the network is only asked after a sequence
    of decisions that is not there yet, and its answer is added."""
    observation, total, done, _ = env.step_discrete(action)
    taken = (*taken, action)
    generator = torch.Generator().manual_seed(crn_seed)
    remaining_reward = getattr(env, "_remaining_branch_reward", None)
    while not done:
        remaining = remaining_reward() if remaining_reward is not None else None
        if remaining is not None:
            return float(total + remaining)
        valid, forced = _valid_actions(mapper, observation, skip_forced)
        if forced is not None:
            observation, reward, done, _ = env.step_discrete(forced)
            total += reward
            continue
        answer = None if answers is None else answers.get(taken)
        if answer is None:
            inputs = tuple(tensorizer.to_torch(observation, device=device))
            mask = _mask_tensor(valid, device)
            logits, state = _forward(model, inputs, state)
            probs = torch.softmax(model._masked(logits, mask), dim=-1)[0].cpu()
            if answers is not None:
                answers[taken] = probs, state
        else:
            probs, state = answer
        choice = int(torch.multinomial(probs, 1, generator=generator).item())
        taken = (*taken, choice)
        observation, reward, done, _ = env.step_discrete(choice)
        total += reward
    return float(total)


def _branch_return(model: Any, scenario: dict, prefix: list[int], action: int, state: Any, crn_seed: int,
                   skip_forced: bool, options: dict, device: Any) -> float:
    env, observation, mapper, tensorizer = _new_env(scenario, model, options)
    remaining = list(prefix)
    with torch.no_grad():
        while True:  # replay the prefix up to the branched decision
            _, forced = _valid_actions(mapper, observation, skip_forced)
            if forced is not None:
                observation, _, _, _ = env.step_discrete(forced)
                continue
            if not remaining:
                break
            observation, _, _, _ = env.step_discrete(remaining.pop(0))
        return _continue(model, env, mapper, tensorizer, action, state, crn_seed, skip_forced, device)
