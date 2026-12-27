"""Fly rules on one stage of the protocol: python -m experiments.rules.fly STAGE RULE[:burning_only] ... --runs RUNS --out FOLDER

A rule is a reference (fair, direct), a policy of pandion.policies or a variant of variants.py. Each rule writes one JSON file of rows.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import pickle

from pandion.policy_artifact import atomic_write

from .common import REFERENCES, STAGES, activation, load_stage


_SCENARIOS: list[dict] = []


def _open(cache: Path) -> None:
    """Load the scenarios in a worker. On the training stages observations share the maps, which nothing modifies, to fly faster."""
    if cache.parent.name != "selection":
        from pandion import geographic_integrated

        geographic_integrated.deepcopy = lambda value: value
    _SCENARIOS.extend(pickle.loads(cache.read_bytes()))


def fly(job: tuple) -> dict:
    """Fly one scenario with one rule; variants replace only the choice of target."""
    from pandion.geographic_integrated import POLICIES, geographic_episode, run_geographic_integrated
    from pandion.policies import candidate_cells

    index, rule, candidates = job
    scenario = _SCENARIOS[index]
    scenario = {**scenario, "water_model": {**scenario["water_model"], "candidates": candidates}}
    growth = scenario.pop("_growth")
    if rule in POLICIES:
        replay = run_geographic_integrated(scenario, rule, _record_observations=False)
    else:
        from .variants import variant

        # The variants only read, and no observation leaves this function: unreached cells share one read-only record.
        episode = geographic_episode(scenario, rule, record_observations=False, _share_unreached=True)
        observation, _, _ = next(episode)
        try:
            while True:
                cells = candidate_cells(observation)
                target = variant(rule)(observation, cells) if cells and observation["aircraft"]["water_l"] > 0 else None
                size = float(observation["cell_size_m"])
                order = ({"type": "RETURN_TO_REFILL"} if observation["aircraft"]["water_l"] <= 0 else {"type": "HOLD"} if target is None
                         else {"type": "DROP", "target_m": [target[1] * size, target[0] * size]})
                observation, _, _ = episode.send(order)
        except StopIteration as finished:
            replay = finished.value
    drops = replay["drops"]
    return {"id": scenario["scenario_id"], "activation_id": scenario["activation_id"], "group": activation(scenario), "growth": round(growth, 4),
            "ha": replay["affected_area_ha"], "drops": len(drops), "burning_drops": sum(d.get("burning_drop", False) for d in drops)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("rules", nargs="+")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    folder = args.out / args.stage
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "scenarios.pkl"  # written by this script: loading and checking the family takes longer than flying one rule
    if not cache.exists():
        atomic_write(cache, pickle.dumps(load_stage(args.stage, args.runs)))
    count = len(pickle.loads(cache.read_bytes()))
    with get_context("spawn").Pool(args.workers, _open, (cache,)) as pool:
        for name in args.rules:
            rule, _, only = name.partition(":")
            policy, candidates = REFERENCES.get(rule, (rule, "burning_only" if only else "all"))
            path = folder / f"{name.replace(':', '.')}.json"
            if path.exists():
                raise SystemExit(f"{path.name} already flown on {args.stage}")
            rows = pool.map(fly, [(i, policy, candidates) for i in range(count)], chunksize=4)
            atomic_write(path, json.dumps(rows))
            print(args.stage, name, len(rows), round(sum(r["ha"] for r in rows) / len(rows), 3), flush=True)


if __name__ == "__main__":
    main()
