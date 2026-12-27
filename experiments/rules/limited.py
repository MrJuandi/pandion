"""The finishing rule with the three-drop limit, flown once: python -m experiments.rules.limited {training,test,report} --runs RUNS --out FOLDER

`training` checks that the frozen rule repeats the 928 areas of the variant it comes from. `test` flies it once, with the finishing rule beside it,
on the selection and unseen scenarios, and refuses to fly again. `report` compares both with the recorded flights of the D-107 networks.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from pandion.headline_eval import block_bootstrap_ci, few_blocks_test, seed_block_bootstrap_ci
from pandion.policy_artifact import atomic_write

from .common import WATER, load_stage

NEW, OLD = "finish_limited_heuristic", "finish_urgent_heuristic"
VARIANT = "quit3+most+score0_1_0"


def _areas(scenario: dict, policies: tuple[str, ...]) -> dict:
    from pandion.geographic_integrated import run_geographic_integrated

    return {"id": scenario["scenario_id"], "area": scenario["activation_id"],
            **{name: run_geographic_integrated(scenario, name, _record_observations=False)["affected_area_ha"] for name in policies}}


def fly_both(scenario: dict) -> dict:
    return _areas(scenario, (NEW, OLD))


def fly_training(scenario: dict) -> dict:
    """The frozen rule and the variant, which attacks burning cells only."""
    from . import fly

    fly._SCENARIOS[:] = [scenario]
    row = _areas({k: v for k, v in scenario.items() if k != "_growth"}, (NEW,))
    return {**row, VARIANT: fly.fly((0, VARIANT, "burning_only"))["ha"]}


def unseen_scenarios(runs: Path) -> list[dict]:
    from pandion.geographic_split import load_geographic_split, with_fleet, with_water_model

    family = runs / "geographic-multi-ignition-family-d73-20261006"
    found = [s for split in ("development", "validation") for s in load_geographic_split(split, family)
             if s["activation_id"].startswith(("EMSR837", "EMSR590"))]
    return with_water_model(with_fleet(found, 2), WATER)


def recorded(runs: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Areas stored before: networks, finishing rule and flights without aircraft, by set and scenario."""
    free = runs / "geographic-free-water-20261126"
    unseen: dict[str, dict] = {}
    for row in json.loads((free / "unseen.json").read_text()):
        unseen.setdefault(row["id"], {})[row["kind"]] = row["ha"]
    for row in json.loads((runs / "rules-unseen-20261225/rows.json").read_text()):
        unseen[row["scenario_id"]][OLD] = row["urgent"]
    selection = {row["id"]: {OLD: row["ha"]} for row in json.loads((runs / f"rules-20261225/selection/{OLD}.json").read_text())}
    for k in (1, 2, 3):
        for row in json.loads((free / f"flown_v{k}.json").read_text()):
            if row["id"] in selection:
                selection[row["id"]][f"v{k}"] = row["ha"]
    return {"selection": selection, "unseen": unseen}


def line(name: str, diffs: np.ndarray, blocks: list[str]) -> str:
    d = diffs.mean(axis=0)
    text = (f"{name:32s} {d.mean():+.2f} by area {block_bootstrap_ci(d, blocks, draws=10_000)} {few_blocks_test(d, blocks)} "
            f"better/equal/worse {(d < 0).sum()}/{(d == 0).sum()}/{(d > 0).sum()}")
    return text + (f" areas and seeds {seed_block_bootstrap_ci(diffs, blocks)}" if len(diffs) > 1 else "")


def report(runs: Path, out: Path) -> None:
    stored = recorded(runs)
    flown = {name: json.loads((out / f"{name}.json").read_text()) for name in ("selection", "unseen")}
    for name, rows in flown.items():
        old = stored[name]
        if {r["id"] for r in rows} != set(old) or len(rows) != len(old):
            raise SystemExit(f"{name}: the scenarios are not the recorded ones")
        changed = sum(r[OLD] != old[r["id"]][OLD] for r in rows)
        blocks = [r["area"] if name == "unseen" else r["area"][:7] for r in rows]
        new, urgent = (np.array([r[k] for r in rows]) for k in (NEW, OLD))
        nets = np.array([[old[r["id"]][f"v{k}"] for r in rows] for k in (1, 2, 3)])
        print(f"\n## {name}: {len(rows)} scenarios, with the limit {new.mean():.2f} ha, finishing rule {urgent.mean():.2f} "
              f"({changed} areas differ from the recorded ones), networks {nets.mean():.2f}")
        print(line("with the limit - finishing rule", (new - urgent)[None], blocks))
        print(line("networks - with the limit", nets - new, blocks))
        print(line("networks - finishing rule", nets - urgent, blocks))
        for area in sorted(set(blocks)):
            inside = np.array([b == area for b in blocks])
            print(f"   {area:14s} n={inside.sum():3d} with the limit - finishing {(new - urgent)[inside].mean():+.2f}  networks - with the limit {(nets.mean(axis=0) - new)[inside].mean():+.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("training", "test", "report"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.step == "report":
        report(args.runs, args.out)
        return
    if args.step == "training":
        with get_context("spawn").Pool(args.workers) as pool:
            rows = pool.map(fly_training, load_stage("training", args.runs), chunksize=4)
        differ = sum(r[NEW] != r[VARIANT] for r in rows)
        atomic_write(args.out / "training.json", json.dumps(rows))
        print(f"{len(rows)} training scenarios, {np.mean([r[NEW] for r in rows]):.3f} ha, {differ} differ from the variant")
        raise SystemExit(1 if differ else 0)
    if not (args.out / "CRITERION.md").exists() or any((args.out / f"{name}.json").exists() for name in ("selection", "unseen")):
        raise SystemExit("write CRITERION.md first; the rule flies these fires once")
    sets = {"selection": [{k: v for k, v in s.items() if k != "_growth"} for s in load_stage("selection", args.runs)],
            "unseen": unseen_scenarios(args.runs)}
    with get_context("spawn").Pool(args.workers) as pool:
        for name, scenarios in sets.items():
            atomic_write(args.out / f"{name}.json", json.dumps(pool.map(fly_both, scenarios, chunksize=4)))
    report(args.runs, args.out)


if __name__ == "__main__":
    main()
