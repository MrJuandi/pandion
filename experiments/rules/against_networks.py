"""The D-107 networks against the frozen rules: python -m experiments.rules.against_networks --runs RUNS --out FOLDER

Flies the frozen rules once on the unseen scenarios (EMSR837 and EMSR590), unless FOLDER/unseen.json exists, and compares them with the
recorded flights of the three networks. The other sets use the flights that experiments.rules.fly left in FOLDER.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from pandion.headline_eval import block_bootstrap_ci, few_blocks_test, seed_block_bootstrap_ci
from pandion.policy_artifact import atomic_write

from . import common
from .common import GROWTH_BANDS, WATER

RULES = {"urgent": ("finish_urgent_heuristic", "all"), "dimmest": ("finish_dimmest_heuristic", "all"),
         "direct": ("blind_hold_aware_heuristic", "burning_only")}
DEVELOPMENT = {"selection": ("selection",), "training": ("design", "confirmation"), "confirmation half": ("confirmation",)}
FILES = {"urgent": ("finish_urgent_heuristic", "most+score0_1_0.burning_only"), "direct": ("direct",),
         "dimmest": ("finish_dimmest_heuristic", "most+dim+near.burning_only")}
BOOTSTRAP_DRAWS = 10_000


def _check_ids(ids: list[str], source: str | Path, expected: set[str] | None = None) -> set[str]:
    unique = set(ids)
    if len(unique) != len(ids):
        raise ValueError(f"{source}: duplicate scenario ids")
    if not unique:
        raise ValueError(f"{source}: no scenarios")
    if expected is not None and unique != expected:
        raise ValueError(f"{source}: missing ids {sorted(expected - unique)}, unexpected ids {sorted(unique - expected)}")
    return unique


def fly(scenario: dict) -> dict:
    from pandion.geographic_integrated import run_geographic_integrated

    row = {"id": scenario["scenario_id"], "area": scenario["activation_id"], "initial": sum(map(sum, scenario["fire"]["burn_mask"]))}
    for name, (policy, candidates) in RULES.items():
        flown = {**scenario, "water_model": {**scenario["water_model"], "candidates": candidates}}
        row[name] = run_geographic_integrated(flown, policy, _record_observations=False)["affected_area_ha"]
    return row


def unseen(runs: Path, out: Path, workers: int) -> list[dict]:
    from pandion.geographic_split import load_geographic_split, with_fleet, with_water_model

    source = runs / "geographic-free-water-20261126/unseen.json"
    saved = json.loads(source.read_text())
    recorded = {(row["id"], row["kind"]): row["ha"] for row in saved}
    if len(recorded) != len(saved):
        raise ValueError(f"{source}: duplicate scenario and controller pairs")
    expected = {row["id"] for row in saved}
    for kind in ("v1", "v2", "v3", "no_intervention", "fair_burning"):
        _check_ids([sid for sid, controller in recorded if controller == kind], f"{source} ({kind})", expected)

    cache_exists = out.exists()
    if cache_exists:
        flown = json.loads(out.read_text())
    else:
        family = runs / "geographic-multi-ignition-family-d73-20261006"
        scenarios = [s for split in ("development", "validation") for s in load_geographic_split(split, family)
                     if s["activation_id"].startswith(("EMSR837", "EMSR590"))]
        _check_ids([s["scenario_id"] for s in scenarios], family, expected)
        with get_context("spawn").Pool(workers) as pool:
            flown = pool.map(fly, with_water_model(with_fleet(scenarios, 2), WATER), chunksize=4)
    _check_ids([row["id"] for row in flown], out, expected)
    rows = [{**row, **{f"v{k}": recorded[row["id"], f"v{k}"] for k in (1, 2, 3)},
             "growth": recorded[row["id"], "no_intervention"] - row["initial"]} for row in flown]
    if any(row["direct"] != recorded[row["id"], "fair_burning"] for row in rows):
        raise SystemExit("direct attack does not repeat its recorded areas")
    if not cache_exists:
        atomic_write(out, json.dumps(flown))
    return rows


def development(runs: Path, out: Path, stages: tuple[str, ...]) -> list[dict]:
    networks = {}
    for k in (1, 2, 3):
        path = runs / f"geographic-free-water-20261126/flown_v{k}.json"
        recorded = json.loads(path.read_text())
        _check_ids([row["id"] for row in recorded], path)
        networks[k] = {row["id"]: row["ha"] for row in recorded}
    rows = []
    for stage in stages:
        expected = _check_ids([s["scenario_id"] for s in common.load_stage(stage, runs)], stage)
        flown = {}
        for name, files in FILES.items():
            path = next((p for p in (out / stage / f"{f}.json" for f in files) if p.exists()), None)
            if path is None:
                raise SystemExit(f"{out / stage / files[0]}.json is missing: fly it first with python -m experiments.rules.fly {stage} {files[0]} --runs {runs} --out {out}")
            flights = json.loads(path.read_text())
            _check_ids([row["id"] for row in flights], path, expected)
            flown[name] = flights
        for group in zip(*flown.values(), strict=True):
            if len({row["id"] for row in group}) != 1:
                raise SystemExit(f"the rules of {stage} did not fly the same scenarios")
            rows.append({"id": group[0]["id"], "area": group[0]["group"], "growth": group[0]["growth"],
                         **{name: row["ha"] for name, row in zip(flown, group, strict=True)},
                         **{f"v{k}": networks[k][group[0]["id"]] for k in networks}})
    return rows


def table(name: str, rows: list[dict]) -> None:
    networks = np.array([[row[f"v{k}"] for row in rows] for k in (1, 2, 3)])
    growth, areas = np.array([row["growth"] for row in rows]), [row["area"] for row in rows]
    rule = {key: np.array([row[key] for row in rows]) for key in RULES}
    print(f"\n## {name}: {len(rows)} scenarios, networks {networks.mean():.2f} ha, " + ", ".join(f"{k} {v.mean():.2f}" for k, v in rule.items()))
    pairs = {f"networks - {key}": networks - rule[key] for key in RULES} | {f"{key} - direct": (rule[key] - rule["direct"])[None] for key in ("urgent", "dimmest")}
    for (lo, hi), band in [((-1, float("inf")), "all"), *((b, f"{b[0]} to {b[1]} ha") for b in GROWTH_BANDS)]:
        inside = ((growth > lo) | (lo == 0)) & (growth <= hi)
        if not inside.any():
            continue
        blocks = [area for area, keep in zip(areas, inside) if keep]
        for label, diffs in pairs.items():
            d = diffs[:, inside].mean(axis=0)
            interval = block_bootstrap_ci(d, blocks, draws=BOOTSTRAP_DRAWS)
            line = f"{band:12s} n={inside.sum():3d} {label:18s} {d.mean():+.2f} by area {interval}"
            if len(diffs) > 1:
                line += f" areas and seeds {seed_block_bootstrap_ci(diffs[:, inside], blocks, draws=BOOTSTRAP_DRAWS)}"
            if band == "all" and 2 <= len(set(blocks)) <= 20:
                line += f" {few_blocks_test(d, blocks)}"
            print(line, f"better/equal/worse {(d < 0).sum()}/{(d == 0).sum()}/{(d > 0).sum()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    try:
        table("unseen", unseen(args.runs, args.out / "unseen.json", args.workers))
        by_stage = {stage: development(args.runs, args.out, (stage,)) for stage in ("selection", "design", "confirmation")}
        for name, stages in DEVELOPMENT.items():
            table(name, [row for stage in stages for row in by_stage[stage]])
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
