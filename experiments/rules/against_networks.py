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

from .common import GROWTH_BANDS, WATER

RULES = {"urgent": ("finish_urgent_heuristic", "all"), "dimmest": ("finish_dimmest_heuristic", "all"),
         "direct": ("blind_hold_aware_heuristic", "burning_only")}
DEVELOPMENT = {"selection": ("selection",), "training": ("design", "confirmation"), "confirmation half": ("confirmation",)}
FILES = {"urgent": ("finish_urgent_heuristic", "most+score0_1_0.burning_only"), "direct": ("direct",),
         "dimmest": ("finish_dimmest_heuristic", "most+dim+near.burning_only")}


def fly(scenario: dict) -> dict:
    from pandion.geographic_integrated import run_geographic_integrated

    row = {"id": scenario["scenario_id"], "area": scenario["activation_id"], "initial": sum(map(sum, scenario["fire"]["burn_mask"]))}
    for name, (policy, candidates) in RULES.items():
        flown = {**scenario, "water_model": {**scenario["water_model"], "candidates": candidates}}
        row[name] = run_geographic_integrated(flown, policy, _record_observations=False)["affected_area_ha"]
    return row


def unseen(runs: Path, out: Path, workers: int) -> list[dict]:
    from pandion.geographic_ppo import load_geographic_split, with_fleet, with_water_model

    if not out.exists():
        family = runs / "geographic-multi-ignition-family-d73-20261006"
        scenarios = [s for split in ("development", "validation") for s in load_geographic_split(split, family)
                     if s["activation_id"].startswith(("EMSR837", "EMSR590"))]
        with get_context("spawn").Pool(workers) as pool:
            out.write_text(json.dumps(pool.map(fly, with_water_model(with_fleet(scenarios, 2), WATER), chunksize=4)))
    recorded = {(r["id"], r["kind"]): r["ha"] for r in json.loads((runs / "geographic-free-water-20261126/unseen.json").read_text())}
    rows = [{**row, **{f"v{k}": recorded[row["id"], f"v{k}"] for k in (1, 2, 3)},
             "growth": recorded[row["id"], "no_intervention"] - row["initial"]} for row in json.loads(out.read_text())]
    if any(row["direct"] != recorded[row["id"], "fair_burning"] for row in rows):
        raise SystemExit("direct attack does not repeat its recorded areas")
    return rows


def development(runs: Path, out: Path, stages: tuple[str, ...]) -> list[dict]:
    networks = {k: {r["id"]: r["ha"] for r in json.loads((runs / f"geographic-free-water-20261126/flown_v{k}.json").read_text())} for k in (1, 2, 3)}
    rows = []
    for stage in stages:
        flown = {name: json.loads(next(p for p in (out / stage / f"{f}.json" for f in files) if p.exists()).read_text()) for name, files in FILES.items()}
        for group in zip(*flown.values()):
            if len({row["id"] for row in group}) != 1:
                raise SystemExit(f"the rules of {stage} did not fly the same scenarios")
            rows.append({"id": group[0]["id"], "area": group[0]["group"], "growth": group[0]["growth"],
                         **{name: row["ha"] for name, row in zip(flown, group)}, **{f"v{k}": networks[k][group[0]["id"]] for k in networks}})
    return rows


def table(name: str, rows: list[dict]) -> None:
    networks = np.array([[row[f"v{k}"] for row in rows] for k in (1, 2, 3)])
    growth, areas = np.array([row["growth"] for row in rows]), [row["area"] for row in rows]
    rule = {key: np.array([row[key] for row in rows]) for key in RULES}
    print(f"\n## {name}: {len(rows)} scenarios, networks {networks.mean():.2f} ha, " + ", ".join(f"{k} {v.mean():.2f}" for k, v in rule.items()))
    pairs = {f"networks - {key}": networks - rule[key] for key in RULES} | {f"{key} - direct": (rule[key] - rule["direct"])[None] for key in ("urgent", "dimmest")}
    for (lo, hi), band in [((-1, float("inf")), "all"), *((b, f"{b[0]} to {b[1]} ha") for b in GROWTH_BANDS)]:
        inside = ((growth > lo) | (lo == 0)) & (growth <= hi)
        blocks = [area for area, keep in zip(areas, inside) if keep]
        for label, diffs in pairs.items():
            d = diffs[:, inside].mean(axis=0)
            line = f"{band:12s} n={inside.sum():3d} {label:18s} {d.mean():+.2f} by area {block_bootstrap_ci(d, blocks)}"
            if len(diffs) > 1:
                line += f" areas and seeds {seed_block_bootstrap_ci(diffs[:, inside], blocks)}"
            if band == "all" and len(set(blocks)) <= 20:
                line += f" {few_blocks_test(d, blocks)}"
            print(line, f"better/equal/worse {(d < 0).sum()}/{(d == 0).sum()}/{(d > 0).sum()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    table("unseen", unseen(args.runs, args.out / "unseen.json", args.workers))
    for name, stages in DEVELOPMENT.items():
        table(name, development(args.runs, args.out, stages))


if __name__ == "__main__":
    main()
