"""Tables of one stage: python -m experiments.rules.summarize STAGE --out FOLDER [--rules NAME ...]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .common import GROWTH_BANDS, STAGES, activation_ci

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage", choices=STAGES)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--rules", nargs="*")
args = parser.parse_args()
stages = ("design", "confirmation") if args.stage == "training" else (args.stage,)
rows = {}
for name in args.rules or sorted({p.stem for p in (args.out / stages[0]).glob("*.json")}):
    rows[name] = [row for stage in stages for row in json.loads((args.out / stage / f"{name}.json").read_text())]
base = {name: np.array([row["ha"] for row in rows.get(name) or [r for s in stages for r in json.loads((args.out / s / f"{name}.json").read_text())]])
        for name in ("direct", "fair")}
print("| Rule | Mean ha | − direct attack | 95 % | better / equal / worse | − fair rule | 95 % | " +
      " | ".join(f"{lo}–{hi} ha" if hi < 1e9 else f"over {lo} ha" for lo, hi in GROWTH_BANDS) + " |\n|" + "---|" * (7 + len(GROWTH_BANDS)))
for name, mine in sorted(rows.items(), key=lambda item: np.mean([r["ha"] for r in item[1]])):
    ha, growth = np.array([r["ha"] for r in mine]), np.array([r["growth"] for r in mine])
    groups = np.array([r["group"] for r in mine])
    d, f = ha - base["direct"], ha - base["fair"]
    bands = [d[(growth > lo if lo else growth >= 0) & (growth <= hi)].mean() for lo, hi in GROWTH_BANDS]
    print(f"| {name} | {ha.mean():.2f} | {d.mean():+.2f} | {activation_ci(d, groups)} | {(d < 0).sum()} / {(d == 0).sum()} / {(d > 0).sum()} "
          f"| {f.mean():+.2f} | {activation_ci(f, groups)} | " + " | ".join(f"{b:+.2f}" for b in bands) + " |")
