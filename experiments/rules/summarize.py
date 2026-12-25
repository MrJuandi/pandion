"""Table of one stage: python -m experiments.rules.summarize STAGE --out FOLDER [--rules NAME ...] [--short | --by-growth]"""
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
parser.add_argument("--short", action="store_true", help="Only the comparison with direct attack")
parser.add_argument("--by-growth", action="store_true", help="Each rule against both references in each band of growth without aircraft")
args = parser.parse_args()
stages = ("design", "confirmation") if args.stage == "training" else (args.stage,)


def read_rows(name: str) -> list[dict]:
    return [row for stage in stages for row in json.loads((args.out / stage / f"{name}.json").read_text())]


rows = {name: read_rows(name) for name in (args.rules or sorted({p.stem for p in (args.out / stages[0]).glob("*.json")}))}
references = {name: rows[name] if name in rows else read_rows(name) for name in ("direct", "fair")}
expected_ids = [row["id"] for row in references["direct"]]
for name, flights in (rows | references).items():
    ids = [row["id"] for row in flights]
    if not ids or len(ids) != len(set(ids)) or ids != expected_ids:
        raise SystemExit(f"{name}: flights must contain the same unique scenarios in the same order as direct")
base = {name: np.array([row["ha"] for row in flights]) for name, flights in references.items()}
bands = [f"up to {hi} ha" if not lo else f"{lo} to {hi} ha" if hi < 1e9 else f"over {lo} ha" for lo, hi in GROWTH_BANDS]
if args.by_growth:
    print("| Growth without aircraft | Scenarios | Rule | Against | Difference | 95 % | Better / equal / worse |\n|" + "---|" * 7)
    for (lo, hi), band in zip(GROWTH_BANDS, bands):
        for name, reference in ((name, reference) for name in rows if name not in base for reference in base):
            ha, growth, groups = (np.array([r[key] for r in rows[name]]) for key in ("ha", "growth", "group"))
            inside = ((growth > lo) | (lo == 0)) & (growth <= hi)
            d = (ha - base[reference])[inside]
            print(f"| {band} | {inside.sum()} | {name} | {reference} | {d.mean():+.2f} | {activation_ci(d, groups[inside])} "
                  f"| {(d < 0).sum()} / {(d == 0).sum()} / {(d > 0).sum()} |")
    raise SystemExit
head = ["Rule", "Mean ha", "− direct attack", "95 %", "Better / equal / worse"] + ([] if args.short else ["− fair rule", "95 %"] + bands)
print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
for name, mine in sorted(rows.items(), key=lambda item: np.mean([r["ha"] for r in item[1]])):
    ha, growth, groups = (np.array([r[key] for r in mine]) for key in ("ha", "growth", "group"))
    d, f = ha - base["direct"], ha - base["fair"]
    line = [name, f"{ha.mean():.2f}", f"{d.mean():+.2f}", str(activation_ci(d, groups)), f"{(d < 0).sum()} / {(d == 0).sum()} / {(d > 0).sum()}"]
    if not args.short:
        line += [f"{f.mean():+.2f}", str(activation_ci(f, groups))]
        line += [f"{d[((growth > lo) | (lo == 0)) & (growth <= hi)].mean():+.2f}" for lo, hi in GROWTH_BANDS]
    print("| " + " | ".join(line) + " |")
