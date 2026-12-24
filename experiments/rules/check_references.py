"""Compare the flown references with the areas recorded on 2026-11-26: python -m experiments.rules.check_references STAGE --runs RUNS --out FOLDER"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import REFERENCES, STAGES, recorded

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage", choices=STAGES)
parser.add_argument("--runs", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
stored = recorded(args.runs)
for name, config in (("fair", "B"), ("direct", "C")):
    rows = json.loads((args.out / args.stage / f"{name}.json").read_text())
    different = [row["id"] for row in rows if row["ha"] != stored[row["id"], config, REFERENCES[name][0]]]
    print(args.stage, name, f"{len(rows) - len(different)} of {len(rows)} areas equal", different[:5])
