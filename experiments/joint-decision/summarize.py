"""python summarize.py FLIGHTS.json [--reference NAME=ROWS.json:FIELD ...]: do the networks burn less together than alone?"""
import argparse
import json
from pathlib import Path

import numpy as np

from pandion.headline_eval import block_bootstrap_ci, few_blocks_test

ALONE = ("v1", "v2", "v3")


def table(rows: list[dict], references: dict[str, dict[str, float]]) -> dict:
    blocks = [row["activation_id"] for row in rows]
    teams = [name for name, value in rows[0].items() if isinstance(value, dict)]
    area = {name: np.array([row[name]["ha"] for row in rows]) for name in teams}
    against = {"mean of the three alone": np.mean([area[name] for name in ALONE], axis=0),
               **{name: np.array([values[row["scenario_id"]] for row in rows]) for name, values in references.items()}}
    out = {"n": len(rows), "references": {name: round(float(values.mean()), 2) for name, values in against.items()}, "teams": {}}
    for name in teams:
        entry = {"ha": round(float(area[name].mean()), 2), "seconds": round(float(np.mean([row[name]["seconds"] for row in rows])), 1)}
        own = name.removesuffix("_turned")
        pairs = {**against, **({f"{own} alone": area[own]} if name.endswith("_turned") and own in area else {})}
        for other, values in pairs.items():
            diff = area[name] - values
            entry[f"minus {other}"] = [round(float(diff.mean()), 2), *block_bootstrap_ci(diff, blocks)]
            entry[f"better, equal, worse than {other}"] = [int((diff < 0).sum()), int((diff == 0).sum()), int((diff > 0).sum())]
        out["teams"][name] = entry
    main = area["three_turned"] - against["mean of the three alone"]
    out["main measure, few areas"] = few_blocks_test(main, blocks)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flights", type=Path)
    parser.add_argument("--reference", action="append", default=[], help="NAME=ROWS.json:FIELD, with one row per scenario_id")
    args = parser.parse_args()
    references = {}
    for value in args.reference:
        name, source = value.split("=", 1)
        path, field = source.rsplit(":", 1)
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = rows if isinstance(rows, list) else rows["holdout"]["rows"]
        references[name] = {row.get("scenario_id", row.get("id")): row[field] for row in rows}
    print(json.dumps(table(json.loads(args.flights.read_text(encoding="utf-8")), references), indent=1))


if __name__ == "__main__":
    main()
