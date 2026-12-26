"""Summarize paired training flights and repeat the comparison for eligible foci."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from experiments.rules.common import activation, activation_ci
from pandion.policy_artifact import atomic_write, read_json_object

from fly import CONTROLLERS, NEW_AREAS, require_training

PHYSICS = ("old", "corrected")
LABELS = {
    "no_intervention": "No aircraft", "finish_limited_heuristic": "Finish limited",
    "finish_urgent_heuristic": "Finish urgent", "direct": "Direct attack", "fair": "Fair rule",
}


def flight_summary(rows: list[dict]) -> list[str]:
    groups = np.array([activation(r) for r in rows])
    areas = np.array([r["activation_id"] for r in rows])
    initial = np.array([r["initial_ha"] for r in rows])
    data = {physics: {rule: np.array([r[physics][rule] for r in rows]) for rule in CONTROLLERS}
            for physics in PHYSICS}
    old, corrected = (data[key] for key in PHYSICS)
    caption = f"{len(rows)} paired cases in {len(set(areas))} mapped areas and {len(set(groups))} activations."
    lines = [caption, "", "| Controller | Old (ha) | Corrected (ha) | Change (ha) |",
             "|---|---:|---:|---:|"]
    for rule in CONTROLLERS:
        lines.append(f"| {LABELS[rule]} | {old[rule].mean():.2f} | {corrected[rule].mean():.2f} | "
                     f"{(corrected[rule] - old[rule]).mean():+.2f} |")
    lines.extend(["", "| Paired difference | Old (ha) | Corrected (ha) | Corrected minus old (ha) |",
                  "|---|---:|---:|---:|"])
    for first, second in combinations(list(CONTROLLERS)[1:], 2):
        before, after = (data[key][first] - data[key][second] for key in PHYSICS)
        summaries = [f"{values.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"
                     for values in (before, after, after - before)
                     for lo, hi in (activation_ci(values, groups),)]
        lines.append(f"| {LABELS[first]} − {LABELS[second]} | " + " | ".join(summaries) + " |")
    old_growth, corrected_growth = (int(((data[key]["no_intervention"] - initial) > 10).sum()) for key in PHYSICS)
    lines.extend(["", f"Without aircraft, **{old_growth}** cases grew by more than 10 ha with old physics "
                  f"and **{corrected_growth}** with corrected physics.", "",
                  "| Controller | Largest mean changes by mapped area (ha) |", "|---|---|"])
    for rule in CONTROLLERS:
        delta = corrected[rule] - old[rule]
        changes = sorted(((area, delta[areas == area].mean()) for area in set(areas)),
                         key=lambda item: (-abs(item[1]), item[0]))
        lines.append(f"| {LABELS[rule]} | " + ", ".join(f"{area} {value:+.2f}" for area, value in changes[:3]) + " |")
    return lines


def summarize(folder: Path, check: dict) -> str:
    paths = sorted(folder.glob("rows-*-of-*.json"))
    rows = [r for p in paths for r in json.loads(p.read_text())]
    counts = Counter(r["activation_id"] for r in rows)
    if counts != check["flight_cases_by_area"] or len({r["scenario_id"] for r in rows}) != len(rows):
        raise ValueError("Flight rows disagree with the checked training case counts, or case IDs repeat")
    for row in rows:
        require_training({**row, "split": "development"})
        if any(set(row[key]) != set(CONTROLLERS) for key in PHYSICS):
            raise ValueError(f"{row['scenario_id']}: missing controller")
    ineligible = {sid for cases in check["ineligible_october_foci"].values() for sid in cases}
    good = [row for row in rows if row["scenario_id"] not in ineligible]
    lines = ["## Paired results", "", *flight_summary(rows), "", "### Eligible foci only", ""]
    if len(good) == len(rows):
        lines.append("All paired cases have eligible foci, so this comparison gives the same results.")
    else:
        lines.extend(flight_summary(good))
    lines.extend(["", "### Two new training areas", "",
                  *flight_summary([row for row in rows if row["activation_id"] in NEW_AREAS]), ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flights", type=Path, required=True)
    parser.add_argument("--check", type=Path, required=True)
    args = parser.parse_args()
    atomic_write(args.flights / "summary.md", summarize(args.flights, read_json_object(args.check)))


if __name__ == "__main__":
    main()
