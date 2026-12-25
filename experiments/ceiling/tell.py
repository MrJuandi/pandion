"""Compare the choices of the explained plans with those of the rule. python -m experiments.ceiling.tell --help"""

from __future__ import annotations

import argparse
from math import sqrt
from pathlib import Path
from statistics import fmean, pstdev

from .explain import read_rows

BURNING_ONLY = ("minutes alight", "brightness", "drops already there")


def ranks(changes: list[dict], feature: str) -> list[float]:
    """Rank each burning choice among burning candidates other than the rule target."""
    values = []
    for event in changes:
        chosen = event["chosen"]
        if chosen is None or not chosen["burning"] or chosen[feature] is None:
            continue
        others = [cell[feature] for cell in event["others"] if cell[feature] is not None]
        if len(others) > 1:
            value = chosen[feature]
            values.append(sum((other < value) + 0.5 * (other == value) for other in others) / len(others))
    return values


def summarize(rows: list[dict]) -> str:
    """Group changed choices by their decision index in each pruned flight."""
    lines = []
    for name, lo, hi in (("first 4 decisions", 0, 4), ("decisions 5 to 12", 4, 12), ("later", 12, None)):
        changes = [event for row in rows for event in row["log"][lo:hi] if event["changed"]]
        pairs = [(event["chosen"], event["rule"]) for event in changes if event["chosen"] is not None and event["rule"] is not None]
        waits = sum(event["wait"] for event in changes)
        burning = sum(chosen["burning"] for chosen, _ in pairs)
        lines.append(f"{name}: {len(changes)} changes, waits {waits}, on burning {burning:.0f} of {len(pairs)}")
        both_burning = [(chosen, rule) for chosen, rule in pairs if chosen["burning"] and rule["burning"]]
        example = next((event["chosen"] for event in changes if event["chosen"] is not None), {})
        for feature in example:
            comparable = both_burning if feature in BURNING_ONLY else pairs
            values = [(a[feature], b[feature]) for a, b in comparable if a[feature] is not None and b[feature] is not None]
            feature_ranks = ranks(changes, feature)
            rank = f"{fmean(feature_ranks):.2f} +- {pstdev(feature_ranks) / sqrt(len(feature_ranks)):.2f}" if feature_ranks else "-"
            chosen_mean = f"{fmean(a for a, _ in values):.2f}" if values else "-"
            rule_mean = f"{fmean(b for _, b in values):.2f}" if values else "-"
            higher = sum(a - b > 1e-9 for a, b in values)
            lower = sum(a - b < -1e-9 for a, b in values)
            lines.append(f"  rank {rank:14s} {feature:34s} chosen {chosen_mean:>7s} rule {rule_mean:>7s}  higher in {higher:3d} lower in {lower:3d}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="explained results JSON")
    args = parser.parse_args()
    try:
        rows = list(read_rows(args.input).values())
        summary = summarize(rows)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"{args.input}: {exc}")
    print(summary)


if __name__ == "__main__":
    main()
