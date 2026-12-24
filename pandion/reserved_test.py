"""Fly and score the reserved test of docs/RESERVED_TEST.md (D-124).

``rehearse`` flies the 312 unseen scenarios and checks that their published means come back. ``open`` flies the
reserved split, once, and needs a rehearsal made with the same code. ``score`` rebuilds the verdict from stored rows.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from multiprocessing import get_context
from pathlib import Path
import subprocess

import numpy as np

from .headline_eval import _evaluate_row, _file_info
from .policy_artifact import execution_provenance, file_hash, inference_config
from .viewer import strip_local_paths

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "experiments" / "headline-d107"
FAMILY = "geographic-multi-ignition-family-d73-20261006"
IMAGERY = "geographic-imagery-s2-d73-px4-20261006"
NETWORKS = "geographic-free-water-20261126"
OPENING = "reserved-test-d107"
SEEDS = {"seed42": "v1.pt", "seed43": "v2.pt", "seed44": "v3.pt"}
RULES = {"fair_rule": ("blind_hold_aware_heuristic", None),
         "direct_attack": ("blind_hold_aware_heuristic", "burning_only"),
         "hold_aware_burning_only": ("hold_aware_heuristic", "burning_only")}
CONTROLLERS = (*RULES, "heuristic", "no_intervention")
PUBLISHED = {"fair_rule": "fair_rule", "direct_attack": "fair_rule_burning_only", "heuristic": "heuristic",
             "hold_aware_burning_only": "hold_aware_burning_only", "no_intervention": "no_intervention"}
RESERVED_SHAPE = {"EMSR592": 12, "EMSR600": 12}
PERCENTILE, RESAMPLES, MARGIN_HA = 99, 10_000, 1.0


def base_configuration(scenario_id: str) -> str:
    """The configuration shared by the ignition variants ``-mfNN`` of a scenario."""
    base, separator, _ = scenario_id.rpartition("-mf")
    if not separator:
        raise ValueError(f"not an ignition variant: {scenario_id!r}")
    return base


def upper_limit(diff: np.ndarray, rows: list[dict]) -> float:
    """99th percentile of the bootstrap mean, drawing base configurations with replacement inside each fire."""
    groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row, value in zip(rows, diff, strict=True):
        groups[row["activation_id"]][base_configuration(row["scenario_id"])].append(float(value))
    rng = np.random.default_rng(0)
    total, count = np.zeros(RESAMPLES), np.zeros(RESAMPLES)
    for fire in sorted(groups):
        configurations = [groups[fire][key] for key in sorted(groups[fire])]
        sums, sizes = np.array([sum(c) for c in configurations]), np.array([len(c) for c in configurations])
        pick = rng.integers(0, len(sums), (RESAMPLES, len(sums)))
        total += sums[pick].sum(axis=1)
        count += sizes[pick].sum(axis=1)
    return float(np.percentile(total / count, PERCENTILE))


def score(rows: list[dict]) -> dict:
    """Apply the criterion; the sentence is the one docs/RESERVED_TEST.md allows for the result."""
    rows = sorted(rows, key=lambda row: row["scenario_id"])
    if not rows or len({row["scenario_id"] for row in rows}) != len(rows):
        raise ValueError("rows must have unique, nonempty scenario IDs")
    failed = {row["scenario_id"]: row["error"] for row in rows if "error" in row}
    if failed:
        return {"n": len(rows), "failed_flights": failed, "primary": False, "not_worse_than_direct_attack": None,
                "better_than_direct_attack": None,
                "sentence": "The criterion is not met: a controller failed on at least one scenario"}
    fires = np.array([row["activation_id"] for row in rows])
    columns = {key: np.array([row[key] for row in rows], dtype=float) for key in (*CONTROLLERS, *SEEDS)}
    if not all(np.isfinite(values).all() for values in columns.values()):
        raise ValueError("burned areas must be finite")
    policy = np.mean([columns[seed] for seed in SEEDS], axis=0)
    names = sorted(set(fires))

    def split(values: np.ndarray) -> dict:
        return {"all": float(values.mean()), **{name: float(values[fires == name].mean()) for name in names}}

    against = {}
    for rule in CONTROLLERS:
        diff = policy - columns[rule]
        against[rule] = {"mean": split(diff), "upper_limit": upper_limit(diff, rows),
                         "per_seed": {seed: float((columns[seed] - columns[rule]).mean()) for seed in SEEDS},
                         "better_equal_worse": [int((diff < 0).sum()), int((diff == 0).sum()), int((diff > 0).sum())]}

    def better(rule: str) -> bool:
        return against[rule]["upper_limit"] < 0 and all(against[rule]["mean"][name] < 0 for name in names)

    primary = better("fair_rule")
    not_worse = against["direct_attack"]["upper_limit"] < MARGIN_HA if primary else None
    direct = better("direct_attack") if not_worse else None
    mean = against["fair_rule"]["mean"]["all"]
    if primary:
        sentence = (f"On two reserved fires, opened once, the policy burned {-mean:.2f} ha less than the rule with the "
                    "same information")
        if -mean < 1:
            sentence += "; the difference is small"
        sentence += ("; it is not worse than direct attack alone by more than 1 ha" if not_worse
                     else "; the test does not show that it matches direct attack alone")
        if direct:
            sentence += "; it burned less than direct attack alone"
    elif mean < 0:
        sentence = "The advantage over the fair rule was not confirmed on the reserved fires"
    else:
        sentence = "The advantage over the fair rule did not hold on the reserved fires"
    return {"n": len(rows), "primary": primary, "not_worse_than_direct_attack": not_worse, "better_than_direct_attack": direct,
            "sentence": sentence, "burned_ha": {"policy": split(policy), **{key: split(columns[key]) for key in columns}},
            "policy_minus": against}


def check_reserved_shape(items: list[dict]) -> None:
    """The split must be the one described in the document: 12 scenarios a fire, four configurations of three variants."""
    variants: dict[tuple[str, str], int] = defaultdict(int)
    for item in items:
        variants[item["activation_id"], base_configuration(item["scenario_id"])] += 1
    fires = {fire: sum(n for (name, _), n in variants.items() if name == fire) for fire, _ in variants}
    if fires != RESERVED_SHAPE or len(variants) != 8 or set(variants.values()) != {3}:
        raise ValueError(f"unexpected reserved split: {fires}, {len(variants)} configurations")


def differences_from_published(result: dict, expected: dict) -> list[str]:
    """Rounded means of the rehearsal that differ from the published summary of the unseen scenarios."""
    published = expected["holdout"]
    pairs = [("n", result["n"], published["n"])]
    if "burned_ha" in result:
        pairs.append(("policy", round(result["burned_ha"]["policy"]["all"], 2), published["free_water"]["policy"]))
        for ours, theirs in PUBLISHED.items():
            pairs.append((ours, round(result["burned_ha"][ours]["all"], 2), published["references"][theirs]))
            for seed, value in published["free_water"][f"per_seed_minus_{theirs}"].items():
                pairs.append((f"{seed} minus {ours}", round(result["policy_minus"][ours]["per_seed"][seed], 2), value))
    else:
        pairs.append(("failed flights", len(result["failed_flights"]), 0))
    return [f"{name}: {got} instead of {want}" for name, got, want in pairs if got != want]


def verify_inputs(runs: Path) -> None:
    """Check every file of the D-107 package against its recorded hash."""
    wrong = []
    for line in (PACKAGE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        path = runs / name.lstrip("*")
        if not path.is_file() or file_hash(path) != expected:
            wrong.append(name)
    if wrong:
        raise ValueError("missing or different input files: " + ", ".join(wrong))


def _git(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(ROOT), *arguments], capture_output=True, text=True, check=False)


def merged_commit() -> str:
    """The current commit, refusing changes that are not committed or not merged into origin/main."""
    status, head = _git("status", "--porcelain"), _git("rev-parse", "HEAD")
    if status.returncode or head.returncode:
        raise ValueError("the reserved split is opened from a Git checkout")
    if status.stdout.strip():
        raise ValueError("the checkout has uncommitted changes")
    if _git("merge-base", "--is-ancestor", "HEAD", "origin/main").returncode:
        raise ValueError("the current commit is not merged into origin/main")
    return head.stdout.strip()


def _fly_row(item: tuple) -> dict:
    """One scenario with every controller. A controller that fails is a result; a machine fault stops the run."""
    try:
        return _evaluate_row(item)
    except (MemoryError, OSError):
        raise
    except Exception as exc:
        return {**{key: item[3][key] for key in ("scenario_id", "activation_id")}, "error": f"{type(exc).__name__}: {exc}"}


def fly(runs: Path, scenarios: list[dict], workers: int) -> list[dict]:
    """Fly every controller on every scenario; nothing is reported before all of them finish."""
    from .geographic_ppo import with_fleet, with_water_model

    networks = runs / NETWORKS
    report = json.loads((networks / "v1.json").read_text(encoding="utf-8"))
    report.update({key: str(networks / Path(report[key]).name)
                   for key in ("learned_speed", "learned_hold", "learned_burn") if report.get(key)})
    config = inference_config(report)
    scenarios = with_water_model(with_fleet(scenarios, config["fleet_size"]), config.get("water_model", {}))
    checkpoints = {seed: networks / name for seed, name in SEEDS.items()}
    items = [(report, runs / IMAGERY, checkpoints, scenario, RULES) for scenario in scenarios]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        return list(pool.map(_fly_row, items))


def _write(path: Path, value: dict) -> None:
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(strip_local_paths(value), indent=1), encoding="utf-8")
    partial.replace(path)


def _provenance(runs: Path) -> dict:
    return {"flown_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "execution": execution_provenance(),
            "inputs": _file_info(PACKAGE / "SHA256SUMS"),
            "checkpoints": {seed: _file_info(runs / NETWORKS / name) for seed, name in SEEDS.items()}}


def rehearse(runs: Path, output: Path, workers: int) -> dict:
    """Fly the unseen scenarios (EMSR837 and EMSR590) and compare them with the published summary."""
    from .geographic_ppo import load_geographic_split

    if output.exists():
        raise ValueError(f"{output.name} already exists")
    verify_inputs(runs)
    scenarios = [scenario for split, fire in (("development", "EMSR837"), ("validation", "EMSR590"))
                 for scenario in load_geographic_split(split, runs / FAMILY)
                 if scenario["activation_id"].partition("_")[0] == fire]
    rows = fly(runs, scenarios, workers)
    result = score(rows)
    del result["sentence"]                          # the sentences are about the reserved fires
    expected = json.loads((PACKAGE / "expected-summary.json").read_text(encoding="utf-8"))
    differences = differences_from_published(result, expected)
    record = {"set": "unseen", **_provenance(runs),
              "reproduces_published": not differences, "differences": differences,
              "result": result, "rows": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    _write(output, record)
    return record


def open_reserved(runs: Path, rehearsal: Path, workers: int, restart_reason: str | None = None) -> dict:
    """Fly the reserved split. Refuses a second opening; a run stopped by a technical fault needs a recorded reason."""
    from .geographic_ppo import load_geographic_split

    output_dir = runs / OPENING                    # fixed, so that another folder cannot hide an opening
    opened, result_path = output_dir / "OPENED.json", output_dir / "result.json"
    if result_path.exists() or (output_dir / "rows.json").exists():
        raise ValueError("the reserved split was already flown: score its rows.json, never fly it again")
    if opened.exists() and not restart_reason:
        raise ValueError("a previous opening did not finish: give the technical fault with --restart-reason")
    if restart_reason and not opened.exists():
        raise ValueError("--restart-reason is only for an opening that did not finish")
    commit = merged_commit()
    previous = json.loads(rehearsal.read_text(encoding="utf-8"))
    if previous.get("set") != "unseen" or not previous.get("reproduces_published"):
        raise ValueError("the rehearsal does not reproduce the published means")
    execution = execution_provenance()
    if any(previous["execution"][key] != execution[key] for key in ("source_sha256", "packages", "python")):
        raise ValueError("the code or its packages changed after the rehearsal: rehearse again")
    verify_inputs(runs)
    scenarios = load_geographic_split("reserved", runs / FAMILY)
    check_reserved_shape(scenarios)
    output_dir.mkdir(parents=True, exist_ok=True)
    starts = json.loads(opened.read_text(encoding="utf-8"))["starts"] if opened.exists() else []
    starts.append({"at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": commit,
                   "source_sha256": execution["source_sha256"], "restart_reason": restart_reason})
    if any(start["source_sha256"] != starts[0]["source_sha256"] for start in starts):
        raise ValueError("a restart must use the code of the first start")
    _write(opened, {"starts": starts})
    rows = fly(runs, scenarios, workers)
    _write(output_dir / "rows.json", {"rows": rows})
    record = {"set": "reserved", "commit": commit, **_provenance(runs), "rehearsal": _file_info(rehearsal),
              "rows_file": _file_info(output_dir / "rows.json"), "starts": starts, "result": score(rows)}
    _write(result_path, record)
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    rehearsal = commands.add_parser("rehearse", help="Fly the 312 unseen scenarios and compare with the published means")
    rehearsal.add_argument("--output", type=Path, required=True)
    opening = commands.add_parser("open", help="Fly the reserved split; this can be done once")
    opening.add_argument("--rehearsal", type=Path, required=True, help="Output of rehearse, made with this same code")
    opening.add_argument("--once", action="store_true", help="Required: confirms that the split is being opened for good")
    opening.add_argument("--restart-reason", help="Technical fault that stopped a previous opening before its result")
    for command in (rehearsal, opening):
        command.add_argument("--runs", type=Path, default=Path("runs"), help="Folder with the files of SHA256SUMS")
        command.add_argument("--workers", type=int, default=1)
    scoring = commands.add_parser("score", help="Score stored rows again, without flying")
    scoring.add_argument("--rows", type=Path, required=True)
    args = parser.parse_args(argv)
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be positive")
    if args.command == "open" and not args.once:
        parser.error("the reserved split can only be opened once: add --once to confirm")
    try:
        if args.command == "rehearse":
            record = rehearse(args.runs, args.output, args.workers)
            print(json.dumps({key: record[key] for key in ("reproduces_published", "differences", "result")}, indent=1))
            if record["differences"]:
                raise SystemExit(1)
        elif args.command == "open":
            print(json.dumps(open_reserved(args.runs, args.rehearsal, args.workers, args.restart_reason)["result"], indent=1))
        else:
            print(json.dumps(score(json.loads(args.rows.read_text(encoding="utf-8"))["rows"]), indent=1))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
