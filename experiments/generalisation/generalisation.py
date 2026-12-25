"""Folds, flights and verdict of docs/GENERALISATION_PLAN.md (D-126).

    generalisation.py fires FOLD                                  the two fires that a fold leaves out
    generalisation.py check --out DIR FOLD... [--updates 250]     nothing left out reached a fold, and its files belong together
    generalisation.py evaluate --runs RUNS --out DIR [--workers 9]
    generalisation.py score --rows ROWS.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from pandion.headline_eval import _evaluate_row, _file_info
from pandion.identity import incident_group
from pandion.policy_artifact import execution_provenance, file_hash, inference_config
from pandion.viewer import strip_local_paths

FAMILY = "geographic-multi-ignition-family-d73-20261006"
IMAGERY = "geographic-imagery-s2-d73-px4-20261006"
PUBLISHED = {"d107_seed42": "v1.pt", "d107_seed43": "v2.pt", "d107_seed44": "v3.pt"}
FOLDS = {1: ("EMSR538", "EMSR898"), 2: ("EMSR375", "EMSR704"), 3: ("EMSR522", "EMSR597"),
         4: ("EMSR900", "EMSR583"), 5: ("EMSR458", "EMSR578")}
FOLD_OF = {fire: fold for fold, fires in FOLDS.items() for fire in fires}
SELECTION = {"EMSR457", "EMSR632", "EMSR719", "EMSR892"}
NEVER_TRAINED = {"EMSR837"} | SELECTION
UPDATES = 250
RULES = {"direct_attack": ("blind_hold_aware_heuristic", "burning_only"), "fair_rule": ("blind_hold_aware_heuristic", None)}
MAP_KEYS = {"learned_speed": "learned_spread.npz", "learned_hold": "learned_hold.npz", "learned_burn": "learned_arrival.npz"}
DIFFICULT_HA, RESAMPLES = 50.0, 10_000
FOLD_CASES = {1: 49, 2: 46, 3: 47, 4: 44, 5: 44}  # difficult cases that each fold leaves out
DIFFICULT_CASES = sum(FOLD_CASES.values())


def check_fold(fold: int, report: dict, maps: dict) -> None:
    """The fires of the fold, EMSR837 and the selection fires must be absent from the training, and the fold's from the maps."""
    trained = {incident_group(row["activation_id"]) for row in report["dataset"]["splits"]["development"]}
    leaked = trained & (set(FOLDS[fold]) | NEVER_TRAINED)
    if leaked or len(trained) != 22:
        raise ValueError(f"fold {fold}: trained on {len(trained)} fires, among them {sorted(leaked)}")
    if set(maps["excluded"]) != set(FOLDS[fold]) or set(maps["training_fires"]) != trained:
        raise ValueError(f"fold {fold}: the maps were fitted on other fires")
    chosen_by = {incident_group(row["activation_id"]) for row in report["dataset"]["splits"]["selection"]}
    if chosen_by != SELECTION:
        raise ValueError(f"fold {fold}: the checkpoint was chosen on {sorted(chosen_by)}")


def check_files(fold: int, out: Path, updates: int = UPDATES) -> dict:
    """Read a fold, check its fires and that report, weights and maps are the ones written together; returns the report."""
    folder, maps_folder = out / f"fold{fold}", out / f"maps-fold{fold}"
    report = json.loads((folder / "seed42.json").read_text(encoding="utf-8"))
    maps = json.loads((maps_folder / "maps.json").read_text(encoding="utf-8"))
    check_fold(fold, report, maps)
    if report["updates"] != updates or report["seed"] != 42:
        raise ValueError(f"fold {fold}: {report['updates']} updates with seed {report['seed']}")
    if file_hash(folder / "seed42.pt") != report["artifact"]["checkpoint_sha256"]:
        raise ValueError(f"fold {fold}: the weights are not those of the report")
    for key, name in MAP_KEYS.items():
        if not file_hash(maps_folder / name) == maps["sha256"][name] == report["artifact"]["auxiliary_sha256"][key]:
            raise ValueError(f"fold {fold}: {name} is not the map used in training")
    return report


def check_same_training(reports: dict[int, dict]) -> None:
    """Every fold was trained from scratch with the same code and the same settings."""
    code = {fold: report["execution"]["source_sha256"] for fold, report in reports.items()}
    if len(set(code.values())) > 1:
        raise ValueError(f"the folds were trained with different code: {code}")
    for key in ("ppo", "training_settings", "episodes_per_update", "water_model", "fleet_size", "input_mode", "action_mode"):
        if len({json.dumps(report.get(key), sort_keys=True) for report in reports.values()}) > 1:
            raise ValueError(f"the folds were trained with different settings: {key}")
    resumed = [fold for fold, report in reports.items() if report["training_settings"].get("resume_checkpoint_sha256")]
    if resumed:
        raise ValueError(f"folds that started from other weights: {resumed}")


def score(rows: list[dict]) -> dict:
    """Verdict on the difficult cases; every row has a value per fold network (fold1 to fold5) and per rule."""
    needed = ["growth_ha", *(f"fold{fold}" for fold in FOLDS), *RULES]
    broken = [row["scenario_id"] for row in rows if not all(isinstance(row.get(key), (int, float)) and np.isfinite(row[key]) for key in needed)]
    if broken:
        raise ValueError(f"flights without an area: {broken[:5]}")
    if len({row["scenario_id"] for row in rows}) != len(rows):
        raise ValueError("repeated scenarios")
    hard = [row for row in rows if row["growth_ha"] > DIFFICULT_HA]
    fires = sorted({row["fire"] for row in hard})
    if fires != sorted(FOLD_OF) or len(hard) != DIFFICULT_CASES:
        raise ValueError(f"expected {DIFFICULT_CASES} difficult cases in ten fires, not {len(hard)} in {len(fires)}")
    cases = {fold: sum(FOLD_OF[row["fire"]] == fold for row in hard) for fold in FOLDS}
    if cases != FOLD_CASES:
        raise ValueError(f"difficult cases per fold differ from the plan: {cases}")

    def gains(selected: list[dict], reference: str) -> tuple[np.ndarray, np.ndarray]:
        outside = np.array([row[f"fold{FOLD_OF[row['fire']]}"] - row[reference] for row in selected])
        inside = np.array([np.mean([row[f"fold{k}"] for k in FOLDS if k != FOLD_OF[row["fire"]]]) - row[reference] for row in selected])
        return outside, inside

    outside, inside = gains(hard, "direct_attack")
    names = np.array([row["fire"] for row in hard])
    sums = np.array([[outside[names == f].sum(), inside[names == f].sum(), (names == f).sum()] for f in fires])
    pick = sums[np.random.default_rng(0).integers(0, len(fires), (RESAMPLES, len(fires)))].sum(axis=1)
    interval = lambda values: [round(float(v), 2) for v in np.percentile(values, [2.5, 97.5])]
    out, within, loss = pick[:, 0] / pick[:, 2], pick[:, 1] / pick[:, 2], (pick[:, 0] - pick[:, 1]) / pick[:, 2]
    share = float(outside.mean() / inside.mean()) if inside.mean() < 0 else None
    if share is None:
        verdict = "no verdict: the new networks do not repeat the advantage inside their own training"
    elif share >= 0.5 and np.percentile(out, 97.5) < 0:
        verdict = "it generalises"
    elif share < 0.5 and np.percentile(loss, 2.5) > 0:
        verdict = "it memorises"
    else:
        verdict = "not clear"
    result = {"verdict": verdict, "difficult_cases": len(hard), "share_kept": None if share is None else round(share, 3),
              "outside_ha": round(float(outside.mean()), 2), "outside_ci95": interval(out),
              "inside_ha": round(float(inside.mean()), 2), "inside_ci95": interval(within),
              "outside_minus_inside_ha": round(float((outside - inside).mean()), 2), "outside_minus_inside_ci95": interval(loss)}
    if share is not None and (pick[:, 1] < 0).all():
        result["share_kept_ci95"] = interval(pick[:, 0] / pick[:, 1])
    medium = [row for row in rows if 10 < row["growth_ha"] <= DIFFICULT_HA]
    result["by_fire"] = {f: {"cases": int((names == f).sum()), "outside_ha": round(float(outside[names == f].mean()), 2),
                             "inside_ha": round(float(inside[names == f].mean()), 2)} for f in fires}
    result["other"] = {}
    for label, selected, reference in (("growth 10 to 50 ha, minus direct attack", medium, "direct_attack"),
                                       ("difficult, minus the fair rule", hard, "fair_rule")):
        a, b = gains(selected, reference)
        result["other"][label] = {"cases": len(selected), "outside_ha": round(float(a.mean()), 2), "inside_ha": round(float(b.mean()), 2)}
    if all(name in hard[0] for name in PUBLISHED):
        published = [np.mean([row[name] for name in PUBLISHED]) - row["direct_attack"] for row in hard]
        result["other"]["published D-107, difficult, minus direct attack"] = {"cases": len(hard), "ha": round(float(np.mean(published)), 2)}
    return result


def _reports(runs: Path, out: Path) -> dict[str, tuple[dict, dict]]:
    """For each group of networks that share maps: the report with those maps, and its checkpoints."""
    groups, reports = {}, {fold: check_files(fold, out) for fold in FOLDS}
    check_same_training(reports)
    for fold, report in reports.items():
        maps = out / f"maps-fold{fold}"
        groups[f"fold{fold}"] = {**report, **{k: str(maps / v) for k, v in MAP_KEYS.items()}}, {f"fold{fold}": out / f"fold{fold}/seed42.pt"}
    folder = runs / "geographic-free-water-20261126"
    report = json.loads((folder / "v1.json").read_text(encoding="utf-8"))
    groups["d107"] = {**report, **{k: str(folder / v) for k, v in MAP_KEYS.items()}}, {k: folder / v for k, v in PUBLISHED.items()}
    return groups


def _fly_evaluation(runs: Path, out: Path, workers: int) -> dict:
    """Fly every network and rule over all the scenarios of the ten fires, with today's code."""
    from pandion.geographic_ppo import load_geographic_split, with_fleet, with_water_model
    groups = _reports(runs, out)
    settings = [inference_config(report) for report, _ in groups.values()]
    same = [{k: v for k, v in config.items() if k not in MAP_KEYS} for config in settings]
    if any(config != same[0] for config in same):
        raise ValueError("the networks do not share their options")
    scenarios = [s for s in load_geographic_split("development", runs / FAMILY) if incident_group(s["activation_id"]) in FOLD_OF]
    scenarios = with_water_model(with_fleet(scenarios, same[0]["fleet_size"]), same[0]["water_model"])
    rows = {s["scenario_id"]: {"scenario_id": s["scenario_id"], "fire": incident_group(s["activation_id"]),
                               "initial_ha": float(np.sum(s["fire"]["burn_mask"]))} for s in scenarios}
    items = [(report, runs / IMAGERY, checkpoints, scenario, RULES if name == "d107" else {})
             for scenario in scenarios for name, (report, checkpoints) in groups.items()]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for flown in pool.map(_evaluate_row, items, chunksize=4):
            row = rows[flown["scenario_id"]]
            for key, value in flown.items():
                if row.setdefault(key, value) != value:
                    raise ValueError(f"{row['scenario_id']}: two values of {key}")
    for row in rows.values():
        row["growth_ha"] = row["no_intervention"] - row["initial_ha"]
    return {"execution": execution_provenance(), "script_sha256": file_hash(__file__),
            "checkpoints": {k: _file_info(v) for _, checkpoints in groups.values() for k, v in checkpoints.items()},
            "rows": list(rows.values())}


def _write_json(target: Path, record: dict) -> None:
    partial = target.with_suffix(".json.partial")
    partial.write_text(json.dumps(record, indent=1), encoding="utf-8")
    partial.rename(target)


def evaluate(runs: Path, out: Path, workers: int) -> dict:
    """Write the verdict; the flights are made only if they are not recorded yet."""
    target, verdict = out / "evaluation.json", out / "verdict.json"
    if verdict.exists():
        if target.exists():
            raise ValueError("evaluation.json already exists")
        raise ValueError("verdict.json exists without evaluation.json")
    if target.exists():
        record = json.loads(target.read_text(encoding="utf-8"))
    else:
        record = _fly_evaluation(runs, out, workers)
        _write_json(target, strip_local_paths(record))
    result = score(record["rows"])
    _write_json(verdict, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fires").add_argument("fold", type=int, choices=FOLDS)
    checking = commands.add_parser("check")
    checking.add_argument("folds", type=int, nargs="+", choices=FOLDS)
    checking.add_argument("--out", type=Path, required=True)
    checking.add_argument("--updates", type=int, default=UPDATES, help="length of a rehearsal")
    flying = commands.add_parser("evaluate")
    flying.add_argument("--runs", type=Path, default=Path("runs"))
    flying.add_argument("--out", type=Path, required=True)
    flying.add_argument("--workers", type=int, default=9)
    commands.add_parser("score").add_argument("--rows", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "fires":
            print(*FOLDS[args.fold])
        elif args.command == "check":
            reports = {fold: check_files(fold, args.out, args.updates) for fold in args.folds}
            check_same_training(reports)
            for fold in reports:
                print(f"fold {fold}: {' and '.join(FOLDS[fold])} absent from the training and the maps; weights and maps match the report")
        elif args.command == "evaluate":
            print(json.dumps(evaluate(args.runs, args.out, args.workers), indent=1))
        else:
            print(json.dumps(score(json.loads(args.rows.read_text())["rows"]), indent=1))
    except ValueError as error:
        raise SystemExit(" ".join(str(error).splitlines())) from None


if __name__ == "__main__":
    main()
