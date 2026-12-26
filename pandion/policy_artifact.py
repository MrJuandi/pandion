"""Verified checkpoint/report binding and shared geographic inference loading."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import file_digest, sha256
from math import isfinite
import importlib.metadata
import json
from pathlib import Path, PureWindowsPath
import platform
import subprocess
from tempfile import TemporaryDirectory
from typing import Any

from .identity import content_hash

SCHEMA_VERSION = "nightjar-policy-artifact-0.1"
REPORT_SCHEMAS = {f"nightjar-geographic-ppo-{kind}-0.1" for kind in ("smoke", "train", "selection", "eval")}


def _finite_float(value: str) -> float:
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"non-finite JSON number {value}")
    return number


def read_json_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"), parse_float=_finite_float, parse_constant=_finite_float)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def local_filename(name: str, source: Path | str) -> str:
    if (not isinstance(name, str) or not name or name in (".", "..") or "\x00" in name
            or "/" in name or "\\" in name or PureWindowsPath(name).drive):
        raise ValueError(f"{source}: invalid local filename {name!r}")
    return name


def check_new_directory(path: Path, error=FileExistsError) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise error(f"Refusing to mix with existing data in {path}; output must be new or empty")


@contextmanager
def staged_directory(path: Path):
    """Fill a hidden sibling folder and give it its final name only when the block ends well."""
    check_new_directory(path)
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}-") as temporary:
        stage = Path(temporary) / path.name
        stage.mkdir()
        yield stage
        check_new_directory(path)
        stage.replace(path)


@contextmanager
def staged_file(path: Path):
    """Write a hidden sibling and rename it over ``path`` only when the block ends well."""
    if path.is_dir():
        raise IsADirectoryError(f"{path}: expected an output file")
    if path.exists() and not path.is_file():  # a pipe or /dev/stdout cannot be replaced
        yield path
        return
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}-") as temporary:
        stage = Path(temporary) / path.name
        yield stage
        stage.replace(path)


def atomic_write(path: Path, payload: str | bytes) -> None:
    with staged_file(path) as stage:
        if isinstance(payload, bytes):
            stage.write_bytes(payload)
        else:
            stage.write_text(payload, encoding="utf-8")


class OutputAliasError(ValueError):
    """The destination names an input file."""


def protect_inputs(output: Path | None, *inputs: Path | str | None) -> None:
    """Reject an output that names the same file as an input."""
    if output is None:
        return
    target = output.resolve()
    existing = target.exists()
    for source in inputs:
        if source is not None:
            path = Path(source).resolve()
            if target == path or (existing and path.exists() and target.samefile(path)):
                raise OutputAliasError(f"{output}: output would overwrite input {source}")


def protect_cli_inputs(parser, output: Path | None, *inputs: Path | str | None) -> None:
    """``protect_inputs`` as a command-line error."""
    try:
        protect_inputs(output, *inputs)
    except OutputAliasError as exc:
        parser.error(str(exc))


def write_with_companion(primary: Path, payload: str | bytes, companion: Path, content: str) -> None:
    """Publish the primary last and restore the companion if publication raises."""
    companion = companion.resolve()
    if companion.is_dir():
        raise ValueError(f"{companion}: expected an output file")
    previous = companion.read_bytes() if companion.exists() else None
    secondary = content.encode()
    try:
        with staged_file(primary) as stage:
            stage.write_bytes(payload.encode() if isinstance(payload, str) else payload)
            atomic_write(companion, secondary)
    except BaseException:
        if companion.is_file() and companion.read_bytes() == secondary:
            if previous is None:
                companion.unlink()
            elif previous != secondary:
                atomic_write(companion, previous)
        raise


def file_hash(path: Path | str) -> str:
    with Path(path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _auxiliary_paths(config: dict) -> dict[str, str]:
    return {key: str(value) for key, value in config.items() if key.startswith("learned_") and value}


def execution_provenance() -> dict:
    root = Path(__file__).resolve().parent
    source = {p.name: file_hash(p) for p in sorted(root.glob("*.py"))}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    packages = {}
    for name in ("torch", "numpy", "pyretechnics"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"source_sha256": content_hash(source), "source_files": source, "commit": commit,
            "python": platform.python_version(), "packages": packages}


def inference_config(report: dict) -> dict:
    if not isinstance(report, dict):
        raise ValueError("training report must be an object")
    recurrent = report.get("recurrent")
    if not isinstance(recurrent, bool):
        raise ValueError("training report must specify recurrent configuration")
    input_mode = report.get("input_mode", "legacy")
    action_mode = report.get("action_mode", "tactical")
    fleet_size = report.get("fleet_size", 1)
    if input_mode not in ("legacy", "image", "cells") or action_mode not in ("tactical", "spatial", "parametric", "frontier"):
        raise ValueError("unsupported policy input/action configuration")
    if isinstance(fleet_size, bool) or not isinstance(fleet_size, int) or fleet_size < 1:
        raise ValueError("invalid policy fleet_size")
    for key in ("include_ros", "include_thermal", "slot_features", "skip_forced"):
        if report.get(key) is not None and not isinstance(report[key], bool):
            raise ValueError(f"{key} must be boolean")
    ppo = report.get("ppo", {})
    distances = report.get("drop_distances")
    if not isinstance(ppo, dict) or (distances is not None and not isinstance(distances, (list, tuple))):
        raise ValueError("invalid PPO or drop_distances configuration")
    inference = {"input_mode": input_mode, "action_mode": action_mode, "recurrent": recurrent,
                 "fleet_size": fleet_size, "include_ros": report.get("include_ros", False),
                 "include_thermal": report.get("include_thermal", False),
                 "slot_features": report.get("slot_features"),
                 "skip_forced": report.get("skip_forced", ppo.get("skip_forced")),
                 "imagery_dir": report.get("imagery_dir"),
                 "drop_distances": list(report.get("drop_distances") or [0])}
    # Other optional keys appear only when enabled, preserving older bindings.
    if report.get("action_features"):
        inference["action_features"] = True
    if report.get("action_skip"):
        inference["action_skip"] = True
    if report.get("measured_intensity"):
        inference["measured_intensity"] = True
    if report.get("team", "one") not in ("one", "separate") or not isinstance(report.get("blind_team", False), bool):
        raise ValueError("team must be one or separate, and blind_team boolean")
    if report.get("team") == "separate":
        inference["team"] = "separate"
    if report.get("blind_team"):
        inference["blind_team"] = True
    if not isinstance(report.get("target_state", False), bool):
        raise ValueError("target_state must be boolean")
    if report.get("target_state"):
        inference["target_state"] = True
    for key in ("learned_speed", "learned_hold", "learned_burn"):
        if report.get(key):
            inference[key] = report[key]
    if report.get("water_model"):
        water_model = report["water_model"]
        if not isinstance(water_model, dict):
            raise ValueError("water_model must be an object")
        if "burning_cells" in water_model and not isinstance(water_model["burning_cells"], bool):
            raise ValueError("water_model.burning_cells must be boolean")
        cap = water_model.get("max_stacked_drops")
        if cap is not None and (type(cap) is not int or cap < 1):
            raise ValueError("water_model.max_stacked_drops must be a positive integer or null")
        inference["water_model"] = water_model
        if action_mode == "frontier" and water_model.get("burning_cells"):
            from .parametric_actions import MAX_BURNING_FRONTIER
            if report.get("frontier_ceiling") != MAX_BURNING_FRONTIER:
                raise ValueError("unsupported burning frontier ceiling")
            inference["frontier_ceiling"] = report["frontier_ceiling"]
    return inference


def write_report(report: dict, report_path: Path, checkpoint: Path | None = None, *, attach_sidecar: bool = True,
                 bind_best: bool = True) -> None:
    """Bind newly written reports to weights; keep checkpoint tensor format intact.

    ``bind_best=False`` when this run selected no ``.best`` weights: a file of an earlier run may be there."""
    report["execution"] = execution_provenance()
    imagery = report.get("imagery_dir")
    if imagery:
        sources = Path(imagery) / "sources.json"
        if sources.is_file():
            report.setdefault("dataset", {})["imagery_content_sha256"] = content_hash(read_json_object(sources))
    if checkpoint is not None and checkpoint.is_file():
        config = inference_config(report)
        artifact = {"schema_version": SCHEMA_VERSION,
                    "checkpoint_sha256": file_hash(checkpoint),
                    "inference": config}
        aux = _auxiliary_paths(config)
        if aux:
            artifact["auxiliary_sha256"] = {key: file_hash(path) for key, path in aux.items()}
        best_checkpoint = Path(f"{checkpoint}.best")
        if bind_best and best_checkpoint.is_file():
            artifact["best_checkpoint_sha256"] = file_hash(best_checkpoint)
        report["artifact"] = artifact
    payload = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    if checkpoint is None or "artifact" not in report:
        atomic_write(report_path, payload)
        return
    sidecar_path = Path(str(checkpoint) + ".artifact.json")
    protect_inputs(report_path, checkpoint, sidecar_path, *_auxiliary_paths(report).values())
    if not attach_sidecar:
        atomic_write(report_path, payload)
        return
    sidecar = {**report["artifact"], "checkpoint": str(checkpoint.resolve()),
               "report": str(report_path.resolve()), "report_sha256": sha256(payload).hexdigest()}
    _publish_report(report_path, payload, sidecar_path, sidecar)


def _publish_report(path: Path, payload: bytes, sidecar_path: Path, binding: dict) -> None:
    """Replace a report and its sidecar so that a process killed at any point leaves a pair that verifies.

    While the report is replaced, the sidecar holds the old binding and, under ``pending``, the new one."""
    if sidecar_path.is_dir():
        raise ValueError(f"{sidecar_path}: expected an output file")
    try:
        previous = read_json_object(sidecar_path)
    except (FileNotFoundError, ValueError):
        previous = None
    if previous is not None:
        pending = previous.pop("pending", None)
        if isinstance(pending, dict) and isinstance(pending.get("report"), str):
            candidate = Path(pending["report"])  # an earlier writer was killed after replacing it
            if candidate.is_file() and file_hash(candidate) == pending.get("report_sha256"):
                previous = pending
        atomic_write(sidecar_path, json.dumps({**previous, "pending": binding}, indent=2, allow_nan=False) + "\n")
    atomic_write(path, payload)
    atomic_write(sidecar_path, json.dumps(binding, indent=2, allow_nan=False) + "\n")


def verify_binding(checkpoint: Path, report_path: Path, report: dict) -> bool:
    """Validate weights and any exact-report sidecar without importing torch."""
    artifact = report.get("artifact")
    digest = file_hash(checkpoint)
    if artifact is not None and not isinstance(artifact, dict):
        raise ValueError(f"{report_path}: checkpoint binding must be an object")
    if artifact:
        bound = artifact.get("inference")
        config = inference_config(report)
        # Older bindings implied a zero-cell distance when the field was absent.
        if (artifact.get("schema_version") != SCHEMA_VERSION
                or artifact.get("checkpoint_sha256") != digest
                or not isinstance(bound, dict)
                or {"drop_distances": [0], **bound} != config):
            raise ValueError(f"{report_path}: checkpoint/report binding mismatch for {checkpoint}")
        aux_hashes = artifact.get("auxiliary_sha256")
        if aux_hashes is not None:
            aux = _auxiliary_paths(config)
            if not isinstance(aux_hashes, dict) or set(aux_hashes) != set(aux):
                raise ValueError("checkpoint/report auxiliary binding mismatch")
            for key, expected_digest in aux_hashes.items():
                path = Path(aux[key])
                if not path.is_file() or file_hash(path) != expected_digest:
                    raise ValueError(f"auxiliary weights {key} binding mismatch: {path}")
    sidecar_path = Path(str(checkpoint) + ".artifact.json")
    if sidecar_path.exists():
        sidecar = read_json_object(sidecar_path)
        # Evaluation reports are separate consumers of the training artifact;
        # writing/reading them must not replace its original report binding.
        evaluation = report.get("schema_version") == "nightjar-geographic-ppo-eval-0.1"
        report_digest = None if evaluation else file_hash(report_path)
        if not any(isinstance(binding, dict) and binding.get("checkpoint_sha256") == digest
                   and (evaluation or binding.get("report_sha256") == report_digest)
                   for binding in (sidecar, sidecar.get("pending"))):
            raise ValueError(f"{sidecar_path}: checkpoint sidecar/report binding mismatch for {report_path}")
    return bool(artifact)


def load_policy_artifact(checkpoint: Path, report_path: Path, scenarios: list[dict], *,
                         imagery_dir: Path | None = None, device: str = "cpu",
                         skip_forced: bool | None = None) -> tuple[Any, dict]:
    """Validate dataset/report identity before constructing a model or reading weights."""
    report = read_json_object(report_path)
    if report.get("schema_version") not in REPORT_SCHEMAS:
        raise ValueError(f"{report_path}: workspace requires a geographic report with dataset provenance")
    training_dataset = report.get("dataset", {})
    if report["schema_version"] == "nightjar-geographic-ppo-eval-0.1":
        training_dataset = report.get("training_artifact", {}).get("dataset", training_dataset)
    splits = training_dataset.get("splits") if isinstance(training_dataset, dict) else None
    entries = splits.get("development", []) if isinstance(splits, dict) else []
    if (not isinstance(entries, list) or not entries or any(not isinstance(item, dict)
            or not isinstance(item.get("scenario_id"), str) or not isinstance(item.get("scenario_hash"), str) for item in entries)):
        raise ValueError(f"{report_path}: invalid training membership or report does not match the verified development family")
    config = inference_config(report)
    from .geographic_ppo import with_fleet, with_water_model, build_policy_model
    configured = with_water_model(with_fleet(scenarios, config["fleet_size"]), config.get("water_model", {}))
    available = {s["scenario_id"]: s["scenario_hash"] for s in configured}
    if not entries or len({e.get("scenario_id") for e in entries}) != len(entries) or any(
            available.get(e.get("scenario_id")) != e.get("scenario_hash") for e in entries):
        raise ValueError(f"{report_path}: training report does not match the verified development family")
    digest = file_hash(checkpoint)
    artifact = report.get("artifact")
    verify_binding(checkpoint, report_path, report)
    import torch
    from pickle import UnpicklingError

    try:
        state = torch.load(checkpoint, weights_only=True, map_location=device)
    except (EOFError, RuntimeError, ValueError, UnpicklingError) as exc:
        raise ValueError(f"{checkpoint}: invalid checkpoint: {exc}") from exc
    if not isinstance(state, dict) or any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError(f"{checkpoint}: expected a checkpoint tensor state dictionary")
    if any(value.isnan().any() for value in state.values()):
        raise ValueError(f"{checkpoint}: the weights contain NaN")
    warnings = []
    if not artifact:
        warnings.append("Legacy weights: checkpoint/report association is caller supplied, not historically verified.")
    aux = _auxiliary_paths(config)
    if not aux:
        auxiliary_inputs = None
    elif artifact and artifact.get("auxiliary_sha256"):
        auxiliary_inputs = "verified"
    else:
        auxiliary_inputs = "unverified"
        warnings.append("Auxiliary learned weights have no recorded digests; their contents are unverified.")
    if config["slot_features"] is None:
        # Old reports omitted this flag; the parametric head shape distinguishes it.
        weight = state.get("slot_actor_head.0.weight")
        # Standard width=32, recurrent/nonrecurrent head=128: base input is 161.
        config["slot_features"] = bool(weight is not None and weight.shape[1] > 161)
        if weight is not None:
            warnings.append("slot_features reconstructed from legacy checkpoint architecture.")
    if skip_forced is not None:
        if artifact and skip_forced != config["skip_forced"]:
            raise ValueError("skip_forced override conflicts with bound inference configuration")
        config["skip_forced"] = skip_forced
    if config["skip_forced"] is None:
        config["skip_forced"] = False
        warnings.append("Legacy report omitted skip_forced; using False. Supply an explicit override if needed.")
    image_path = imagery_dir or (Path(config["imagery_dir"]) if config["imagery_dir"] else None)
    if config["input_mode"] == "image" and image_path is None:
        raise ValueError("image policy requires imagery_dir")
    if image_path is not None and config["input_mode"] == "image":
        manifest = image_path / "sources.json"
        expected = report.get("dataset", {}).get("imagery_content_sha256")
        if expected and content_hash(read_json_object(manifest)) != expected:
            raise ValueError("imagery manifest content differs from training report")
    member_ids = {e["scenario_id"] for e in entries}
    scenario = next(s for s in configured if s["scenario_id"] in member_ids)
    model = build_policy_model(scenario, **{k: config[k] for k in
                               ("input_mode", "action_mode", "recurrent", "include_ros", "include_thermal", "slot_features")},
                               imagery_dir=image_path,
                               drop_distances=tuple(config["drop_distances"]),
                               action_features=bool(config.get("action_features", False)),
                               **({"action_skip": True} if config.get("action_skip") else {}),
                               **{key: config[key] for key in ("team", "blind_team", "target_state") if key in config},
                               measured_intensity=bool(config.get("measured_intensity", False)),
                               learned_speed=config.get("learned_speed"),
                               learned_hold=config.get("learned_hold"), learned_burn=config.get("learned_burn"))
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:
        raise ValueError(f"checkpoint architecture does not match report: {exc}") from exc
    model.to(device).eval()
    model._pandion_inference = {**config, "imagery_dir": image_path, "device": device}
    if report.get("execution", {}).get("source_sha256") and report["execution"]["source_sha256"] != execution_provenance()["source_sha256"]:
        warnings.append("Current source differs from the report; this is inference under the current simulator version.")
    info = {"label": "Geographic PPO", "seed": report.get("selected_seed", report.get("seed")),
            "updates": report.get("updates"), "status": "Exploratory training",
            "checkpoint_sha256": digest, "report_sha256": file_hash(report_path),
            "checkpoint_report_binding": "verified" if artifact else "caller_supplied_legacy",
            "auxiliary_inputs": auxiliary_inputs,
            "inference": {**config, "imagery_dir": str(image_path) if image_path else None},
            "dataset": training_dataset, "execution": report.get("execution"), "warnings": warnings}
    return model, info
