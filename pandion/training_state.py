"""Atomic, versioned state for geographic PPO training."""
from contextlib import contextmanager
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .geographic_family import canonical_hash
from .policy_artifact import execution_provenance


SCHEMA_VERSION = "nightjar-geographic-training-state-0.1"


def _file_hash(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def training_identity(options, splits, device):
    """Bind the effective scenario order, inputs, source and numeric runtime."""
    code = execution_provenance()
    runtime = {"device": str(device), "platform": f"{platform.system()}-{platform.machine()}", "python": code["python"],
               **code["packages"], "torch_threads": torch.get_num_threads(),
               "torch_interop_threads": torch.get_num_interop_threads(),
               "matmul_precision": torch.get_float32_matmul_precision(), "mkldnn": torch.backends.mkldnn.enabled,
               "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    if device.type == "cuda":
        runtime.update(cuda=torch.version.cuda, cuda_device=torch.cuda.get_device_name(device),
                       cuda_tf32=torch.backends.cuda.matmul.allow_tf32,
                       cudnn_tf32=torch.backends.cudnn.allow_tf32, cudnn_benchmark=torch.backends.cudnn.benchmark,
                       cudnn_deterministic=torch.backends.cudnn.deterministic)
    if device.type == "mps":
        runtime.update({key: os.environ.get(key) for key in
                        ("PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_FAST_MATH", "PYTORCH_MPS_PREFER_METAL")})
    dataset = {name: canonical_hash([canonical_hash(scenario) for scenario in scenarios])
               for name, scenarios in splits.items()}
    for key in ("learned_speed", "learned_hold", "learned_burn", "scenario_weights", "resume"):
        if options.get(key) is not None:
            dataset[key] = _file_hash(options[key])
    if options["input_mode"] == "image" and options.get("imagery_dir"):
        directory = options["imagery_dir"]
        dataset["imagery_manifest"] = _file_hash(directory / "sources.json")
        sources = json.loads((directory / "sources.json").read_text())["activations"]
        for activation in sorted({s["activation_id"] for scenarios in splits.values() for s in scenarios}):
            source = sources[activation]
            dataset[f"imagery.{activation}"] = canonical_hash([source, _file_hash(directory / source["array"])])
    return {"options": {key: str(value) if isinstance(value, Path) else value for key, value in options.items()},
            "dataset": dataset, "code": code["source_files"], "runtime": runtime}


def capture_rng(device):
    name, keys, position, has_gaussian, cached_gaussian = np.random.get_state()
    accelerator = None
    if device.type == "mps":
        accelerator = torch.mps.get_rng_state()
    elif device.type == "cuda":
        accelerator = torch.cuda.get_rng_state(device)
    return {"python": random.getstate(), "numpy": (name, keys.tolist(), position, has_gaussian, cached_gaussian),
            "torch": torch.get_rng_state(), "accelerator": accelerator}


def restore_rng(state, device):
    random.setstate(state["python"])
    name, keys, position, has_gaussian, cached_gaussian = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gaussian, cached_gaussian))
    torch.set_rng_state(state["torch"])
    if device.type == "mps":
        torch.mps.set_rng_state(state["accelerator"])
    elif device.type == "cuda":
        torch.cuda.set_rng_state(state["accelerator"], device)


def save_atomic(payload, path):
    """Publish a complete file in the same directory as the previous state."""
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.tmp-", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(f"Could not write {path}. Check available disk space and file permissions. {exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class TrainingState:
    def __init__(self, path, every, identity, *, resume):
        self.path, self.every, self.identity = path, every, identity
        self.active = None
        self.continued_from = []
        self.completed_selection = {}
        self.candidate_index = 0
        if resume:
            try:
                with path.open("rb") as stream:
                    saved = torch.load(stream, weights_only=True, map_location="cpu")
            except FileNotFoundError:
                return
            except Exception as exc:
                raise ValueError(f"Cannot read complete training state {path}: {exc}") from exc
            if not isinstance(saved, dict) or saved.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(f"Unsupported training state schema in {path}")
            differences = []
            for group, values in identity.items():
                previous = saved["identity"][group]
                for key in sorted(previous.keys() | values.keys()):
                    if key not in previous or key not in values or previous[key] != values[key]:
                        differences.append(f"{group}.{key} (saved {previous.get(key)!r}, current {values.get(key)!r})")
            if differences:
                raise ValueError("Training state differs from this run:\n  " + "\n  ".join(differences))
            self.active = saved["active"]
            self.completed_selection = saved["completed_selection"]
            self.candidate_index = saved["candidate_index"]
            self.continued_from = saved["continued_from"] + [
                {"candidate_index": self.candidate_index, "update": self.active["update"]}]
            print(f"Continuing candidate {self.candidate_index + 1} after update {self.active['update']} from {path}", flush=True)
        elif path.exists():
            raise ValueError(f"{path} already exists. Add --continue-state to continue it, or move it away to start again.")

    def save(self, active):
        save_atomic({"schema_version": SCHEMA_VERSION, "identity": self.identity, "active": active,
                     "candidate_index": self.candidate_index, "completed_selection": self.completed_selection,
                     "continued_from": self.continued_from}, self.path)

    def report(self):
        return {"continued": bool(self.continued_from), "continued_from": self.continued_from}

    @contextmanager
    def protect_update(self):
        from concurrent.futures.process import BrokenProcessPool

        try:
            yield
        except (BrokenProcessPool, BrokenPipeError, ConnectionResetError, EOFError) as exc:
            raise RuntimeError(f"Rollout worker exited before completing its work. Resume with --continue-state from {self.path}.") from exc
        except FloatingPointError as exc:
            # The same update would fail again, so do not suggest a plain retry.
            raise RuntimeError(f"{exc}. Training stopped; {self.path} keeps the last state saved before it.") from exc
        except (RuntimeError, OSError) as exc:
            # MPS can report its allocation failures as a generic RuntimeError.
            if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower():
                reason = "Training ran out of memory"
            else:
                reason = str(exc)
            if self.path.is_file():
                reason += f". Resume with --continue-state from {self.path}"
            raise RuntimeError(reason) from exc
