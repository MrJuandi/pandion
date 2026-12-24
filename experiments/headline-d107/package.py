"""Verify the D-107 evaluation inputs and build a reproducible release ZIP."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
TEXT_SUFFIXES = {".json", ".txt", ".md"}
HOME_PATH = re.compile(rb"/(?:Users|home)/", re.IGNORECASE)
CHUNK_SIZE = 1024 * 1024


def file_hash(path, destination=None):
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
            digest.update(chunk)
            if destination is not None:
                destination.write(chunk)
    return digest.hexdigest()


def read_text_bytes(path, name):
    data = path.read_bytes()
    if HOME_PATH.search(data.replace(b"\\/", b"/").replace(b"\\\\", b"/")):
        raise ValueError(f"Absolute home path in {name}")
    return data


def input_path(runs, name):
    relative = PurePosixPath(name)
    if (relative.is_absolute() or relative.as_posix() != name or ".." in relative.parts or "reserved" in name.lower().split("/")
            or "\\" in name or ":" in name or not relative.parts):
        raise ValueError(f"Invalid evaluation input path: {name}")
    path = runs / relative
    if path.resolve() != path:
        raise ValueError(f"Symlink in evaluation input path: {name}")
    if not path.is_file():
        raise ValueError(f"Missing evaluation input: {name}")
    return path


def json_object(data, name):
    try:
        value = json.loads(data)
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in {name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {name}")
    return value


def scenario_files(runs, manifest_name, manifest):
    splits = manifest.get("scenarios")
    if not isinstance(splits, dict):
        raise ValueError(f"Missing scenario splits in {manifest_name}")
    family = (runs / manifest_name).parent
    for split in ("development", "validation"):
        entries = splits.get(split)
        if not isinstance(entries, list) or not entries or any(
            not isinstance(entry, dict) or not isinstance(entry.get("scenario_id"), str) for entry in entries
        ):
            raise ValueError(f"Invalid entries for {split} in {manifest_name}")
        expected = {entry["scenario_id"]: entry for entry in entries}
        if len(expected) != len(entries):
            raise ValueError(f"Duplicate scenario IDs for {split} in {manifest_name}")

        split_dir = family / split
        split_name = split_dir.relative_to(runs).as_posix()
        if not split_dir.is_dir() or split_dir.resolve() != split_dir:
            raise ValueError(f"Missing or symlinked scenario split: {split_name}")
        for path in sorted(split_dir.glob("*.json")):
            name = path.relative_to(runs).as_posix()
            path = input_path(runs, name)
            data = read_text_bytes(path, name)
            scenario = json_object(data, name)
            sid = scenario.get("scenario_id")
            entry = expected.pop(sid, None) if isinstance(sid, str) else None
            if entry is None:
                raise ValueError(f"Unexpected or duplicate scenario ID in {name}")
            embedded_hash = scenario.pop("scenario_hash", None)
            canonical = json.dumps(scenario, sort_keys=True, separators=(",", ":")).encode()
            if embedded_hash != entry.get("hash") or embedded_hash != sha256(canonical).hexdigest():
                raise ValueError(f"Scenario embedded or manifest hash mismatch: {name}")
            provenance = scenario.get("provenance")
            if (scenario.get("split") != split or scenario.get("activation_id") != entry.get("activation_id")
                    or scenario.get("source_kind") != entry.get("source_kind")
                    or scenario.get("source_kind") != manifest.get("source_kind") or not isinstance(provenance, dict)
                    or provenance.get("source_zip_sha256") != entry.get("source_zip_sha256")):
                raise ValueError(f"Scenario metadata differs from manifest: {name}")
            yield name, (path, sha256(data).hexdigest())
        if expected:
            raise ValueError(f"Missing scenarios in {split_name}: {', '.join(sorted(expected))}")


def collect_files(runs):
    sums_path = HERE / "SHA256SUMS"
    sums = sums_path.read_bytes()
    files = {"SHA256SUMS": (sums_path, sha256(sums).hexdigest())}
    for name, path in (("LICENSE", HERE.parents[1] / "LICENSE"), ("MODEL_CARD.md", HERE / "MODEL_CARD.md")):
        files[name] = (path, sha256(read_text_bytes(path, name)).hexdigest())

    manifests = []
    for line_number, line in enumerate(sums.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
        if match is None:
            raise ValueError(f"Invalid SHA256SUMS entry on line {line_number}")
        expected, name = match.groups()
        if name in files:
            raise ValueError(f"Duplicate archive entry: {name}")
        path = input_path(runs, name)
        if path.suffix.lower() in TEXT_SUFFIXES:
            data = read_text_bytes(path, name)
            actual = sha256(data).hexdigest()
            if path.name == "manifest.json":
                manifests.append((name, data))
        else:
            actual = file_hash(path)
        if actual != expected.lower():
            raise ValueError(f"SHA-256 mismatch: {name}")
        files[name] = (path, actual)

    if len(manifests) != 1:
        raise ValueError("Expected one scenario family manifest.json in SHA256SUMS")
    manifest_name, data = manifests[0]
    for name, info in scenario_files(runs, manifest_name, json_object(data, manifest_name)):
        if files.setdefault(name, info) != info:
            raise ValueError(f"Input changed during verification: {name}")
    return files


def write_zip(output, files):
    with NamedTemporaryFile(dir=output.parent, suffix=".zip.tmp", delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        with ZipFile(temp_path, "w") as archive:
            for name, (path, expected) in sorted(files.items()):
                info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                info.file_size = path.stat().st_size
                with archive.open(info, "w") as destination:
                    if file_hash(path, destination) != expected:
                        raise ValueError(f"Input changed during packaging: {name}")
        size = temp_path.stat().st_size
        digest = file_hash(temp_path)
        # A same-directory link and unlink publishes the completed ZIP without replacing an existing path.
        os.link(temp_path, output)
    finally:
        temp_path.unlink()
    print(f"{len(files)} files, {size} bytes, SHA-256 {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"Output already exists: {args.output}")
        files = collect_files(args.runs.resolve())
        write_zip(args.output, files)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"package.py: {exc}\n")


if __name__ == "__main__":
    main()
