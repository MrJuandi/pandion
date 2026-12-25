"""Verify the D-107 evaluation inputs and build a reproducible release ZIP."""

import argparse
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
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


def check_home_paths(data, name):
    if HOME_PATH.search(data.replace(b"\\/", b"/").replace(b"\\\\", b"/")):
        raise ValueError(f"Absolute home path in {name}")


def strip_local_paths(value):
    """Reduce absolute paths to names, as in pandion.viewer."""
    if isinstance(value, dict):
        return {key: strip_local_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [strip_local_paths(item) for item in value]
    if isinstance(value, str):
        windows_path = PureWindowsPath(value)
        if windows_path.drive and windows_path.is_absolute():
            return windows_path.name
        if value.startswith("/") and "/" in value[1:]:
            return PurePosixPath(value).name
    return value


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


def finite_float(token):
    number = float(token)
    if not isfinite(number):
        raise ValueError(f"non-finite JSON number {token}")
    return number


def parse_json(data, name):
    try:
        return json.loads(data, parse_float=finite_float, parse_constant=finite_float)
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in {name}: {exc}") from exc


def json_object(data, name):
    value = parse_json(data, name)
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
            data = path.read_bytes()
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
    files = {}
    for name, path in (("LICENSE", HERE.parents[1] / "LICENSE"), ("MODEL_CARD.md", HERE / "MODEL_CARD.md")):
        files[name] = (path, file_hash(path))

    manifests = []
    entries = {}
    lines = sums.decode("utf-8").splitlines(keepends=True)
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line.rstrip("\r\n"))
        if match is None:
            raise ValueError(f"Invalid SHA256SUMS entry on line {index + 1}")
        expected, name = match.groups()
        if name in files or name in {"SHA256SUMS", "SHA256SUMS.original", "CLEANED.txt"}:
            raise ValueError(f"Duplicate archive entry: {name}")
        path = input_path(runs, name)
        if path.name == "manifest.json":
            data = path.read_bytes()
            actual = sha256(data).hexdigest()
            manifests.append((name, data))
        else:
            actual = file_hash(path)
        if actual != expected.lower():
            raise ValueError(f"SHA-256 mismatch: {name}")
        files[name] = (path, actual)
        entries[name] = index

    if len(manifests) != 1:
        raise ValueError("Expected one scenario family manifest.json in SHA256SUMS")
    manifest_name, data = manifests[0]
    scenarios = set()
    for name, info in scenario_files(runs, manifest_name, json_object(data, manifest_name)):
        if files.setdefault(name, info) != info:
            raise ValueError(f"Input changed during verification: {name}")
        scenarios.add(name)

    cleaned = []
    for name, (path, expected) in files.items():
        if name != "LICENSE" and path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        data = path.read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Input changed during packaging: {name}")
        if path.suffix.lower() == ".json":
            value = parse_json(data, name)
            published = value if name in scenarios else strip_local_paths(value)
            normalized = (json.dumps(published, indent=2, ensure_ascii=False) + "\n").encode("utf-8", errors="backslashreplace")
            if published != value:
                data = normalized
                files[name] = (data, None)
                cleaned.append(name)
                digest = sha256(data).hexdigest()
                index = entries[name]
                if lines[index][:64].isupper():
                    digest = digest.upper()
                lines[index] = digest + lines[index][64:]
            else:
                check_home_paths(normalized, name)
        check_home_paths(data, name)

    files["SHA256SUMS"] = ("".join(lines).encode("utf-8"), None)
    files["SHA256SUMS.original"] = (sums, None)
    if cleaned:
        notice = ("Local paths were reduced to file names.\n"
                  "Hashes recorded inside these files refer to the original versions, so use this package with evaluate.sh "
                  "and not with pandion.geographic_ppo --eval --training-report.\n")
        files["CLEANED.txt"] = ((notice + "\n".join(cleaned) + "\n").encode("utf-8"), None)
    return files, len(cleaned)


def write_zip(output, files, cleaned_count):
    with NamedTemporaryFile(dir=output.parent, suffix=".zip.tmp", delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        with ZipFile(temp_path, "w") as archive:
            for name, (source, expected) in sorted(files.items()):
                info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                if isinstance(source, bytes):
                    archive.writestr(info, source)
                else:
                    info.file_size = source.stat().st_size
                    with archive.open(info, "w") as destination:
                        if file_hash(source, destination) != expected:
                            raise ValueError(f"Input changed during packaging: {name}")
        size = temp_path.stat().st_size
        digest = file_hash(temp_path)
        # A same-directory link and unlink publishes the completed ZIP without replacing an existing path.
        os.link(temp_path, output)
    finally:
        temp_path.unlink()
    print(f"{len(files)} files, {size} bytes, SHA-256 {digest}, {cleaned_count} cleaned")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"Output already exists: {args.output}")
        files, cleaned_count = collect_files(args.runs.resolve())
        write_zip(args.output, files, cleaned_count)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"package.py: {exc}\n")


if __name__ == "__main__":
    main()
