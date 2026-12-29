"""Build the self-contained offline 3D replay viewer used by the geographic workspace."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import html
import json
import re
import struct
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Sequence
import zlib

from .replay_view import normalize_replay
from .policy_artifact import atomic_write, protect_inputs, read_json_object

VIEWER_VERSION = "pandion-viewer-0.8"
_ASSETS = Path(__file__).with_name("viewer_assets")


def strip_local_paths(value):
    """Return a deep copy with absolute filesystem paths reduced to their names."""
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


def _safe_json(value: object) -> str:
    """Serialize data so it cannot terminate the embedded script element."""
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            .replace("&", "\\u0026").replace("<", "\\u003c")
            .replace(">", "\\u003e").replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029"))


def _png_rgb(image) -> bytes:
    """Encode an [H, W, 3] uint8 array as a PNG without optional imaging dependencies."""
    h, w, _ = image.shape
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(h))
    chunk = lambda kind, data: (struct.pack(">I", len(data)) + kind + data
                                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def _grid_key(rows: int, cols: int, size: float, easting: float, northing: float, crs: str) -> tuple:
    return (int(rows), int(cols), round(float(size), 3), round(float(easting), 2), round(float(northing), 2), str(crs))


def attach_display_imagery(replays: Sequence[dict], imagery_dirs: Sequence[Path]) -> dict:
    """Pair normalized replays with pre-fire Sentinel-2 base images for display only.

    A replay receives an image only when an imagery manifest records exactly its
    grid size, cell size, origin and CRS; the array is hash-checked on load.
    Returns {imagery_id: payload} and sets ``display_imagery_id`` on matched replays.
    Images never reach simulation, observations or controllers.
    """
    from .imagery_acquire import load_activation_image, read_imagery_manifest

    sources: dict[tuple, tuple[Path, str, dict]] = {}
    for directory in imagery_dirs:
        directory = Path(directory)
        manifest = read_imagery_manifest(directory)
        for activation, source in manifest["activations"].items():
            g = source["grid"]
            key = _grid_key(g["rows"], g["cols"], g["cell_size_m"], g["origin_utm_easting_m"], g["origin_utm_northing_m"], source["crs"])
            sources.setdefault(key, (directory, activation, source))
    payloads: dict[str, dict] = {}
    for replay in replays:
        grid, origin = replay["grid"], replay.get("origin_m") or [0, 0]
        match = sources.get(_grid_key(grid["rows"], grid["cols"], grid["cell_size_m"], origin[0], origin[1], replay.get("crs")))
        if match is None:
            continue
        directory, activation, source = match
        image_id = f"{activation}:{source['array_sha256'][:12]}"
        if image_id not in payloads:
            g = source["grid"]
            image = load_activation_image(directory, {
                "activation_id": activation, "scenario_id": replay.get("scenario_id"), "crs": {"code": source["crs"]},
                "grid": {k: g[k] for k in ("rows", "cols", "cell_size_m", "origin_utm_easting_m", "origin_utm_northing_m")}})
            north_up = image[::-1]  # stored row 0 = south; canvas row 0 = north
            payloads[image_id] = {
                "png_data_uri": "data:image/png;base64," + base64.b64encode(_png_rgb(north_up)).decode("ascii"),
                "activation_id": activation, "provider": source.get("provider"), "collection": source.get("collection"),
                "asset": source.get("asset"), "primary_datetime_utc": source.get("primary_datetime_utc"),
                "scenes_used": len(source.get("scenes_used", [])), "px_per_cell": source.get("px_per_cell"),
                "pixel_size_m": source.get("pixel_size_m"), "array_sha256": source.get("array_sha256"),
                "attribution": source.get("attribution"), "license": source.get("license"),
                "note": "Pre-fire base image for display only; not used by the simulator or controllers in this view.",
            }
        replay["display_imagery_id"] = image_id
    return payloads


def attach_landscapes(replays: Sequence[dict], landscape_dirs: Sequence[Path]) -> dict:
    """Pair normalized replays with the real surroundings of their grid, for display only.

    A replay receives a landscape only when a ``landscape.json`` manifest records exactly its
    grid size, cell size, origin and CRS. Returns {landscape_id: payload} and sets
    ``display_landscape_id``; nothing here reaches simulation, observations or controllers.
    """
    from .landscape import SCHEMA_VERSION, landscape_payload

    sources: dict[tuple, tuple[Path, dict]] = {}
    for directory in landscape_dirs:
        path = Path(directory) / "landscape.json"
        manifest = read_json_object(path)
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported landscape manifest in {directory}")
        try:
            g = manifest["grid"]
            key = _grid_key(g["rows"], g["cols"], g["cell_size_m"], g["origin_utm_easting_m"], g["origin_utm_northing_m"], manifest["crs"])
            if not isinstance(manifest["name"], str) or not isinstance(manifest["sha256"]["near_photo"], str):
                raise ValueError("invalid name or photo hash")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        sources.setdefault(key, (Path(directory), manifest))
    payloads: dict[str, dict] = {}
    for replay in replays:
        grid, origin = replay["grid"], replay.get("origin_m") or [0, 0]
        match = sources.get(_grid_key(grid["rows"], grid["cols"], grid["cell_size_m"], origin[0], origin[1], replay.get("crs")))
        if match is None:
            continue
        directory, manifest = match
        landscape_id = f"{manifest['name']}:{manifest['sha256']['near_photo'][:12]}"
        if landscape_id not in payloads:
            try:
                payloads[landscape_id] = landscape_payload(directory, manifest)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{directory / 'landscape.json'}: {exc}") from exc
        replay["display_landscape_id"] = landscape_id
    return payloads


def build_viewer_html(replays: Sequence[dict], title: str = "Pandion Replay Viewer",
                      imagery_dirs: Sequence[Path] | None = None, imagery: dict | None = None,
                      landscape_dirs: Sequence[Path] | None = None) -> str:
    """Build a complete offline viewer. Replay inputs are normalized at the boundary.

    ``imagery`` passes display payloads already prepared by ``attach_display_imagery``
    (for example copied from a built viewer); replays select one by ``display_imagery_id``.
    ``landscape_dirs`` adds real surroundings (``pandion.landscape``) to replays on the same grid.
    They go at the end of the page, so that it can be read and used while they download.
    """
    if not replays:
        raise ValueError("at least one replay is required to generate viewer HTML")
    normalized = []
    for index, replay in enumerate(replays, 1):
        try:
            normalized.append(normalize_replay(replay))
        except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
            raise ValueError(f"replay {index}: {exc}") from exc
    imagery = {**(imagery or {}), **(attach_display_imagery(normalized, imagery_dirs) if imagery_dirs else {})}
    landscapes = attach_landscapes(normalized, landscape_dirs) if landscape_dirs else {}
    template = (_ASSETS / "viewer.html").read_text(encoding="utf-8")
    css = (_ASSETS / "viewer.css").read_text(encoding="utf-8")
    license_text = (_ASSETS / "vendor" / "THREE-LICENSE.txt").read_text(encoding="utf-8")
    assets = ["vendor/three-r128.min.js", "vendor/OrbitControls-r128.js", "landscape.js", "scene3d.js", "fleet.js"]
    if landscapes:
        assets.append("surroundings.js")
    assets.append("viewer.js")
    js = "/*\n" + license_text + "\n*/\n" + "\n".join(
        (_ASSETS / name).read_text(encoding="utf-8") for name in assets
    )
    late = "<script>PandionSurroundings(" + _safe_json(landscapes) + ");</script>" if landscapes else ""
    generated_at = datetime.now(timezone.utc).isoformat()
    values = {"TITLE": html.escape(title, quote=True), "CSS": css,
              "REPLAYS": _safe_json(normalized), "IMAGERY": _safe_json(imagery), "LANDSCAPE": "{}", "JS": js, "LATE": late,
              "GENERATED_AT": html.escape(generated_at, quote=True)}
    # Replace template markers once; user labels can contain the same strings.
    return re.sub(r"__(TITLE|CSS|REPLAYS|IMAGERY|LANDSCAPE|GENERATED_AT|JS|LATE)__", lambda m: values[m[1]], template)


def write_viewer_html(replays: Sequence[dict], output_path: Path, title: str | None = None,
                      imagery_dirs: Sequence[Path] | None = None, landscape_dirs: Sequence[Path] | None = None) -> None:
    """Generate and write the standalone viewer HTML file."""
    if not replays:
        raise ValueError("at least one replay is required to generate viewer HTML")
    output_path = Path(output_path)
    page_title = title or (f"{replays[0].get('scenario_id') or 'Pandion'} · viewer" if isinstance(replays[0], dict) else "Pandion")
    atomic_write(output_path, build_viewer_html(replays, title=page_title, imagery_dirs=imagery_dirs, landscape_dirs=landscape_dirs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replays", nargs="+", type=Path, help="Paths to replay JSON files")
    parser.add_argument("--output", type=Path, default=Path("runs/viewer.html"), help="Destination HTML file")
    parser.add_argument("--title", type=str, default=None, help="Custom viewer page title")
    parser.add_argument("--imagery", type=Path, action="append", default=None,
                        help="Sentinel-2 imagery directory (sources.json); repeatable. Replays whose grid, origin "
                             "and CRS match a manifest entry get it as a display-only base layer")
    parser.add_argument("--landscape", type=Path, action="append", default=None,
                        help="Directory written by pandion.landscape; repeatable. Replays on exactly that grid are drawn "
                             "inside their real surroundings (adds about 10 MB per place)")
    args = parser.parse_args()
    replays = []
    for replay_path in args.replays:
        try:
            replay = read_json_object(replay_path)
        except ValueError as exc:
            parser.error(f"{exc}. Pass a replay JSON file generated by the simulator.")
        except OSError as exc:
            parser.error(str(exc))
        try:
            normalize_replay(replay)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            parser.error(f"{replay_path}: {exc}")
        replays.append(replay)
    try:
        protect_inputs(args.output, *args.replays)
        if args.imagery:
            from .imagery_acquire import imagery_inputs

            for directory in args.imagery:
                protect_inputs(args.output, *imagery_inputs(directory))
        if args.landscape:
            from .landscape import landscape_inputs

            for directory in args.landscape:
                protect_inputs(args.output, *landscape_inputs(directory))
        write_viewer_html(replays, args.output, title=args.title, imagery_dirs=args.imagery, landscape_dirs=args.landscape)
    except (OSError, ValueError) as exc:
        parser.error(f"{args.output}: {exc}")
    print(f"Generated Pandion 3D viewer at: {args.output}")


if __name__ == "__main__":
    main()
