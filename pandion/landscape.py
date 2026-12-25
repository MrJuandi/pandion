"""Real surroundings for the 3D viewer: IGN orthophoto and elevation around one scenario grid.

Display only. The simulator, the observations and the controllers never read these files: the
fire still runs on the scenario grid with the scenario's own elevations.

Usage: python3 -m pandion.landscape SCENARIO.json --output data/raw/ign-context-NAME --name NAME

Downloads four files (about 25 MB, kept if already present) and writes ``landscape.json``:
an orthophoto and a 5 m terrain model of the grid plus 1 km on each side, and coarser versions
of both for the surrounding 24 km. IGN serves the heights in UTM zone 30 only; for fires in zones
29 and 31 they are downloaded there and read at each point of the scenario's own zone. ``pandion.viewer`` embeds a reduced copy (about 10 MB).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import re
from typing import Sequence
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

from .geodesy import utm_to_wgs84, wgs84_to_utm
from .policy_artifact import atomic_write, local_filename, read_json_object, staged_file

SCHEMA_VERSION = "pandion-landscape-0.1"
WMS = "https://www.ign.es/wms-inspire/pnoa-ma"
WCS = "https://servicios.idee.es/wcs-inspire/mdt"
TERRAIN_CRS = "EPSG:25830"  # the only UTM zone in which IGN serves the 5 m and 25 m heights
ATTRIBUTION = "PNOA, MDT CC BY 4.0 scne.es © IGN España"
MARGIN_M, FAR_SPAN_M, PIXELS = 1000.0, 24000.0, 4096
NEAR_STEP_M, FAR_STEP_M, SEAM_M = 10.0, 50.0, 250.0


def read_ascii_grid(path: Path) -> tuple[np.ndarray, float, float, float]:
    """Return (heights with row 0 = south, west edge, south edge, cell size) of an Esri ASCII grid.

    The IGN service wraps the grid in a multipart response, so the grid is located inside the file.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace").replace("\r", "")
    start = text.find("ncols")
    if start < 0:
        raise ValueError(f"no ASCII grid in {path}")
    text = text[start:]
    header: dict[str, float] = {}
    try:
        while (match := re.match(r"([A-Za-z_]+)\s+(\S+)\n", text)):
            key = match[1].lower()
            if key in header:
                raise ValueError(f"duplicate header {key}")
            header[key] = float(match[2])
            text = text[match.end():]
        rows, cols = int(header["nrows"]), int(header["ncols"])
        west, south, size = (header[k] for k in ("xllcorner", "yllcorner", "cellsize"))
        if (min(rows, cols, size) <= 0 or rows != header["nrows"] or cols != header["ncols"]
                or not all(np.isfinite(v) for v in header.values())):
            raise ValueError("invalid ASCII grid dimensions or coordinates")
        raster = [line for line in text.split("\n--", 1)[0].splitlines() if line.strip()]
        values = np.array(" ".join(raster).split(), dtype=np.float64)
    except (ValueError, KeyError, OverflowError) as exc:
        raise ValueError(f"{path}: invalid ASCII grid: {exc}") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: non-finite terrain heights")
    if values.size != rows * cols:
        raise ValueError(f"{path}: expected {rows * cols} heights, found {values.size}")
    if len(raster) != rows or any(len(row.split()) != cols for row in raster):
        raise ValueError(f"{path}: terrain rows do not match the declared grid shape")
    if "nodata_value" in header and np.any(values == header["nodata_value"]):
        raise ValueError(f"{path}: the terrain model has gaps")
    return values.reshape(rows, cols)[::-1], west, south, size


def sample_grid(grid: tuple[np.ndarray, float, float, float], xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinear heights at every (y, x) pair; positions beyond the outer cell centres use the edge."""
    heights, west, south, size = grid
    u = np.clip((xs - west) / size - 0.5, 0, heights.shape[1] - 1)
    v = np.clip((ys - south) / size - 0.5, 0, heights.shape[0] - 1)
    j, i = np.minimum(u.astype(int), max(0, heights.shape[1] - 2)), np.minimum(v.astype(int), max(0, heights.shape[0] - 2))
    fu, fv = u - j, (v - i)[:, None]
    next_i, next_j = np.minimum(i + 1, heights.shape[0] - 1), np.minimum(j + 1, heights.shape[1] - 1)
    low = heights[np.ix_(i, j)] * (1 - fu) + heights[np.ix_(i, next_j)] * fu
    high = heights[np.ix_(next_i, j)] * (1 - fu) + heights[np.ix_(next_i, next_j)] * fu
    return low * (1 - fv) + high * fv


def _covers(grid: tuple[np.ndarray, float, float, float], west: float, east: float, south: float, north: float) -> bool:
    """Whether the heights reach every side of an area, give or take one cell."""
    heights, left, bottom, size = grid
    return (left <= west + size and left + heights.shape[1] * size >= east - size
            and bottom <= south + size and bottom + heights.shape[0] * size >= north - size)


def sample_points(native: tuple[np.ndarray, float, float, float], xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinear heights at the given points, which the grid must surround."""
    heights, west, south, size = native
    u, v = (xs - west) / size - .5, (ys - south) / size - .5
    j, i = np.floor(u).astype(int), np.floor(v).astype(int)
    if min(i.min(), j.min()) < 0 or i.max() + 1 >= heights.shape[0] or j.max() + 1 >= heights.shape[1]:
        raise ValueError("the elevation grid does not cover every cell centre")
    fu, fv = u - j, v - i
    return (heights[i, j] * (1 - fu) + heights[i, j + 1] * fu) * (1 - fv) + (heights[i + 1, j] * (1 - fu) + heights[i + 1, j + 1] * fu) * fv


def reproject_axes(xs: np.ndarray, ys: np.ndarray, source: str, target: str) -> tuple[np.ndarray, np.ndarray]:
    """Target-zone (x, y) of every node of a regular UTM grid, as two (len(ys), len(xs)) arrays.

    Converts nodes at most 1 km apart exactly and interpolates between them (error below 5 cm).
    """
    if source == target:
        return tuple(np.meshgrid(xs, ys))
    zones = int(source[-2:]), int(target[-2:])
    knots = lambda axis: np.linspace(axis[0], axis[-1], max(2, int(np.ceil((axis[-1] - axis[0]) / 1000)) + 1))
    kx, ky = knots(xs), knots(ys)
    exact = np.array([[wgs84_to_utm(*utm_to_wgs84(x, y, zone=zones[0]), zone=zones[1]) for x in kx] for y in ky])
    px, py = np.meshgrid((xs - kx[0]) / (kx[1] - kx[0]), (ys - ky[0]) / (ky[1] - ky[0]))
    j, i = np.minimum(px.astype(int), len(kx) - 2), np.minimum(py.astype(int), len(ky) - 2)
    fu, fv = (px - j)[..., None], (py - i)[..., None]
    points = (exact[i, j] * (1 - fu) + exact[i, j + 1] * fu) * (1 - fv) + (exact[i + 1, j] * (1 - fu) + exact[i + 1, j + 1] * fu) * fv
    return points[..., 0], points[..., 1]


def _terrain_subset(box: Sequence[float], crs: str, step: int) -> tuple[float, float, float, float]:
    """(west, east, south, north) of the heights that cover a box, in the CRS of the terrain service."""
    x, y, side = box
    if crs == TERRAIN_CRS:
        return x - step, x + side + step, y - step, y + side + step
    edge = np.linspace(0, side, 25)
    xs, ys = reproject_axes(x + edge, y + edge, crs, TERRAIN_CRS)
    low = lambda values: float(np.floor(values.min() / step - 3) * step)
    high = lambda values: float(np.ceil(values.max() / step + 3) * step)
    return low(xs), high(xs), low(ys), high(ys)


def _boxes(grid: dict) -> tuple[list[float], list[float]]:
    """Square (west, south, side) boxes of the detailed and the surrounding area, centred on the grid."""
    x0, y0 = grid["origin_utm_easting_m"], grid["origin_utm_northing_m"]
    width, height = grid["cols"] * grid["cell_size_m"], grid["rows"] * grid["cell_size_m"]
    side = max(width, height) + 2 * MARGIN_M
    cx, cy = x0 + width / 2, y0 + height / 2
    return [cx - side / 2, cy - side / 2, side], [cx - FAR_SPAN_M / 2, cy - FAR_SPAN_M / 2, FAR_SPAN_M]


def _get(url: str) -> bytes:
    # The photo service answers 403 to urllib's default agent, so send a generic client name.
    with urlopen(Request(url, headers={"User-Agent": "geodata-client/1.0"}), timeout=180) as response:
        return response.read()


def _check_file(path: Path) -> None:
    """Raise ValueError unless the file is a JPEG photo or a complete terrain grid, as its name says."""
    if ".jpg" in path.suffixes:
        data = path.read_bytes()
        if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
            raise ValueError(f"{path}: missing JPEG start or end marker")
    else:
        read_ascii_grid(path)


def _fetch(url: str, path: Path) -> None:
    """Download to ``path`` unless a valid file is there; an error reply never takes its place."""
    if path.is_symlink():
        raise ValueError(f"{path}: download target is a symbolic link")
    if path.exists():
        try:
            return _check_file(path)
        except ValueError as exc:
            print(f"downloading again: {exc}")
    try:
        with staged_file(path) as partial:
            partial.write_bytes(_get(url))
            _check_file(partial)
    except (ValueError, OSError, HTTPException) as exc:
        raise RuntimeError(f"the service returned no usable file for {path.name}: {exc}") from exc


def _photo_dates(crs: str, box: Sequence[float]) -> list[str]:
    """Flight months of the orthophoto at the centre and near the corners of a box."""
    found = set()
    for fx, fy in ((.5, .5), (.1, .1), (.9, .1), (.1, .9), (.9, .9)):
        x, y = box[0] + fx * box[2], box[1] + fy * box[2]
        query = {"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetFeatureInfo", "LAYERS": "OI.MosaicElement",
                 "QUERY_LAYERS": "OI.MosaicElement", "STYLES": "", "CRS": crs, "WIDTH": 101, "HEIGHT": 101, "I": 50, "J": 50,
                 "BBOX": f"{x - 50},{y - 50},{x + 50},{y + 50}", "INFO_FORMAT": "text/plain"}
        found.update(re.findall(r"FECHA = '([^']+)'", _get(f"{WMS}?{urlencode(query)}").decode("utf-8", "replace")))
    return sorted(found)


def landscape_inputs(directory: Path) -> list[Path]:
    """Files that the viewer reads from a landscape folder."""
    manifest_path = directory / "landscape.json"
    manifest = read_json_object(manifest_path)
    files = manifest.get("files", {})
    if not isinstance(files, dict):
        raise ValueError(f"{manifest_path}: expected a mapping of landscape files")
    return [manifest_path, *(directory / local_filename(name, manifest_path) for name in files.values())]


def acquire_landscape(scenario: dict, output: Path, name: str, photo_note: str = "") -> dict:
    """Download the files for one scenario grid and write the manifest."""
    local_filename(name, "landscape name")
    try:
        original, crs = scenario["grid"], scenario["crs"]["code"]
        grid = {k: original[k] for k in ("rows", "cols", "cell_size_m", "origin_utm_easting_m", "origin_utm_northing_m")}
        if (not all(type(grid[k]) is int and grid[k] > 0 for k in ("rows", "cols"))
                or not all(np.isfinite(value) for value in grid.values()) or grid["cell_size_m"] <= 0
                or not re.fullmatch(r"EPSG:(?:258|326)(?:0[1-9]|[1-5][0-9]|60)", crs)):
            raise ValueError("invalid grid dimensions, coordinates or UTM CRS")
        near, far = _boxes(grid)
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(f"{scenario.get('scenario_id', 'scenario')}: {exc}") from exc
    output = Path(output)
    manifest_path, request_path = output / "landscape.json", output / "landscape.request.json"
    files = {"near_photo": f"{name}-orto-cerca.jpg", "far_photo": f"{name}-orto-lejos.jpg",
             "near_terrain": f"{name}-mdt5.asc", "far_terrain": f"{name}-mdt25.asc"}
    if manifest_path.exists():
        previous = read_json_object(manifest_path)
        if (previous.get("schema_version") != SCHEMA_VERSION or previous.get("name") != name
                or previous.get("grid") != grid or previous.get("crs") != crs):
            raise ValueError(f"{manifest_path}: existing landscape belongs to a different grid, CRS or name")
        recorded = previous.get("sha256")
        if not isinstance(recorded, dict):
            raise ValueError(f"{manifest_path}: the file hashes are missing")
    else:
        # What was asked for is noted first, so a later run resumes only its own unfinished download.
        recorded, request = None, {"name": name, "grid": grid, "crs": crs}
        if request_path.exists():
            if read_json_object(request_path) != request:
                raise ValueError(f"{request_path}: the unfinished download belongs to a different grid, CRS or name")
        elif any((output / file).exists() for file in files.values()):
            raise ValueError(f"{output}: holds landscape files of unknown origin; choose a new folder")
        else:
            atomic_write(request_path, json.dumps(request, indent=2, allow_nan=False) + "\n")

    def fetch(kind, url):
        path = output / files[kind]
        if (recorded is not None and not path.is_symlink() and path.is_file()
                and hashlib.sha256(path.read_bytes()).hexdigest() != recorded.get(kind)):
            with staged_file(path) as replacement:
                _fetch(url, replacement)
        else:
            _fetch(url, path)

    for kind, box, step in (("near", near, 5), ("far", far, 25)):
        x, y, side = box
        photo = {"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap", "LAYERS": "OI.OrthoimageCoverage", "STYLES": "",
                 "CRS": crs, "BBOX": f"{x},{y},{x + side},{y + side}", "WIDTH": PIXELS, "HEIGHT": PIXELS, "FORMAT": "image/jpeg"}
        fetch(f"{kind}_photo", f"{WMS}?{urlencode(photo)}")
        west, east, south, north = _terrain_subset(box, crs, step)
        terrain = [("SERVICE", "WCS"), ("VERSION", "2.0.1"), ("REQUEST", "GetCoverage"), ("FORMAT", "application/asc"),
                   ("COVERAGEID", f"Elevacion{TERRAIN_CRS.split(':')[1]}_{step}"),
                   ("SUBSET", f"x({west},{east})"), ("SUBSET", f"y({south},{north})")]
        fetch(f"{kind}_terrain", f"{WCS}?{urlencode(terrain)}")
        if not _covers(read_ascii_grid(output / files[f"{kind}_terrain"]), west, east, south, north):
            if recorded is None:
                (output / files[f"{kind}_terrain"]).unlink()  # the next run must ask for it again
            raise RuntimeError(f"{files[f'{kind}_terrain']}: the elevation grid does not cover the requested area")
    manifest = {
        "schema_version": SCHEMA_VERSION, "name": name, "crs": crs, "terrain_crs": TERRAIN_CRS,
        "grid": {k: grid[k] for k in ("rows", "cols", "cell_size_m", "origin_utm_easting_m", "origin_utm_northing_m")},
        "near_box_m": near, "far_box_m": far, "files": files,
        "sha256": {k: hashlib.sha256((output / f).read_bytes()).hexdigest() for k, f in files.items()},
        "photo_dates": _photo_dates(crs, far), "photo_note": photo_note, "services": {"photo": WMS, "terrain": WCS},
        "attribution": ATTRIBUTION, "license": "CC BY 4.0", "use": "viewer display only",
    }
    atomic_write(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    request_path.unlink(missing_ok=True)
    return manifest


def _heights_payload(heights: np.ndarray) -> str:
    """Decimetres as little-endian unsigned 16-bit integers, south row first."""
    return base64.b64encode(np.clip(np.rint(heights * 10), 0, 65535).astype("<u2").tobytes()).decode("ascii")


def landscape_payload(directory: Path, manifest: dict) -> dict:
    """Hash-check the files of a manifest and prepare what the viewer embeds, in grid-local metres."""
    directory = Path(directory)
    if not isinstance(manifest["files"], dict) or not isinstance(manifest["sha256"], dict):
        raise ValueError(f"{directory / 'landscape.json'}: expected the names and hashes of the files")
    for kind in ("near_photo", "far_photo", "near_terrain", "far_terrain"):
        path = directory / local_filename(manifest["files"].get(kind), directory / "landscape.json")
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"].get(kind):
            raise ValueError(f"{path} does not match its landscape manifest")
        _check_file(path)
    grid, near, far = manifest["grid"], manifest["near_box_m"], manifest["far_box_m"]
    if any(not isinstance(box, (list, tuple)) or len(box) != 3
           or not all(type(v) in (float, int) and np.isfinite(v) for v in box) or box[2] <= 0 for box in (near, far)):
        raise ValueError(f"{directory / 'landscape.json'}: invalid landscape bounds")
    axis = lambda start, side, step: start + np.arange(int(round(side / step)) + 1) * step
    fine, coarse = (read_ascii_grid(directory / manifest["files"][k]) for k in ("near_terrain", "far_terrain"))
    far_x, far_y = axis(far[0], far[2], FAR_STEP_M), axis(far[1], far[2], FAR_STEP_M)
    crs, terrain_crs = manifest["crs"], manifest.get("terrain_crs", manifest["crs"])

    def heights_at(source, xs, ys):
        if crs == terrain_crs:
            if not _covers(source, xs[0], xs[-1], ys[0], ys[-1]):
                raise ValueError("the elevation grid does not cover the drawn area")
            return sample_grid(source, xs, ys)
        return sample_points(source, *reproject_axes(xs, ys, crs, terrain_crs))

    far_heights = heights_at(coarse, far_x, far_y)
    x, y = axis(near[0], near[2], NEAR_STEP_M), axis(near[1], near[2], NEAR_STEP_M)
    near_heights = heights_at(fine, x, y)
    # Join the two surfaces: over the outer SEAM_M the detailed one settles onto the coarse one.
    rim = np.minimum(np.minimum(x - x[0], x[-1] - x)[None, :], np.minimum(y - y[0], y[-1] - y)[:, None])
    blend = np.clip(rim / SEAM_M, 0, 1)
    drawn_far = (far_heights, far[0] - FAR_STEP_M / 2, far[1] - FAR_STEP_M / 2, FAR_STEP_M)
    near_heights = near_heights * blend + sample_grid(drawn_far, x, y) * (1 - blend)
    ox, oy = grid["origin_utm_easting_m"], grid["origin_utm_northing_m"]
    part = lambda box, step, heights, file: {
        "x0": round(box[0] - ox, 2), "y0": round(box[1] - oy, 2), "side_m": box[2], "step_m": step, "n": heights.shape[0],
        "heights_dm": _heights_payload(heights),
        "photo": "data:image/jpeg;base64," + base64.b64encode((directory / file).read_bytes()).decode("ascii")}
    return {"near": part(near, NEAR_STEP_M, near_heights, manifest["files"]["near_photo"]),
            "far": part(far, FAR_STEP_M, far_heights, manifest["files"]["far_photo"]),
            "photo_dates": manifest["photo_dates"], "photo_note": manifest.get("photo_note", ""),
            "attribution": manifest["attribution"], "license": manifest["license"],
            "note": "Display only: the fire is simulated on the scenario grid and cannot leave it."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", type=Path, help="Geographic scenario JSON whose grid is surrounded")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the files and landscape.json")
    parser.add_argument("--name", required=True, help="Short place name used in the file names")
    parser.add_argument("--photo-note", default="", help="Sentence shown with the photograph, such as an older burn visible in it")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9-]+", args.name):
        parser.error("--name takes lower-case letters, digits and hyphens")
    try:
        manifest = acquire_landscape(read_json_object(args.scenario), args.output, args.name, args.photo_note)
    except (OSError, ValueError, RuntimeError, HTTPException) as exc:
        parser.error(f"{args.scenario}: {exc}")
    print(f"{args.output / 'landscape.json'}: photo flown {', '.join(manifest['photo_dates']) or 'on an unrecorded date'}")


if __name__ == "__main__":
    main()
