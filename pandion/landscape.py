"""Real surroundings for the 3D viewer: IGN orthophoto and elevation around one scenario grid.

Display only. The simulator, the observations and the controllers never read these files: the
fire still runs on the scenario grid with the scenario's own elevations.

Usage: python3 -m pandion.landscape SCENARIO.json --output data/raw/ign-context-NAME --name NAME

Downloads four files (about 25 MB, kept if already present) and writes ``landscape.json``:
an orthophoto and a 5 m terrain model of the grid plus 1 km on each side, and coarser versions
of both for the surrounding 24 km. ``pandion.viewer`` embeds a reduced copy (about 10 MB).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
from typing import Sequence
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

SCHEMA_VERSION = "pandion-landscape-0.1"
WMS = "https://www.ign.es/wms-inspire/pnoa-ma"
WCS = "https://servicios.idee.es/wcs-inspire/mdt"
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
    while (match := re.match(r"([A-Za-z_]+)\s+(\S+)\n", text)):
        header[match[1].lower()] = float(match[2])
        text = text[match.end():]
    rows, cols = int(header["nrows"]), int(header["ncols"])
    values = np.array(text.split("\n--", 1)[0].split(), dtype=np.float64)
    if values.size != rows * cols:
        raise ValueError(f"{path}: expected {rows * cols} heights, found {values.size}")
    if "nodata_value" in header and np.any(values == header["nodata_value"]):
        raise ValueError(f"{path}: the terrain model has gaps")
    return values.reshape(rows, cols)[::-1], header["xllcorner"], header["yllcorner"], header["cellsize"]


def sample_grid(grid: tuple[np.ndarray, float, float, float], xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinear heights at every (y, x) pair; positions beyond the outer cell centres use the edge."""
    heights, west, south, size = grid
    u = np.clip((xs - west) / size - 0.5, 0, heights.shape[1] - 1)
    v = np.clip((ys - south) / size - 0.5, 0, heights.shape[0] - 1)
    j, i = np.minimum(u.astype(int), heights.shape[1] - 2), np.minimum(v.astype(int), heights.shape[0] - 2)
    fu, fv = u - j, (v - i)[:, None]
    low = heights[np.ix_(i, j)] * (1 - fu) + heights[np.ix_(i, j + 1)] * fu
    high = heights[np.ix_(i + 1, j)] * (1 - fu) + heights[np.ix_(i + 1, j + 1)] * fu
    return low * (1 - fv) + high * fv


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


def _fetch(url: str, path: Path) -> None:
    if path.exists():
        return
    body = _get(url)
    if path.suffix == ".jpg" and body[:2] != b"\xff\xd8":
        raise RuntimeError(f"the orthophoto service returned no image: {body[:200]!r}")
    path.write_bytes(body)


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


def acquire_landscape(scenario: dict, output: Path, name: str, photo_note: str = "") -> dict:
    """Download the files for one scenario grid and write the manifest."""
    grid, crs = scenario["grid"], scenario["crs"]["code"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    near, far = _boxes(grid)
    files = {"near_photo": f"{name}-orto-cerca.jpg", "far_photo": f"{name}-orto-lejos.jpg",
             "near_terrain": f"{name}-mdt5.asc", "far_terrain": f"{name}-mdt25.asc"}
    for kind, box, step in (("near", near, 5), ("far", far, 25)):
        x, y, side = box
        photo = {"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap", "LAYERS": "OI.OrthoimageCoverage", "STYLES": "",
                 "CRS": crs, "BBOX": f"{x},{y},{x + side},{y + side}", "WIDTH": PIXELS, "HEIGHT": PIXELS, "FORMAT": "image/jpeg"}
        _fetch(f"{WMS}?{urlencode(photo)}", output / files[f"{kind}_photo"])
        terrain = [("SERVICE", "WCS"), ("VERSION", "2.0.1"), ("REQUEST", "GetCoverage"), ("FORMAT", "application/asc"),
                   ("COVERAGEID", f"Elevacion{crs.split(':')[1]}_{step}"),
                   ("SUBSET", f"x({x - step},{x + side + step})"), ("SUBSET", f"y({y - step},{y + side + step})")]
        _fetch(f"{WCS}?{urlencode(terrain)}", output / files[f"{kind}_terrain"])
    manifest = {
        "schema_version": SCHEMA_VERSION, "name": name, "crs": crs,
        "grid": {k: grid[k] for k in ("rows", "cols", "cell_size_m", "origin_utm_easting_m", "origin_utm_northing_m")},
        "near_box_m": near, "far_box_m": far, "files": files,
        "sha256": {k: hashlib.sha256((output / f).read_bytes()).hexdigest() for k, f in files.items()},
        "photo_dates": _photo_dates(crs, far), "photo_note": photo_note, "services": {"photo": WMS, "terrain": WCS},
        "attribution": ATTRIBUTION, "license": "CC BY 4.0", "use": "viewer display only",
    }
    (output / "landscape.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def _heights_payload(heights: np.ndarray) -> str:
    """Decimetres as little-endian unsigned 16-bit integers, south row first."""
    return base64.b64encode(np.clip(np.rint(heights * 10), 0, 65535).astype("<u2").tobytes()).decode("ascii")


def landscape_payload(directory: Path, manifest: dict) -> dict:
    """Hash-check the files of a manifest and prepare what the viewer embeds, in grid-local metres."""
    directory = Path(directory)
    for kind, file in manifest["files"].items():
        if hashlib.sha256((directory / file).read_bytes()).hexdigest() != manifest["sha256"][kind]:
            raise ValueError(f"{directory / file} does not match its landscape manifest")
    grid, near, far = manifest["grid"], manifest["near_box_m"], manifest["far_box_m"]
    axis = lambda start, side, step: start + np.arange(int(round(side / step)) + 1) * step
    fine, coarse = (read_ascii_grid(directory / manifest["files"][k]) for k in ("near_terrain", "far_terrain"))
    far_x, far_y = axis(far[0], far[2], FAR_STEP_M), axis(far[1], far[2], FAR_STEP_M)
    far_heights = sample_grid(coarse, far_x, far_y)
    x, y = axis(near[0], near[2], NEAR_STEP_M), axis(near[1], near[2], NEAR_STEP_M)
    near_heights = sample_grid(fine, x, y)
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
    manifest = acquire_landscape(json.loads(args.scenario.read_text(encoding="utf-8")), args.output, args.name, args.photo_note)
    print(f"{args.output / 'landscape.json'}: photo flown {', '.join(manifest['photo_dates']) or 'on an unrecorded date'}")


if __name__ == "__main__":
    main()
