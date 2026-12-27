"""Acquire pre-fire Sentinel-2 true-colour imagery aligned to geographic scenario grids.

Each activation's grid receives one cloud-free Sentinel-2 L2A true-colour
(TCI, "visual" asset) crop sampled at ``px_per_cell`` pixels per cell. Scenes
must be acquired at least ``margin_days`` before the CEMS activation time, so
the base image precedes the fire; dynamic fire state is drawn over it later.

Scenes are found through the public Earth Search STAC API (Element84, AWS open
data) and screened by the L2A scene classification (SCL) inside the crop, not
by tile-wide cloud cover. Rasterio is optional until acquisition is requested.

Stored arrays use the scenario grid convention: row 0 is the southern edge and
rows increase north. ``load_activation_image`` returns that orientation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from http.client import HTTPException
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from .geodesy import utm_to_wgs84
from .policy_artifact import _finite_float, check_new_directory, local_filename, read_json_object, staged_directory

SCHEMA_VERSION = "nightjar-imagery-sources-0.1"
STAC_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
CEMS_ACTIVATION_URL = "https://mapping.emergency.copernicus.eu/activations/api/activations/{code}/"
COLLECTION = "sentinel-2-l2a"
DEFAULT_PX_PER_CELL = 8
DEFAULT_MARGIN_DAYS = 14
DEFAULT_WINDOW_DAYS = 75
MAX_SCENES_COMPOSITED = 10
# Scenes screened at once. Screening is almost all waiting for the server.
SCREENING_WORKERS = 8
# A failed request is asked again up to four times; the first wait is one second.
HTTP_RETRIES = 4
HTTP_RETRY_DELAY_S = 1
# SCL classes that hide the surface: no data, saturated/defective, cloud
# shadow, cloud medium/high probability, thin cirrus, snow/ice. Unclassified
# (7) is kept: it persists on bright bare ground and quarries in every scene.
OBSCURED_SCL_CLASSES = (0, 1, 3, 8, 9, 10, 11)
# SCL misses the diffuse halo around clouds and shadows; buffer the mask.
CLOUD_BUFFER_M = 100.0


def _utc(text: str) -> datetime:
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def cems_code(activation_id: str) -> str:
    """CEMS activation code without the AOI suffix (``EMSR602_AOI02`` -> ``EMSR602``)."""
    return activation_id.split("_", 1)[0]


def search_window(activation_time_utc: str, margin_days: int, window_days: int) -> tuple[datetime, datetime]:
    """Latest acceptable scene time and the start of the search window."""
    if margin_days < 0 or window_days <= 0:
        raise ValueError("margin_days must be nonnegative and window_days positive")
    end = _utc(activation_time_utc) - timedelta(days=margin_days)
    return end - timedelta(days=window_days), end


def target_grid(rows: int, cols: int, cell_size_m: float, x0: float, y0: float, px_per_cell: int) -> dict:
    """North-up raster grid covering the scenario cells at px_per_cell resolution."""
    if type(px_per_cell) is not int or px_per_cell < 1:
        raise ValueError("px_per_cell must be positive")
    if (type(rows) is not int or type(cols) is not int or min(rows, cols) < 1
            or not all(isfinite(v) for v in (cell_size_m, x0, y0)) or cell_size_m <= 0):
        raise ValueError("invalid imagery grid dimensions or coordinates")
    pixel = cell_size_m / px_per_cell
    return {
        "width": cols * px_per_cell,
        "height": rows * px_per_cell,
        "pixel_size_m": pixel,
        # GDAL affine (a, b, c, d, e, f): north-up, top-left corner origin.
        "transform": [pixel, 0.0, x0, 0.0, -pixel, y0 + rows * cell_size_m],
    }


def family_grid(scenarios: list[dict]) -> tuple[int, int, float, float, float, str]:
    """Shared (rows, cols, cell_size, x0, y0, crs) of one activation's variants."""
    def key(s: dict) -> tuple:
        g = s["grid"]
        rows, cols = g["rows"], g["cols"]
        size, x, y = (float(g[k]) for k in ("cell_size_m", "origin_utm_easting_m", "origin_utm_northing_m"))
        target_grid(rows, cols, size, x, y, 1)
        return rows, cols, size, x, y, s["crs"]["code"]
    if not scenarios:
        raise ValueError("no scenarios to align")
    reference = key(scenarios[0])
    for scenario in scenarios[1:]:
        other = key(scenario)
        if other[:2] != reference[:2] or other[5] != reference[5] or any(
                abs(other[i] - reference[i]) > 1e-3 for i in (2, 3, 4)):
            raise ValueError(f"{scenario['activation_id']} variants disagree on grid; one image cannot serve all")
    return reference


def dilate(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Square binary dilation by radius_px pixels (numpy only)."""
    if radius_px <= 0:
        return mask.copy()
    height, width = mask.shape
    padded = np.pad(mask, radius_px)
    out = np.zeros_like(mask)
    for dy in range(2 * radius_px + 1):
        for dx in range(2 * radius_px + 1):
            out |= padded[dy:dy + height, dx:dx + width]
    return out


def with_margin(grid: dict, margin_px: int) -> dict:
    """The same raster grid with margin_px more pixels on every side."""
    a, b, c, d, e, f = grid["transform"]
    return {**grid, "width": grid["width"] + 2 * margin_px, "height": grid["height"] + 2 * margin_px,
            "transform": [a, b, c - margin_px * a, d, e, f - margin_px * e]}


def obscured_mask(scl: np.ndarray, buffer_px: int = 0, margin_px: int = 0) -> np.ndarray:
    """Pixels whose surface is hidden or invalid, buffered by buffer_px.

    ``scl`` may carry margin_px extra pixels on every side (see ``with_margin``): they are
    buffered too and then cut off, so a cloud just outside the crop still hides its edge.
    """
    if (scl.ndim != 2 or min(scl.shape) <= 2 * margin_px or min(buffer_px, margin_px) < 0
            or not np.isfinite(scl).all() or np.any((scl < 0) | (scl > 11))):
        raise ValueError("invalid or empty SCL crop")
    mask = dilate(np.isin(scl, OBSCURED_SCL_CLASSES), buffer_px)
    return mask[margin_px:mask.shape[0] - margin_px, margin_px:mask.shape[1] - margin_px]


def obscured_fraction(scl: np.ndarray, buffer_px: int = 0, margin_px: int = 0) -> float:
    """Fraction of the crop whose surface is hidden, invalid or within the buffer."""
    return float(obscured_mask(scl, buffer_px, margin_px).mean())


def buffer_pixels(pixel_size_m: float) -> int:
    return int(np.ceil(CLOUD_BUFFER_M / pixel_size_m))


def north_up_to_grid(image: np.ndarray) -> np.ndarray:
    """Flip a north-up [H, W, 3] image so row 0 is south, matching scenario grids."""
    return np.ascontiguousarray(image[::-1])


def _http_json(url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    for attempt in range(HTTP_RETRIES + 1):
        try:
            with urlopen(Request(url, data=data, headers=headers), timeout=60) as response:
                value = json.load(response, parse_float=_finite_float, parse_constant=_finite_float)
            if not isinstance(value, dict):
                raise ValueError("expected a JSON object")
            return value
        except (OSError, ValueError, HTTPException) as exc:
            # A refused request or a wrong answer stays wrong; a busy server or a broken connection may not.
            temporary = (exc.code == 429 or exc.code >= 500) if isinstance(exc, HTTPError) else isinstance(exc, (OSError, HTTPException))
            if not temporary or attempt == HTTP_RETRIES:
                raise ValueError(f"{url}: {exc}") from exc
        time.sleep(HTTP_RETRY_DELAY_S * 2 ** attempt)
    raise AssertionError("unreachable")


def _bbox_wgs84(x0: float, y0: float, width_m: float, height_m: float, zone: int) -> list[float]:
    corners = [utm_to_wgs84(x, y, zone=zone) for x in (x0, x0 + width_m) for y in (y0, y0 + height_m)]
    lons, lats = [c[0] for c in corners], [c[1] for c in corners]
    return [min(lons), min(lats), max(lons), max(lats)]


def _read_aligned(href: str, crs: str, grid: dict, resampling_name: str) -> np.ndarray:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.vrt import WarpedVRT

    # The options hold in the thread that reads and only inside the block. Without EMPTY_DIR GDAL asks for side
    # files that these images do not have, about nine requests each time one is opened. GDAL asks again itself
    # after the codes listed, but not after a reply cut halfway: the loop does.
    for attempt in range(HTTP_RETRIES + 1):
        # NON_CACHED makes each file asked for again, so it is set only after a failure.
        again = {"CPL_VSIL_CURL_NON_CACHED": "/vsicurl/"} if attempt else {}
        try:
            with rasterio.Env(GDAL_HTTP_TIMEOUT="60", AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                              GDAL_HTTP_MAX_RETRY=HTTP_RETRIES, GDAL_HTTP_RETRY_DELAY=HTTP_RETRY_DELAY_S,
                              GDAL_HTTP_RETRY_CODES="429,500,502,503,504", **again):
                with rasterio.open(href) as ds:
                    with WarpedVRT(ds, crs=crs, transform=Affine(*grid["transform"]), width=grid["width"],
                                   height=grid["height"], resampling=getattr(Resampling, resampling_name),
                                   nodata=0) as vrt:
                        return vrt.read()
        except OSError as exc:
            # With a status in the message, GDAL has asked again already or it is no use asking.
            if attempt == HTTP_RETRIES or "HTTP response code:" in str(exc):
                raise
        time.sleep(HTTP_RETRY_DELAY_S * 2 ** attempt)
    raise AssertionError("unreachable")


def _read_scl(item: dict, crs: str, grid: dict, buffer_px: int) -> np.ndarray:
    """Scene classification of the crop plus buffer_px pixels on every side."""
    return _read_aligned(item["assets"]["scl"]["href"], crs, with_margin(grid, buffer_px), "nearest")[0]


def rank_scenes(items: list[dict], scl_reader, buffer_px: int = 0) -> list[tuple[dict, float]]:
    """Rank scenes by obscured fraction inside the crop (then newest first).

    Tile-wide eo:cloud_cover is a poor proxy for a 4 km crop, so every scene in
    the window is screened with its own SCL layer. ``scl_reader`` returns the
    crop with buffer_px extra pixels on every side and is called from several threads.
    """
    if not items:
        raise ValueError("no Sentinel-2 scenes in the search window")
    # map keeps the order of the scenes, raises the error of the first one that fails and drops the reads not yet started.
    with ThreadPoolExecutor(SCREENING_WORKERS) as pool:
        fractions = pool.map(lambda item: obscured_fraction(scl_reader(item), buffer_px, buffer_px), items)
        scored = list(zip(items, fractions))
    return sorted(scored, key=lambda pair: (pair[1], -_utc(pair[0]["properties"]["datetime"]).timestamp()))


def match_to_reference(image: np.ndarray, clear: np.ndarray, reference: np.ndarray,
                       reference_clear: np.ndarray, min_pixels: int = 500) -> np.ndarray:
    """Per-channel mean/std match of image to reference over pixels clear in both.

    Reduces date-to-date illumination and haze differences at composite seams.
    Returns the image unchanged when the shared clear area is too small.
    """
    shared = clear & reference_clear
    if shared.sum() < min_pixels:
        return image
    out = image.astype(np.float32)
    for band in range(3):
        src, ref = out[..., band][shared], reference[..., band][shared].astype(np.float32)
        scale = ref.std() / src.std() if src.std() > 1e-6 else 1.0
        out[..., band] = (out[..., band] - src.mean()) * scale + ref.mean()
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def best_available_pixel(layers: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, list[float], float]:
    """Fill a composite from (image [H, W, 3], clear mask [H, W]) layers in priority order.

    Each pixel takes the first layer in which it is clear. Returns the composite,
    the fraction of pixels taken from each layer, and the fraction left unfilled.
    """
    if not layers:
        raise ValueError("no layers to composite")
    height, width = layers[0][1].shape
    composite = np.zeros((height, width, 3), dtype=np.uint8)
    filled = np.zeros((height, width), dtype=bool)
    contributions = []
    for image, clear in layers:
        if image.shape != (height, width, 3) or clear.shape != (height, width):
            raise ValueError("composite layers must share one grid")
        take = clear & ~filled
        composite[take] = image[take]
        filled |= take
        contributions.append(float(take.mean()))
    return composite, contributions, float((~filled).mean())


def acquire_imagery(scenarios_dir: Path, output_dir: Path, *, px_per_cell: int = DEFAULT_PX_PER_CELL,
                    margin_days: int = DEFAULT_MARGIN_DAYS, window_days: int = DEFAULT_WINDOW_DAYS,
                    activations: list[str] | None = None) -> dict:
    """Acquire imagery for every incident in the family, or only ``activations`` when given."""
    check_new_directory(output_dir, ValueError)
    # Only grid/CRS metadata is used, so any family layout with split folders works.
    scenarios = []
    for split in ("development", "validation", "reserved"):
        for path in sorted((scenarios_dir / split).glob("*.json")):
            scenario = read_json_object(path)
            try:
                local_filename(scenario["activation_id"], path)
                family_grid([scenario])
                int(scenario["crs"]["utm_zone"])
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
            scenarios.append(scenario)
    manifest_path = scenarios_dir / "manifest.json"
    if manifest_path.exists():
        from .geographic_family import validate_manifest_counts

        validate_manifest_counts(read_json_object(manifest_path), manifest_path)
    if not scenarios:
        raise ValueError(f"no scenario JSON files under {scenarios_dir}")
    present = sorted({s["activation_id"] for s in scenarios})
    if activations is not None:
        missing = set(activations) - set(present)
        if missing:
            raise ValueError("activations absent from family: " + ", ".join(sorted(missing)))
        present = [a for a in present if a in activations]
    groups = {a: [s for s in scenarios if s["activation_id"] == a] for a in present}
    if not groups:
        raise ValueError(f"{scenarios_dir}: no incidents selected")
    with staged_directory(output_dir) as stage:
        return _acquire_groups(groups, stage, px_per_cell, margin_days, window_days)


def _acquire_groups(groups: dict, output_dir: Path, px_per_cell: int, margin_days: int, window_days: int) -> dict:
    sources: dict[str, Any] = {}
    for activation, group in groups.items():
        rows, cols, size, x0, y0, crs = family_grid(group)
        zone = int(group[0]["crs"]["utm_zone"])
        grid = target_grid(rows, cols, size, x0, y0, px_per_cell)
        cems = _http_json(CEMS_ACTIVATION_URL.format(code=cems_code(activation)))
        start, end = search_window(cems["activationTime"], margin_days, window_days)
        bbox = _bbox_wgs84(x0, y0, cols * size, rows * size, zone)
        found = _http_json(STAC_SEARCH_URL, {
            "collections": [COLLECTION], "bbox": bbox, "limit": 200,
            "datetime": f"{_iso(start)}/{_iso(end)}",
        })
        items = [it for it in found.get("features", []) if "visual" in it["assets"] and "scl" in it["assets"]]
        scl_grid = target_grid(rows, cols, size, x0, y0, 1)
        scl_buffer, buffer = buffer_pixels(scl_grid["pixel_size_m"]), buffer_pixels(grid["pixel_size_m"])
        ranked = rank_scenes(items, lambda it: _read_scl(it, crs, scl_grid, scl_buffer), scl_buffer)
        layers, used = [], []
        for item, fraction in ranked[:MAX_SCENES_COMPOSITED]:
            visual = np.moveaxis(_read_aligned(item["assets"]["visual"]["href"], crs, grid, "bilinear"), 0, -1)
            if (visual.shape != (grid["height"], grid["width"], 3)
                    or not np.isfinite(visual).all() or np.any((visual < 0) | (visual > 255))):
                raise ValueError(f"{activation}: {item['id']}: invalid RGB crop")
            scl = _read_scl(item, crs, grid, buffer)
            if scl.shape != (grid["height"] + 2 * buffer, grid["width"] + 2 * buffer) or not np.isfinite(scl).all():
                raise ValueError(f"{activation}: {item['id']}: invalid scene classification crop")
            # Bilinear TCI is zero where the scene has no data.
            clear = ~obscured_mask(scl, buffer, buffer) & (visual.max(axis=-1) > 0)
            visual = visual.astype(np.uint8)
            if layers:
                visual = match_to_reference(visual, clear, layers[0][0], layers[0][1])
            layers.append((visual, clear))
            used.append((item, fraction))
            if best_available_pixel(layers)[2] == 0.0:
                break
        image, contributions, unfilled = best_available_pixel(layers)
        if unfilled > 0.0:
            raise ValueError(f"{activation}: {unfilled:.2%} of the crop is obscured in every composited scene")
        primary = used[0][0]
        array_path = output_dir / f"{activation.lower()}.npy"
        np.save(array_path, north_up_to_grid(image.astype(np.uint8)))
        try:
            from PIL import Image
            Image.fromarray(image.astype(np.uint8)).save(output_dir / f"{activation.lower()}_preview.png")
        except ImportError:
            pass
        sources[activation] = {
            "provider": "Copernicus Sentinel-2 via Earth Search (Element84, AWS Open Data)",
            "collection": COLLECTION, "asset": "visual (TCI, 8-bit true colour, 10 m native)",
            "primary_item_id": primary["id"], "primary_datetime_utc": primary["properties"]["datetime"],
            "compositing": ("best-available pixel: each pixel from the least-obscured scene where its SCL class is clear; "
                            "filler scenes are per-channel mean/std matched to the primary over shared clear pixels"),
            "scenes_used": [{"id": it["id"], "datetime_utc": it["properties"]["datetime"],
                             "tile_cloud_cover_pct": it["properties"].get("eo:cloud_cover"),
                             "crop_obscured_fraction": round(fr, 6), "pixel_fraction": round(share, 6)}
                            for (it, fr), share in zip(used, contributions)],
            "candidates_screened": [{"id": it["id"], "datetime_utc": it["properties"]["datetime"],
                                     "crop_obscured_fraction": round(fr, 6)} for it, fr in ranked],
            "obscured_scl_classes": list(OBSCURED_SCL_CLASSES), "cloud_buffer_m": CLOUD_BUFFER_M,
            "cems_activation_time_utc": cems["activationTime"],
            "search_window_utc": [_iso(start), _iso(end)], "margin_days": margin_days,
            "crs": crs, "grid": {"rows": rows, "cols": cols, "cell_size_m": size,
                                 "origin_utm_easting_m": x0, "origin_utm_northing_m": y0},
            "px_per_cell": px_per_cell, "pixel_size_m": grid["pixel_size_m"], "transform": grid["transform"],
            "resampling": "bilinear (true colour), nearest (SCL screening)",
            "array": array_path.name, "array_shape": list(image.shape), "array_dtype": "uint8",
            "array_row_order": "row 0 = southern edge (scenario grid convention); preview PNG is north-up",
            "array_sha256": sha256(array_path.read_bytes()).hexdigest(),
            "license": "Copernicus Sentinel data terms (free, full and open)",
            "attribution": f"Contains modified Copernicus Sentinel data {primary['properties']['datetime'][:4]}",
            "retrieved_at_utc": _iso(datetime.now(timezone.utc)),
        }
        manifest = {"schema_version": SCHEMA_VERSION, "seed": None,
                    "units": {"coordinates": "m", "pixel_size": "m", "time": "UTC"},
                    "created_at_utc": _iso(datetime.now(timezone.utc)), "activations": sources}
        (output_dir / "sources.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        print(f"{activation}: {len(used)} scene(s), primary {primary['id']} "
              f"({contributions[0]:.1%} of pixels) -> {array_path.name}", flush=True)
    return sources


def _read_activation_image(directory: Path, activation: str, source: dict) -> tuple[np.ndarray, str]:
    path = directory / local_filename(source.get("array"), directory / "sources.json")
    if path.is_symlink():
        raise ValueError(f"{path}: imagery array must not be a symbolic link")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read imagery for {activation}: {path}") from exc
    digest = sha256(raw).hexdigest()
    if digest != source.get("array_sha256"):
        raise ValueError(f"{path}: imagery hash mismatch for {activation}")
    try:
        image = np.lib.format.read_array(BytesIO(raw), allow_pickle=False)
        grid, px = source["grid"], source["px_per_cell"]
        target_grid(grid["rows"], grid["cols"], grid["cell_size_m"],
                    grid["origin_utm_easting_m"], grid["origin_utm_northing_m"], px)
    except (ValueError, KeyError, TypeError, EOFError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    expected_shape = (grid["rows"] * px, grid["cols"] * px, 3)
    if image.shape != expected_shape or source.get("array_shape", list(expected_shape)) != list(image.shape):
        raise ValueError(f"{path}: imagery array shape disagrees with manifest for {activation}")
    if image.dtype != np.uint8 or source.get("array_dtype", "uint8") != image.dtype.name:
        raise ValueError(f"{path}: imagery array dtype disagrees with manifest for {activation}")
    return image, digest


def read_imagery_manifest(directory: Path) -> dict:
    path = directory / "sources.json"
    manifest = read_json_object(path)
    sources = manifest.get("activations")
    if manifest.get("schema_version") != SCHEMA_VERSION or not isinstance(sources, dict) or not sources:
        raise ValueError(f"{path}: expected an imagery manifest with activations")
    try:
        arrays = [local_filename(source["array"], path) for source in sources.values()]
        if len(set(arrays)) != len(arrays) or "sources.json" in arrays:
            raise ValueError("imagery array filenames must be distinct and cannot be sources.json")
        for source in sources.values():
            grid = source["grid"]
            target_grid(grid["rows"], grid["cols"], grid["cell_size_m"],
                        grid["origin_utm_easting_m"], grid["origin_utm_northing_m"], source["px_per_cell"])
            if not isinstance(source["crs"], str) or not isinstance(source["array_sha256"], str):
                raise ValueError("invalid imagery CRS or digest")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return manifest


def imagery_inputs(directory: Path | str | None) -> list[Path]:
    """Files that a command reads from an imagery folder."""
    if not directory:
        return []
    directory = Path(directory)
    manifest = directory / "sources.json"
    if not manifest.is_file():
        return [manifest]
    return [manifest, *(directory / source["array"] for source in read_imagery_manifest(directory)["activations"].values())]


def downsample_imagery(source_dir: Path | str, output_dir: Path | str, factor: int = 2) -> dict:
    """Write a copy of an imagery directory with ``factor`` x ``factor`` mean-pooled pixels.

    Keeps the grid, CRS and provenance; updates pixels per cell, pixel size,
    shape and hash, and records the derivation. Used for 4 px per cell (D-64).
    """
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    check_new_directory(output_dir, ValueError)
    manifest = read_imagery_manifest(source_dir)
    if type(factor) is not int or factor <= 0:
        raise ValueError("downsample factor must be a positive integer")
    checked = {}
    for activation, source in manifest["activations"].items():
        if source["px_per_cell"] % factor:
            raise ValueError(f"{activation}: {source['px_per_cell']} px per cell is not divisible by {factor}")
        checked[activation] = _read_activation_image(source_dir, activation, source)
    with staged_directory(output_dir) as stage:
        for activation, source in manifest["activations"].items():
            validated, digest = checked[activation]
            image = validated.astype(np.float32)
            h, w, _ = image.shape
            small = np.rint(image.reshape(h // factor, factor, w // factor, factor, 3).mean(axis=(1, 3))).astype(np.uint8)
            np.save(stage / source["array"], small)
            transform = source.get("transform")
            if transform is not None:
                # Same top-left corner, coarser pixels: the affine scale must follow pixel_size_m.
                transform = [transform[0] * factor, transform[1] * factor, transform[2],
                             transform[3] * factor, transform[4] * factor, transform[5]]
            source.update(px_per_cell=source["px_per_cell"] // factor, pixel_size_m=source["pixel_size_m"] * factor,
                          array_shape=list(small.shape), **({"transform": transform} if transform is not None else {}),
                          array_sha256=sha256((stage / source["array"]).read_bytes()).hexdigest(),
                          derived_from={"imagery_dir": str(source_dir), "pooling": f"{factor}x{factor} mean",
                                        "source_sha256": digest})
        manifest["created_at_utc"] = _iso(datetime.now(timezone.utc))
        (stage / "sources.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return manifest


def _check_activation_grid(scenario: dict, source: dict) -> None:
    family_grid([scenario])
    g, expected = scenario["grid"], source["grid"]
    if (int(g["rows"]), int(g["cols"])) != (expected["rows"], expected["cols"]) or any(
        abs(float(g[k]) - float(expected[k])) > 1e-3
        for k in ("cell_size_m", "origin_utm_easting_m", "origin_utm_northing_m")
    ) or scenario["crs"]["code"] != source["crs"]:
        raise ValueError(f"imagery grid disagrees with scenario {scenario.get('scenario_id')}")


def validate_activation_images(directory: Path, sources: dict, scenarios: list[dict]) -> None:
    """Check each case against the manifest and verify each referenced raster once."""
    verified = set()
    for scenario in scenarios:
        activation = scenario["activation_id"]
        source = sources[activation]
        _check_activation_grid(scenario, source)
        if activation not in verified:
            _read_activation_image(directory, activation, source)
            verified.add(activation)


def load_activation_image(imagery_dir: Path | str, scenario: dict) -> np.ndarray:
    """Return the [rows*px, cols*px, 3] uint8 base image for a scenario, row 0 south.

    Rejects images whose recorded grid, CRS or hash disagree with the scenario.
    """
    imagery_dir = Path(imagery_dir)
    manifest = read_imagery_manifest(imagery_dir)
    source = manifest["activations"].get(scenario["activation_id"])
    if source is None:
        raise KeyError(f"no imagery for {scenario['activation_id']}")
    _check_activation_grid(scenario, source)
    image, _ = _read_activation_image(imagery_dir, scenario["activation_id"], source)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scenarios_dir", type=Path, help="scenario family, or an imagery dir with --downsample")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--downsample", type=int, help="mean-pool an existing imagery dir by this factor instead")
    parser.add_argument("--px-per-cell", type=int, default=DEFAULT_PX_PER_CELL)
    parser.add_argument("--margin-days", type=int, default=DEFAULT_MARGIN_DAYS,
                        help="days from the cutoff to activation (the window ends 14 days before activation by default)")
    parser.add_argument("--window-days", type=int, default=DEFAULT_WINDOW_DAYS,
                        help="days of imagery before the cutoff, default 75 days (89 to 14 days before activation by default)")
    parser.add_argument("--activations", nargs="+", help="acquire only these incidents (default: all in the family)")
    args = parser.parse_args()
    try:
        if args.downsample is not None:
            downsample_imagery(args.scenarios_dir, args.output_dir, args.downsample)
            return
        acquire_imagery(args.scenarios_dir, args.output_dir, px_per_cell=args.px_per_cell,
                        margin_days=args.margin_days, window_days=args.window_days, activations=args.activations)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"{args.scenarios_dir}: {exc}")


if __name__ == "__main__":
    main()
