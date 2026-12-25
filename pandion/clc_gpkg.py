"""CORINE Land Cover 2018 polygons read from a local GeoPackage, with the standard library and numpy.

The file is the European vector layer ``U2018_CLC2018_V2020_20u1`` in ETRS89 / LAEA (EPSG:3035). Features have the
same form as those of the web service that ``cems_catalog`` queries: OBJECTID, Code_18 and a GeoJSON geometry in WGS84.

A polygon belongs to a box when the closed polygon, its vertices converted to WGS84 and joined by straight segments in
longitude and latitude (as GeoJSON draws it), meets the closed longitude/latitude box; holes do not count and touching
does. The box is only curved in EPSG:3035, where it is used just to pick candidates from the R-tree of the file, with a
margin.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import md5
from pathlib import Path
import sqlite3
import struct
from typing import Any, Sequence

import numpy as np

from .geodesy import laea_to_wgs84, wgs84_to_laea

LAYER = "U2018_CLC2018_V2020_20u1"
# The copy on Zenodo (CC BY 4.0), recognised by its checksum; another download of the layer records no record.
ZENODO_MD5 = "bab40dd61531320f69921137fe68491f"
ZENODO_RECORD = "https://zenodo.org/records/11549846"
_MARGIN_M = 100.0  # candidates only: far more than a straight segment bends between the two coordinate systems


def file_source(path: Path) -> dict[str, Any]:
    """Name, MD5 and, if known, public record of the file, to be written into what is made from it."""
    path = Path(path)
    stat = path.stat()
    digest = _md5(str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    return {"file": path.name, "md5": digest, "record": ZENODO_RECORD if digest == ZENODO_MD5 else None}


@lru_cache(maxsize=4)
def _md5(path: str, size: int, mtime_ns: int) -> str:
    digest = md5(usedforsecurity=False)
    with open(path, "rb") as stream:
        while block := stream.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _check_length(path: Path) -> None:
    """Refuse what is not SQLite or is shorter than its own header says."""
    with open(path, "rb") as stream:
        header = stream.read(100)
    if len(header) < 100 or not header.startswith(b"SQLite format 3\x00"):
        raise ValueError(f"{path}: not a GeoPackage (no SQLite header)")
    page = struct.unpack(">H", header[16:18])[0]
    page = 65536 if page == 1 else page
    pages = struct.unpack(">I", header[28:32])[0]
    # The page count of the header is only valid when these two counters agree.
    if pages and header[24:28] == header[92:96] and path.stat().st_size < page * pages:
        raise ValueError(f"{path}: truncated ({path.stat().st_size} of {page * pages} bytes)")


def _layer(connection: sqlite3.Connection, path: Path) -> tuple[str, str]:
    """Geometry column and feature id column of the CORINE layer, after checking it is the expected one."""
    row = connection.execute(
        "SELECT g.column_name, s.organization_coordsys_id, s.definition FROM gpkg_geometry_columns g "
        "JOIN gpkg_spatial_ref_sys s ON s.srs_id = g.srs_id WHERE g.table_name = ?", (LAYER,)).fetchone()
    if row is None:
        raise ValueError(f"{path}: not the CORINE 2018 GeoPackage (no layer {LAYER})")
    column, code, definition = row
    text = str(definition)
    if str(code) != "3035" and not all(part in text for part in (
            "Lambert_Azimuthal_Equal_Area", "4321000", "3210000")):
        raise ValueError(f"{path}: layer {LAYER} is not in EPSG:3035")
    columns = connection.execute(f"PRAGMA table_info({_quoted(LAYER)})").fetchall()
    keys = [c[1] for c in columns if c[5]]
    missing = {"OBJECTID", "Code_18", column} - {c[1] for c in columns}
    if missing or len(keys) != 1:
        raise ValueError(f"{path}: layer {LAYER} lacks {', '.join(sorted(missing)) or 'a feature id'}")
    return column, keys[0]


def _polygons(blob: bytes) -> list[list[np.ndarray]]:
    """Polygons (lists of rings, each an (n, 2) array of x, y) of a GeoPackage geometry."""
    if blob[:2] != b"GP" or blob[3] & 0x20:
        raise ValueError("not a standard GeoPackage geometry")
    if blob[3] & 0x10:  # empty
        return []
    envelope = (0, 32, 48, 48, 64)[(blob[3] >> 1) & 7]
    offset = 8 + envelope
    polygons: list[list[np.ndarray]] = []

    def read() -> None:
        nonlocal offset
        order = "<" if blob[offset] else ">"
        code, count = struct.unpack_from(order + "II", blob, offset + 1)
        offset += 9
        kind, dimensions = code % 1000, (2, 3, 3, 4)[code // 1000]
        if kind == 6:
            for _ in range(count):
                read()
            return
        if kind != 3:
            raise ValueError(f"geometry type {code} is not a polygon")
        rings = []
        for _ in range(count):
            points = struct.unpack_from(order + "I", blob, offset)[0]
            values = np.frombuffer(blob, dtype=order + "f8", count=points * dimensions, offset=offset + 4)
            offset += 4 + 8 * points * dimensions
            rings.append(values.reshape(points, dimensions)[:, :2].astype(float))
        if rings:
            polygons.append(rings)

    read()
    return polygons


def _meets(polygons: list[list[np.ndarray]], box: Sequence[float]) -> bool:
    """Whether the closed polygons meet the closed box (both in the same plane coordinates)."""
    west, south, east, north = box
    inside = False
    for rings in polygons:
        for ring in rings:
            x0, y0 = ring[:-1, 0], ring[:-1, 1]
            x1, y1 = ring[1:, 0], ring[1:, 1]
            near = ((np.minimum(x0, x1) <= east) & (np.maximum(x0, x1) >= west)
                    & (np.minimum(y0, y1) <= north) & (np.maximum(y0, y1) >= south))
            if near.any():
                # A segment whose own box overlaps misses the box only if all four corners are on one side of it.
                sides = np.stack([(x1[near] - x0[near]) * (cy - y0[near]) - (y1[near] - y0[near]) * (cx - x0[near])
                                  for cx in (west, east) for cy in (south, north)])
                if ((sides.min(axis=0) <= 0) & (sides.max(axis=0) >= 0)).any():
                    return True
            # No boundary reaches the box, so it is wholly inside or outside: test one corner (even-odd rule).
            crosses = (y0 > south) != (y1 > south)
            at = x0[crosses] + (x1[crosses] - x0[crosses]) * (south - y0[crosses]) / (y1[crosses] - y0[crosses])
            inside ^= bool(np.count_nonzero(west < at) % 2)
    return inside


def read_clc2018(path: Path, bounds: Sequence[float], code: str | None = None) -> list[dict[str, Any]]:
    """Features of the file that meet the WGS84 box (west, south, east, north), ordered by OBJECTID.

    ``code`` keeps one Code_18 class. The box is rounded to 6 decimals, as it is in the service request.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: CORINE 2018 GeoPackage not found")
    box = [float(f"{v:.6f}") for v in bounds]
    west, south, east, north = box
    if not (west < east and south < north):
        raise ValueError(f"invalid box {box}")
    _check_length(path)
    steps = np.linspace(0.0, 1.0, 201)
    lons, lats = west + (east - west) * steps, south + (north - south) * steps
    x, y = wgs84_to_laea(np.concatenate([lons, lons, np.full(201, west), np.full(201, east)]),
                         np.concatenate([np.full(201, south), np.full(201, north), lats, lats]))
    connection = None
    try:
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        column, key = _layer(connection, path)
        query = (f"SELECT t.OBJECTID, t.Code_18, t.{_quoted(column)} FROM {_quoted(f'rtree_{LAYER}_{column}')} r "
                 f"JOIN {_quoted(LAYER)} t ON t.{_quoted(key)} = r.id "
                 "WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?")
        values: list[Any] = [float(x.min()) - _MARGIN_M, float(x.max()) + _MARGIN_M,
                             float(y.min()) - _MARGIN_M, float(y.max()) + _MARGIN_M]
        if code is not None:
            query += " AND t.Code_18 = ?"
            values.append(code)
        features = []
        for object_id, class_code, blob in connection.execute(query + " ORDER BY t.OBJECTID", values):
            try:
                polygons = [[np.column_stack(laea_to_wgs84(r[:, 0], r[:, 1])) for r in rings]
                            for rings in _polygons(blob)]
                if not all(np.isfinite(r).all() for rings in polygons for r in rings):
                    raise ValueError("non-finite coordinates")
            except (ValueError, struct.error, IndexError, TypeError) as exc:
                raise ValueError(f"{path}: bad geometry in OBJECTID {object_id}: {exc}") from exc
            if not _meets(polygons, box):
                continue
            coordinates = [[r.tolist() for r in rings] for rings in polygons]
            geometry = ({"type": "Polygon", "coordinates": coordinates[0]} if len(coordinates) == 1
                        else {"type": "MultiPolygon", "coordinates": coordinates})
            features.append({"type": "Feature", "properties": {"OBJECTID": object_id, "Code_18": str(class_code)},
                             "geometry": geometry})
    except sqlite3.Error as exc:
        raise ValueError(f"{path}: cannot read the CORINE 2018 GeoPackage (damaged or truncated?): {exc}") from exc
    finally:
        if connection is not None:
            connection.close()
    return features
