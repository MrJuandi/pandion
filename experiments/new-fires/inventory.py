"""Inventory of wildfires that Pandion does not use yet (docs/NEW_FIRES.md). No aircraft, network or rule flies here.

    inventory.py --out DIR [--limit N] [--clc2018 FILE]

Reads the public Copernicus Rapid Mapping catalogue (2023 on), downloads the first delineation of each European
wildfire area and its CORINE land cover, and applies the criteria of docs/NEW_FIRES.md with the scenario builder of the
repository. Downloads are kept in DIR/raw, so a stopped run continues where it was. Writes DIR/inventory.json. If the
CORINE service does not answer or a download does not finish, those areas are left pending and the exit code is 75: run it
again later. With --clc2018 the land cover is read from that CORINE 2018 GeoPackage and the service is not asked.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException
from io import BytesIO
import json
from math import cos, hypot, radians
from pathlib import Path
import random
import sys
import time
import types
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np

from pandion import cems_catalog as catalog
from pandion.geodesy import utm_to_wgs84, utm_zone_from_lon
from pandion.geographic_family import select_scooping_source, slice_tactical_aoi
from pandion.identity import incident_group
from pandion.policy_artifact import atomic_write

try:
    from pandion.ignition_family import ignition_candidates
    from pandion.multi_ignition_family import FOCI_RANGE, sample_foci
except ImportError:  # these rules need only numpy, but their modules import the trainer, which needs more
    sys.modules["pandion.geographic_ppo"] = types.SimpleNamespace(load_geographic_split=None)
    from pandion.ignition_family import ignition_candidates
    from pandion.multi_ignition_family import FOCI_RANGE, sample_foci
    del sys.modules["pandion.geographic_ppo"]  # nobody else may find the stand-in

API = "https://rapidmapping.emergency.copernicus.eu/backend/dashboard-api"
EUROPE = (-10.0, 34.0, 30.0, 72.0)  # west, south, east, north: UTM 29 to 35, inside CORINE 2018
EUROPEAN_COUNTRIES = {  # as the catalogue names them; the box alone also holds North Africa
    "Albania", "Austria", "Belgium", "Bosnia and Herzegovina", "Bulgaria", "Croatia", "Czech Republic", "Czechia", "Denmark", "Estonia",
    "Finland", "France", "Germany", "Greece", "Hungary", "Iceland", "Ireland", "Italy", "Kosovo", "Latvia", "Liechtenstein", "Lithuania",
    "Luxembourg", "Malta", "Montenegro", "Netherlands", "North Macedonia", "Norway", "Poland", "Portugal", "Romania", "Serbia", "Slovakia",
    "Slovenia", "Spain", "Sweden", "Switzerland", "United Kingdom"}
REVIEWED = {"EMSR667", "EMSR682", "EMSR887", "EMSR905"}  # rejected in D-75
WINDOW, CELL_M = 40, 100.0
MIN_BURNT_HA, MIN_WINDOW_BURNT, MIN_BURNABLE, MIN_DISTANCE_KM, MAX_WATER_KM = 300.0, 100, 0.5, 10.0, 30.0
DRY_SHRUB, LIKELY_DIFFICULT = 145, 0.30
PENDING = "pending: the CORINE service did not answer"
KNOWN = json.loads((Path(__file__).parent / "known_windows.json").read_text())


class Pending(Exception):
    """A service is not answering: nothing is known yet, and it is worth asking again later."""


def refused(error: Exception) -> bool:
    """The request itself is wrong: trying again would not help."""
    return isinstance(error, HTTPError) and error.code < 500 and error.code not in (403, 408, 429)


def whole_zip(data: bytes) -> None:
    if ZipFile(BytesIO(data)).testzip():
        raise BadZipFile("damaged file")


def get(url: str, check=json.loads) -> bytes:
    """Download ``url``; ``check`` raises if the bytes are not whole, because some servers do not say how many they will send."""
    for attempt in range(5):
        try:
            with urlopen(url, timeout=120) as response:
                data = response.read()
            check(data)
            return data
        except (OSError, HTTPException, ValueError, BadZipFile) as error:  # a download cut short is one of the last three
            if refused(error):
                raise
            if attempt == 4:
                raise Pending("pending: a download did not finish") from error
            time.sleep(5 * (attempt + 1))
    raise AssertionError


def distance_km(a, b) -> float:
    return hypot((a[0] - b[0]) * cos(radians((a[1] + b[1]) / 2)) * 111.32, (a[1] - b[1]) * 110.9)


def cover_service_answers() -> bool:
    """One small query, so that an outage does not cost the retries of every area."""
    query = "?where=1%3D1&geometry=-0.95,42.3,-0.94,42.31&geometryType=esriGeometryEnvelope&inSR=4326&returnCountOnly=true&f=json"
    try:
        with urlopen(catalog.CLC2018_QUERY_URL + query, timeout=60) as response:
            return "count" in json.loads(response.read())
    except (OSError, HTTPException, ValueError):
        return False


def reasons(row: dict) -> list[str]:
    """Criteria that an area does not meet, in the order of docs/NEW_FIRES.md; empty when it is a candidate.

    Before its land cover is known, only the criteria that do not need it are judged.
    """
    mapped = "burnable_share" in row
    checks = [(row["burnt_ha"] < MIN_BURNT_HA, "burnt area under 300 ha"),
              (min(row["window_shape"]) < WINDOW, "area narrower than the 4 km window"),
              (row["window_burnt_cells"] < MIN_WINDOW_BURNT, "under 100 burnt cells in the window"),
              (mapped and row["burnable_share"] < MIN_BURNABLE, "under half of the window is burnable"),
              (mapped and not row["two_foci"], "no room for two separate ignitions"),
              (mapped and (row["water_km"] is None or row["water_km"] > MAX_WATER_KM), "no water to scoop within 30 km"),
              (row["nearest_km"] < MIN_DISTANCE_KM, "within 10 km of a fire already used")]
    return [text for failed, text in checks if failed]


def products(code: str, raw: Path) -> list[dict]:
    """First delivered delineation of each area of an activation, or its grading when there is none."""
    path = raw / f"{code}.json"
    if not path.exists():
        atomic_write(path, get(f"{API}/public-activations/?code={code}"))
    found = []
    for area in json.loads(path.read_text())["results"][0]["aois"]:
        ready = [p for p in area["products"] if not p["monitoring"] and p.get("downloadPath")
                 and p["type"] in ("DEL", "GRA") and (p.get("version") or {}).get("statusCode") == "F"]
        ready.sort(key=lambda p: p["type"] != "DEL")
        found.append({"code": code, "aoi": f"AOI{area['number']:02d}", "place": area["name"], "product": ready[0] if ready else None})
    return found


def bounds_of(archive: Path) -> tuple[float, float, float, float]:
    with ZipFile(archive) as z:
        names = [n for n in z.namelist() if n.endswith(".json")]
        if not any("observedEventA" in n for n in names) or not any("areaOfInterestA" in n for n in names):
            raise ValueError("package without burnt area")
        data = catalog._read_layer(z, next(n for n in names if "areaOfInterestA" in n))
    points: list = []

    def collect(value) -> None:
        if value and isinstance(value[0], (int, float)):
            points.append(value[:2])
        else:
            for item in value:
                collect(item)
    for feature in data["features"]:
        collect(feature["geometry"]["coordinates"])
    x, y = np.array(points, dtype=float).T
    return float(x.min()), float(y.min()), float(x.max()), float(y.max())


def incident(area: dict, archive: Path) -> dict:
    """Catalogue entry of an area that no split uses yet."""
    west, south, east, north = bounds_of(archive)
    entry = catalog._rapid_mapping_incident(f"{area['code']}_{area['aoi']}", area["code"], area["aoi"], area["place"], "", "",
                                            utm_zone_from_lon((west + east) / 2), (west - 0.01, south - 0.01, east + 0.01, north + 0.01), "",
                                            sha256(archive.read_bytes()).hexdigest(), 0.0, "")
    entry["default_split"] = "unassigned"
    return entry


def build(area: dict, raw: Path, row: dict, cover_ready: bool, clc2018: Path | None = None) -> None:
    """Add to ``row`` the 4 km window that the repository would use for this area and what the criteria need to know."""
    key, product = f"{area['code']}_{area['aoi']}", area["product"]
    archive = raw / f"{key}.zip"
    if not archive.exists():
        atomic_write(archive, get(product["downloadPath"], whole_zip))
    entry = incident(area, archive)
    zone = entry["utm_zone"]
    cover = raw / f"{key}_clc2018.geojson"
    catalog.ACTIVATIONS[key] = entry
    try:
        # The window depends only on the burnt area, so CORINE is asked for the window and not for the whole area.
        empty = raw / "empty.geojson"
        empty.write_bytes(catalog.landcover_bytes([], []))
        entry["products"]["del"]["landcover_sha256"] = sha256(empty.read_bytes()).hexdigest()
        first = catalog.build_cems_scenario(key, archive, CELL_M, landcover_path=empty)
        if not first["initial_perimeter"]["burned_cells_count"]:
            raise ValueError("empty burnt area")
        window = slice_tactical_aoi(first, window_rows=WINDOW, window_cols=WINDOW)
        x, y = window["origin_utm_easting_m"], window["origin_utm_northing_m"]
        width, height = window["cols"] * CELL_M, window["rows"] * CELL_M
        centre = utm_to_wgs84(x + width / 2, y + height / 2, zone=zone)
        nearest = min((distance_km(centre, point), name) for name, point in KNOWN.items())
        row.update({"centre_lon_lat": list(centre), "utm_zone": zone,
                    "burnt_ha": first["initial_perimeter"]["rasterized_area_ha"], "window_shape": [window["rows"], window["cols"]],
                    "window_burnt_cells": int(np.sum(window["burn_mask"])), "nearest_km": nearest[0], "nearest_used": nearest[1],
                    "package_sha256": sha256(archive.read_bytes()).hexdigest()})
        if reasons(row):
            return
        dlat = MAX_WATER_KM / 110.9
        dlon = dlat / cos(radians(centre[1]))
        near = (centre[0] - dlon, centre[1] - dlat, centre[0] + dlon, centre[1] + dlat)
        if not cover_ready:
            raise Pending(PENDING)
        if not cover.exists():
            corners = np.array([utm_to_wgs84(x + a * width, y + b * height, zone=zone) for a in (0, 1) for b in (0, 1)])
            box = (*(corners.min(axis=0) - 0.005), *(corners.max(axis=0) + 0.005))
            try:
                land, water_bodies = catalog.clc2018_extract(box, near, clc2018)
            except (OSError, HTTPException, ValueError) as exc:
                if clc2018 or refused(exc):  # a local file does not get better by waiting
                    raise
                raise Pending(PENDING) from exc
            atomic_write(cover, catalog.landcover_bytes(land, water_bodies, clc2018 and catalog.file_source(clc2018)))
        entry["products"]["del"]["landcover_sha256"] = sha256(cover.read_bytes()).hexdigest()
        if not json.loads(cover.read_text())["features"]:
            raise ValueError("no CORINE 2018 cover")
        full = catalog.build_cems_scenario(key, archive, CELL_M, landcover_path=cover)
        window = slice_tactical_aoi(full, window_rows=WINDOW, window_cols=WINDOW)
        middle = (x + width / 2, y + height / 2)
        try:
            fresh = select_scooping_source(full, middle)
        except ValueError:
            fresh = None
        try:
            sea = catalog.nearest_sea_point(catalog.clc2018_sea(near, clc2018), middle, zone, MAX_WATER_KM * 1000)
        except (OSError, HTTPException, ValueError) as exc:
            if clc2018 or refused(exc):
                raise
            raise Pending(PENDING) from exc
        fresh_km, sea_km = (source and hypot(source["utm_easting_m"] - middle[0], source["utm_northing_m"] - middle[1]) / 1000
                            for source in (fresh, sea))
        water_km, water = min(((km, source) for km, source in ((fresh_km, fresh), (sea_km, sea)) if source),
                              key=lambda pair: pair[0], default=(None, None))
    finally:
        del catalog.ACTIVATIONS[key]
    fuel = np.array(window["fuel_grid"])
    cells = ignition_candidates(window)
    row.update({"burnable_share": round(float((fuel > 0).mean()), 3), "dry_shrub_share": round(float((fuel == DRY_SHRUB).mean()), 3),
                "main_fuels": dict(Counter(map(str, fuel.ravel().tolist())).most_common(3)),
                "two_foci": any(len(sample_foci(cells, FOCI_RANGE[0], random.Random(k))) == FOCI_RANGE[0] for k in range(20)),
                "water_km": water_km, "fresh_water_km": fresh_km, "sea_km": sea_km, "water": water,
                "landcover_sha256": sha256(cover.read_bytes()).hexdigest()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="only the first activations, to try the command")
    parser.add_argument("--clc2018", type=Path, metavar="FILE", help="CORINE 2018 GeoPackage to read instead of the service")
    args = parser.parse_args()
    if args.clc2018:
        try:  # a tiny box, only to check that the file can be read
            catalog.read_clc2018(args.clc2018, (10.0, 52.0, 10.0001, 52.0001))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    raw = args.out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    listing = raw / "activations.json"
    if not listing.exists():
        atomic_write(listing, get(f"{API}/public-activations-info/?limit=1000"))
    activations = json.loads(listing.read_text())["results"]
    used = {incident_group(name) for name in KNOWN}
    fires, skipped = [], Counter()
    for item in sorted(activations, key=lambda a: a["code"]):
        lon, lat = map(float, item["centroid"].replace("POINT", "").strip(" ()").split())
        if item["category"] != "Wildfire":
            continue
        inside = EUROPE[0] <= lon <= EUROPE[2] and EUROPE[1] <= lat <= EUROPE[3]
        if not inside or not EUROPEAN_COUNTRIES.intersection(item["countries"]):
            skipped["outside Europe"] += 1
        elif item["code"] in used | REVIEWED:
            skipped["used or reviewed before"] += 1
        else:
            fires.append(item)
    cover_ready = bool(args.clc2018) or cover_service_answers()
    print(f"CORINE read from {args.clc2018}" if args.clc2018 else f"CORINE service answers: {cover_ready}", flush=True)
    rows, taken = [], {}
    for item in fires[:args.limit]:
        try:
            areas = products(item["code"], raw)
        except Pending as reason:  # the page of this fire; the others go on
            rows.append({"id": item["code"], "fire": item["code"], "countries": item["countries"], "event": item["eventTime"][:10],
                         "rejected": [str(reason)]})
            print(item["code"], reason, flush=True)
            continue
        for area in areas:
            row = {"id": f"{area['code']}_{area['aoi']}", "fire": area["code"], "place": area["place"],
                   "countries": item["countries"], "event": item["eventTime"][:10]}
            rows.append(row)
            if area["product"] is None:
                row["rejected"] = ["no finished burnt-area product"]
                continue
            row["product"], row["source_url"] = area["product"]["type"], area["product"]["downloadPath"]
            try:
                build(area, raw, row, cover_ready, args.clc2018)
                row["rejected"] = reasons(row)
            except Pending as reason:
                row["rejected"] = [str(reason)]
            except (ValueError, KeyError, IndexError, TypeError, BadZipFile, OSError) as error:
                row["rejected"], row["error"] = ["could not be built"], f"{type(error).__name__}: {error}"[:300]
            if not row["rejected"]:
                close = [name for name, point in taken.items() if distance_km(row["centre_lon_lat"], point) < MIN_DISTANCE_KM]
                if close:
                    row["rejected"] = [f"within 10 km of {close[0]}"]
                else:
                    taken[row["id"]] = row["centre_lon_lat"]
                    row["likely_difficult"] = row["dry_shrub_share"] >= LIKELY_DIFFICULT
            print(row["id"], row["countries"], row.get("dry_shrub_share"), row["rejected"] or "candidate", row.get("error", ""), flush=True)
    good = [row for row in rows if not row["rejected"]]
    summary = {"wildfires_in_catalogue": len(fires) + sum(skipped.values()), "skipped": dict(skipped), "fires_reviewed": len(fires[:args.limit]),
               "areas_reviewed": len(rows), "candidate_areas": len(good), "candidate_fires": len({r["fire"] for r in good}),
               "likely_difficult_areas": sum(r["likely_difficult"] for r in good),
               "likely_difficult_fires": len({r["fire"] for r in good if r["likely_difficult"]}),
               "first_reason_of_rejection": dict(Counter(r["rejected"][0].split(" of EMSR")[0] for r in rows if r["rejected"]))}
    record = {"retrieved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "summary": summary, "areas": rows}
    atomic_write(args.out / "inventory.json", json.dumps(record, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1))
    if any(reason.startswith("pending") for row in rows for reason in row["rejected"]):
        sys.exit(75)


if __name__ == "__main__":
    try:
        main()
    except Pending as reason:  # the catalogue itself; what was downloaded is kept
        print(reason)
        sys.exit(75)
