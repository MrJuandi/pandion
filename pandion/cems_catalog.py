"""Copernicus Emergency Management Service (CEMS) multi-incident catalog and scenario builder.

This module provides unified ingestion for multiple Copernicus wildfire activations:
- EMSR578: Artesa de Segre (Lleida, Catalonia / UTM Zone 31N)
- EMSR590: Las Hurdes / Sierra de Francia (Cáceres, Extremadura / UTM Zone 30N)
- EMSR592: Landiras / La Teste-de-Buch (Gironde / Landes, France / UTM Zone 30N)
- EMSR600: Massarosa (Lucca, Tuscany, Italy / UTM Zone 32N)

All activations are georeferenced to standard ETRS89 / UTM (Zones 29N, 30N, 31N, 32N)
with CORINE Land Cover crosswalked to Scott & Burgan 40 fuel models.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
from http.client import HTTPException
import json
import math
import time
from pathlib import Path, PurePosixPath, PureWindowsPath
from stat import S_ISLNK
from typing import Any, Sequence
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

import numpy as np

from .clc_gpkg import file_source, read_clc2018
from .policy_artifact import _finite_float, atomic_write, file_hash, local_filename, protect_inputs
from .geodesy import utm_to_wgs84, wgs84_to_utm
from .pilot_emsr578 import (
    CORINE_TO_SCOTT_BURGAN as EMSR578_CORINE_CROSSWALK,
    _points_in_polygon,
)

SCHEMA_VERSION = "nightjar-cems-scenario-0.1"
BASE_URL_TEMPLATE = "https://cems-mapping-website.s3.eu-west-1.amazonaws.com/static/activations/{activation}/"
RAPID_MAPPING_URL_TEMPLATE = "https://rapidmapping.emergency.copernicus.eu/backend/{activation}/{aoi}/{product}_PRODUCT/{activation}_{aoi}_{product}_PRODUCT_{version}.zip"
# Rapid Mapping packages (2023 on) carry no land use or hydrography; their fuel and
# water bodies come from CORINE Land Cover 2018 (D-75), queried from the EEA service.
CLC2018_QUERY_URL = "https://image.discomap.eea.europa.eu/arcgis/rest/services/Corine/CLC2018_WM/MapServer/0/query"
CLC_WATER_BODY_CODE = "512"
CLC_SEA_CODE = "523"
CLC_WATER_SEARCH_MARGIN_DEG = 0.3  # about 30 km around the AOI, the D-70 scooping search radius

# Extended universal CORINE Land Cover -> Scott & Burgan 40 crosswalk
UNIVERSAL_CORINE_CROSSWALK: dict[str, dict[str, Any]] = deepcopy(EMSR578_CORINE_CROSSWALK)
UNIVERSAL_CORINE_CROSSWALK.update({
    "223": {
        "clc_code": "223",
        "clc_name": "Olive groves",
        "sb_model": "NB",
        "sb_code": 0,
        "description": "Nonburnable (tilled olive groves acting as fuelbreaks)",
        "confidence": "High",
        "rationale": "Commercial and traditional olive groves in Spain with tilled bare soil prevent surface spread.",
        "alternatives": [
            {"model": "GR1", "code": 101, "rationale": "Unweeded olive groves with cured grass understory"},
        ],
    },
    "231": {
        "clc_code": "231",
        "clc_name": "Pastures",
        "sb_model": "GR2",
        "sb_code": 102,
        "description": "Low-moderate load, dry climate grass",
        "confidence": "High",
        "rationale": "Herbaceous grazing pastures completely cured during summer heatwaves.",
        "alternatives": [
            {"model": "GR1", "code": 101, "rationale": "Intensively grazed sparse grass"},
        ],
    },
    "322": {
        "clc_code": "322",
        "clc_name": "Moors and heathland",
        "sb_model": "SH6",
        "sb_code": 146,
        "description": "High load, humid/montane shrub (dense heathland / brezales)",
        "confidence": "High",
        "rationale": "Dense Ericaceous heathland (Erica, Calluna, Genista) with high flammable shrub biomass.",
        "alternatives": [
            {"model": "SH5", "code": 145, "rationale": "Drier Mediterranean maquis"},
        ],
    },
    "333": {
        "clc_code": "333",
        "clc_name": "Sparsely vegetated areas",
        "sb_model": "GR1",
        "sb_code": 101,
        "description": "Very low load sparse grass on rocky substrate",
        "confidence": "Medium",
        "rationale": "Steep rocky slopes with scattered tufts of cured grass and dwarf scrub.",
        "alternatives": [
            {"model": "NB", "code": 0, "rationale": "Bare exposed bedrock without continuous fuel"},
        ],
    },
    "411": {
        "clc_code": "411",
        "clc_name": "Inland marshes",
        "sb_model": "NB",
        "sb_code": 0,
        "description": "Nonburnable (water-saturated marshland)",
        "confidence": "High",
        "rationale": "Wetland vegetation saturated with standing water acts as a nonburnable barrier.",
        "alternatives": [],
    },
})


def universal_clc_to_scott_burgan(clc_code: str) -> int:
    """Return Scott & Burgan fuel model integer code for a 3-digit CORINE Land Cover code."""
    clean_code = str(clc_code).split("-")[0].strip()
    entry = UNIVERSAL_CORINE_CROSSWALK.get(clean_code)
    if entry is None:
        return 0
    return int(entry["sb_code"])


# Reviewed CEMS Wildfire Activation Registry
ACTIVATIONS: dict[str, dict[str, Any]] = {
    "EMSR578": {
        "activation_id": "EMSR578",
        "name": "Artesa de Segre",
        "province": "Lleida",
        "region": "Catalonia",
        "country": "Spain",
        "utm_zone": 31,
        "epsg": "EPSG:25831",
        "aoi_bounds_wgs84": (0.5, 41.5, 1.5, 42.5),
        "default_split": "development",
        "source_page": "https://mapping.emergency.copernicus.eu/activations/EMSR578/",
        "products": {
            "del": {
                "stage": "del",
                "product_code": "PRODUCT",
                "acquired_at_utc": "2022-06-17T10:06:00Z",
                "sha256": "4ad2197f1a7ccd4b8da0e63a71f2dbc6aee53d58688c448f25ed9cdf0c01f026",
                "reported_area_ha": 1501.73,
                "vector_filename": "EMSR578_AOI01_DEL_PRODUCT_r1_RTP01_v1_vector.zip",
            },
            "monit01": {
                "stage": "monit01",
                "product_code": "MONIT01",
                "acquired_at_utc": "2022-06-18T10:47:00Z",
                "sha256": "41f4fa2dac9e76d3034e244f9d24f3ae788b05c2557ed2b19a9aff7c8b6e6a9e",
                "reported_area_ha": 2111.21,
                "vector_filename": "EMSR578_AOI01_DEL_MONIT01_r1_RTP01_v1_vector.zip",
            },
            "monit02": {
                "stage": "monit02",
                "product_code": "MONIT02",
                "acquired_at_utc": "2022-06-19T10:42:00Z",
                "sha256": "92b11953975914332507e49f2ca6bb2192be07bcfbcb0e471c37152e68d831ac",
                "reported_area_ha": 2693.19,
                "vector_filename": "EMSR578_AOI01_DEL_MONIT02_r1_RTP01_v1_vector.zip",
            },
        },
    },
    "EMSR590": {
        "activation_id": "EMSR590",
        "name": "Las Hurdes / Sierra de Francia",
        "province": "Cáceres",
        "region": "Extremadura",
        "country": "Spain",
        "utm_zone": 30,
        "epsg": "EPSG:25830",
        "aoi_bounds_wgs84": (-6.6, 40.2, -6.0, 40.7),
        "default_split": "validation",
        "source_page": "https://mapping.emergency.copernicus.eu/activations/EMSR590/",
        "products": {
            "del": {
                "stage": "del",
                "product_code": "PRODUCT",
                "acquired_at_utc": "2022-07-14T10:48:00Z",
                "sha256": "46238c94a62a32144b5d9cb721ecb941bb8b5fa7e24bc7c4f2d8e56575871645",
                "reported_area_ha": 4637.40,
                "vector_filename": "EMSR590_AOI01_DEL_PRODUCT_r1_RTP01_v1_vector.zip",
            },
        },
    },
    "EMSR592": {
        "activation_id": "EMSR592",
        "name": "Landiras / La Teste-de-Buch",
        "province": "Gironde / Landes",
        "region": "Nouvelle-Aquitaine",
        "country": "France",
        "utm_zone": 30,
        "epsg": "EPSG:25830",
        "aoi_bounds_wgs84": (-0.9, 44.2, -0.1, 44.9),
        "default_split": "reserved",
        "source_page": "https://mapping.emergency.copernicus.eu/activations/EMSR592/",
        "products": {
            "del": {
                "stage": "del",
                "product_code": "PRODUCT",
                "acquired_at_utc": "2022-07-17T10:26:00Z",
                "sha256": "8891a611dee603a431b67e82ab86dc6fcd53432e0c3342f359a269ccb48537a2",
                "reported_area_ha": 6726.49,
                "vector_filename": "EMSR592_AOI01_DEL_PRODUCT_r1_RTP01_v1_vector.zip",
            },
        },
    },
    "EMSR600": {
        "activation_id": "EMSR600",
        "name": "Massarosa",
        "province": "Lucca",
        "region": "Tuscany",
        "country": "Italy",
        "utm_zone": 32,
        "epsg": "EPSG:25832",
        "aoi_bounds_wgs84": (10.0, 43.5, 10.7, 44.2),
        "default_split": "reserved",
        "source_page": "https://mapping.emergency.copernicus.eu/activations/EMSR600/",
        "products": {
            "del": {
                "stage": "del",
                "product_code": "PRODUCT",
                "acquired_at_utc": "2022-07-21T10:23:00Z",
                "sha256": "e64eb4fb7f2465888a02615d2adf38278726d7fba413c4e470dfb278728ac2a0",
                "reported_area_ha": 836.73,
                "vector_filename": "EMSR600_AOI01_DEL_PRODUCT_r1_RTP01_v1_vector.zip",
            },
        },
    },
}



def _development_incident(key: str, cems_activation: str, aoi: str, name: str, province: str, region: str,
                          utm_zone: int, bounds: tuple[float, float, float, float], delivered_at_utc: str,
                          sha256_digest: str, burnt_area_ha: float, version: str = "v1") -> dict[str, Any]:
    """Registry entry for an additional Spanish development incident (one AOI of a CEMS activation)."""
    return {
        "activation_id": key,
        "cems_activation": cems_activation,
        "aoi": aoi,
        "name": name,
        "province": province,
        "region": region,
        "country": "Spain",
        "utm_zone": utm_zone,
        "epsg": f"EPSG:{25800 + utm_zone}",
        "aoi_bounds_wgs84": bounds,
        "default_split": "development",
        "source_page": f"https://mapping.emergency.copernicus.eu/activations/{cems_activation}/",
        "products": {
            "del": {
                "stage": "del",
                "product_code": "PRODUCT",
                # Image acquisition time is printed only on the map PDF, which was not retrieved.
                "acquired_at_utc": None,
                "delivered_at_utc": delivered_at_utc,
                "sha256": sha256_digest,
                "reported_area_ha": burnt_area_ha,
                "vector_filename": f"{cems_activation}_{aoi}_DEL_PRODUCT_r1_RTP01_{version}_vector.zip",
            },
        },
    }


# Additional development-only incidents (D-57). Burnt area is the sum of the
# observedEventA ``area`` attributes; delivery times are from the activation page.
ACTIVATIONS.update({
    "EMSR583": _development_incident(
        "EMSR583", "EMSR583", "AOI01", "Castejón de Tornos", "Teruel", "Aragón", 30,
        (-1.6, 40.8, -1.1, 41.3), "2022-06-23T14:48:38Z",
        "59c39487e614c163d9572a827646b1e6e17f959d1933c9938173c31e57e94b06", 1496.74),
    "EMSR625_AOI01": _development_incident(
        "EMSR625_AOI01", "EMSR625", "AOI01", "Bejís", "Castellón", "Comunitat Valenciana", 30,
        (-1.0, 39.6, -0.4, 40.2), "2022-08-19T18:11:46Z",
        "65faa95e0aca6a252584b5ca5b18514ee18607176aeb549a51d00acb69d5fca3", 17525.87),
    "EMSR625_AOI02": _development_incident(
        "EMSR625_AOI02", "EMSR625", "AOI02", "Vall d'Ebo", "Alicante", "Comunitat Valenciana", 30,
        (-0.5, 38.5, 0.2, 39.0), "2022-08-19T17:08:55Z",
        "b19b8ec8b8bc6cec35933a7e2f90df6fb337cd96af3808925c6b8140161e6af2", 9332.3),
    "EMSR602_AOI02": _development_incident(
        "EMSR602_AOI02", "EMSR602", "AOI02", "San Esteban de Valdueza", "León", "Castilla y León", 29,
        (-6.9, 42.2, -6.3, 42.7), "2022-07-22T00:00:00Z",
        "ccd2e91ae04605336be7935dae6d583aeefa9d095a6345b214484d13c617f5cb", 1404.7),
    "EMSR602_AOI04": _development_incident(
        "EMSR602_AOI04", "EMSR602", "AOI04", "Cebreros", "Ávila", "Castilla y León", 30,
        (-4.7, 40.3, -4.2, 40.7), "2022-07-22T00:00:00Z",
        "7911b3c74855b1148e443945c792abe21314471ae3331297a05dfc9210237e1c", 4096.7),
})

# Further development-only incidents (D-73): every mainland-Spain wildfire
# delineation package on the CEMS mapping site (2019-2022) that carries the
# naturalLandUseA, observedEventA and areaOfInterestA layers. Later Rapid Mapping
# packages (2023 onwards) no longer include land use and are not usable as is.
# Burnt area is the observedEventA polygon area (EMSR365 and EMSR375 have no area
# attribute; elsewhere it matches the attribute sum within 2 ha). Delivery time is
# the earliest file timestamp in the package; no time zone is recorded there.
# EMSR457's AOI is labelled 'Patras' in the package, but its geometry lies in
# Almonaster la Real (Huelva), the activation's location.
ACTIVATIONS.update({
    "EMSR365": _development_incident(
        "EMSR365", "EMSR365", "AOI01", "Torre de l'Espanyol", "Tarragona", "Catalonia", 31,
        (0.3, 41.1, 0.9, 41.6), "2019-06-28T17:43:24Z",
        "7824a7ab7c43bd0ef2fd58abcfc9b02304cd07885f323fa42eca5fea07360aa6", 5043.9),
    "EMSR375": _development_incident(
        "EMSR375", "EMSR375", "AOI01", "Real Sitio de San Ildefonso", "Segovia", "Castilla y León", 30,
        (-4.1, 40.8, -3.8, 41.0), "2019-08-05T23:38:56Z",
        "3d053a7b5d110a8057e10dd8191bba1d1c873b69fc265bc4c26deb438bf3fded", 351.3),
    "EMSR457": _development_incident(
        "EMSR457", "EMSR457", "AOI01", "Almonaster la Real", "Huelva", "Andalucía", 29,
        (-6.9, 37.6, -6.6, 37.9), "2020-09-01T09:45:52Z",
        "3aa22ab1ab31ef7b5e7745cadcab2036e5722affa59bc78e9f6ebe040d38ca58", 8593.5, version="v2"),
    "EMSR458": _development_incident(
        "EMSR458", "EMSR458", "AOI01", "Cabezuela del Valle", "Cáceres", "Extremadura", 30,
        (-5.9, 40.0, -5.5, 40.3), "2020-08-29T21:15:26Z",
        "129366e52400a82874770d9f48265899ec8ed68fcb73d845270d65ab6f9b0376", 2568.0),
    "EMSR522": _development_incident(
        "EMSR522", "EMSR522", "AOI01", "Isso (Hellín)", "Albacete", "Castilla-La Mancha", 30,
        (-2.0, 38.3, -1.6, 38.7), "2021-07-26T19:57:34Z",
        "2d2d3471b86e75e57f28fd1ada3193116fe3068834e3fc0477d37dc2636a0e3f", 1082.2),
    "EMSR538": _development_incident(
        "EMSR538", "EMSR538", "AOI01", "Navalacruz", "Ávila", "Castilla y León", 30,
        (-5.2, 40.2, -4.3, 40.8), "2021-08-17T22:55:56Z",
        "27741cf44c1e5c4ce34668a5b532ac1aa15a4dd91fa6e5eb6fc5afac417b9644", 22723.3),
    "EMSR545": _development_incident(
        "EMSR545", "EMSR545", "AOI01", "Jubrique (Sierra Bermeja)", "Málaga", "Andalucía", 30,
        (-5.4, 36.3, -5.0, 36.7), "2021-09-10T23:26:50Z",
        "e1ff1466784cb3de2e174ef48f1ddaa3389b1d76748d3141d45b686cda7feca1", 3689.7),
    "EMSR581": _development_incident(
        "EMSR581", "EMSR581", "AOI01", "Nonaspe", "Zaragoza", "Aragón", 31,
        (0.0, 41.0, 0.6, 41.5), "2022-06-21T21:41:12Z",
        "5fe7e9b676d7a7d18e6ff3e0b54fc958ae9d2795101ca2007ad2b3922a97a18b", 2210.9),
    "EMSR597": _development_incident(
        "EMSR597", "EMSR597", "AOI01", "Moros (Ateca)", "Zaragoza", "Aragón", 30,
        (-2.1, 41.2, -1.6, 41.6), "2022-07-21T03:05:30Z",
        "70eea1b18af61b7add5e56d0a01822598f667fbe6195961af1132fc280e05992", 8463.1),
    "EMSR599_AOI01": _development_incident(
        "EMSR599_AOI01", "EMSR599", "AOI01", "Folgoso do Courel", "Lugo", "Galicia", 29,
        (-7.6, 42.4, -6.9, 42.8), "2022-07-22T03:28:12Z",
        "9375019a81f3e208f889ae66f3b535a72ff49e0c350968a7b95a2ce658f3ff14", 12714.6),
    "EMSR599_AOI02": _development_incident(
        "EMSR599_AOI02", "EMSR599", "AOI02", "O Barco de Valdeorras", "Ourense", "Galicia", 29,
        (-7.2, 42.1, -6.6, 42.6), "2022-07-22T02:16:46Z",
        "24b67e3400d2f0f764b221da3ee5e5e8540509a3f669c102b66460588d1b966b", 11419.4),
    "EMSR620": _development_incident(
        "EMSR620", "EMSR620", "AOI01", "Boca de Huérgano", "León", "Castilla y León", 30,
        (-5.0, 42.8, -4.7, 43.1), "2022-08-11T22:46:18Z",
        "a81babf8430ed42c9bd33a509ec5657642de44d8044100178abe04d0254aaf88", 1097.5),
    "EMSR623": _development_incident(
        "EMSR623", "EMSR623", "AOI01", "Añón de Moncayo", "Zaragoza", "Aragón", 30,
        (-1.9, 41.6, -1.4, 42.0), "2022-08-14T22:18:54Z",
        "5f8c2d0fdd092148dfa8bfdefcec3ed673874c00e2424e4be6b5a91acc539460", 4469.1),
    "EMSR632": _development_incident(
        "EMSR632", "EMSR632", "AOI01", "Los Guájares", "Granada", "Andalucía", 30,
        (-3.8, 36.7, -3.4, 37.0), "2022-09-11T17:52:28Z",
        "f992abde999a33b243d2d179284ca8cea74cac578ccbeb8a34596b5a26ad3ec9", 3769.2),
})

def _rapid_mapping_incident(key: str, cems_activation: str, aoi: str, name: str, province: str, region: str,
                            utm_zone: int, bounds: tuple[float, float, float, float], delivered_at_utc: str,
                            sha256_digest: str, burnt_area_ha: float, landcover_sha256: str,
                            version: str = "v1", product: str = "DEL", country: str = "Spain",
                            default_split: str = "development") -> dict[str, Any]:
    """Incident from a Rapid Mapping package, with CORINE 2018 fuel (D-75). ``product`` is DEL or GRA (grading)."""
    entry = _development_incident(key, cems_activation, aoi, name, province, region, utm_zone, bounds,
                                  delivered_at_utc, sha256_digest, burnt_area_ha)
    entry.update(country=country, default_split=default_split)
    entry["source_page"] = f"https://rapidmapping.emergency.copernicus.eu/{cems_activation}/"
    entry["products"]["del"].update({
        "vector_filename": f"{cems_activation}_{aoi}_{product}_PRODUCT_{version}.zip",
        "download_url": RAPID_MAPPING_URL_TEMPLATE.format(activation=cems_activation, aoi=aoi, version=version, product=product),
        "fuel_source": "clc2018",
        "landcover_sha256": landcover_sha256,
    })
    return entry


# Rapid Mapping development incidents (D-75): mainland-Spain wildfire DEL packages
# from 2023 on (EMSR656 to EMSR921). They lack land use and hydrography, so fuel and
# water bodies come from a pinned CORINE 2018 extract. Burnt area is the
# observedEventA polygon area; delivery time is the product version delivery time
# from the Rapid Mapping API. Excluded: EMSR667 (Pinofranqueado, Las Hurdes, next to
# the validation incident EMSR590), EMSR898 AOI02 (5 ha), EMSR682 (no burnt area
# layer), EMSR837 AOI01 (Ourense) and AOI04 (Villablino), whose AOIs hold several
# separate fires so the tactical window centred on the burnt area contains none of
# it, EMSR837 AOI02 (Odollo), whose window overlaps EMSR602 AOI02 (the same area
# burnt in 2022), EMSR905 (Artana; 295 ha in over a thousand small polygons, too
# little burnt area in the window for two separated foci), EMSR887 (Congosto; the
# AOI is 3.3 km tall, less than the 4 km square tactical window that augmentation
# needs) and the Canary Islands activations.
ACTIVATIONS.update({
    "EMSR656": _rapid_mapping_incident(
        "EMSR656", "EMSR656", "AOI01", "Villanueva de Viver", "Castellón", "Comunitat Valenciana", 30,
        (-0.8, 39.9, -0.4, 40.3), "2023-03-26T19:22:00Z",
        "9b8ab882e0707cff77e5763cd4b590271c18f99d02937d9f080cea20dde3fc11", 3531.7,
        landcover_sha256="904a53d0ae2a7228414c57df1197bab12d5d00da23fd0e26c43b1eade752c22a"),
    "EMSR704": _rapid_mapping_incident(
        "EMSR704", "EMSR704", "AOI01", "Villalonga", "Valencia", "Comunitat Valenciana", 30,
        (-0.5, 38.7, 0.0, 39.0), "2023-11-06T16:23:00Z",
        "4d1a564a25a94e793a49dc82acc36bd392222abf84fa25cfc6875f472ac80cce", 1472.4,
        landcover_sha256="c0e62e3524edb1a4f32e940524edce391354f9b86d42cdaa56453d1642951e92", version="v2"),
    "EMSR719": _rapid_mapping_incident(
        "EMSR719", "EMSR719", "AOI01", "Tàrbena", "Alicante", "Comunitat Valenciana", 30,
        (-0.2, 38.6, 0.1, 38.9), "2024-04-17T15:17:39Z",
        "5de40b58fde58ec4a65b8bfc6720f388e2412b5ee0bb289050c7562c32fa3d34", 559.2,
        landcover_sha256="9a26cb1bbf554ebe18fb6ccca9ea8194eaafd067f02a8fd9d8c9f6185478b6bc", version="v2"),
    "EMSR837_AOI03": _rapid_mapping_incident(
        "EMSR837_AOI03", "EMSR837", "AOI03", "Portilla de la Reina", "León", "Castilla y León", 30,
        (-5.0, 42.8, -4.3, 43.2), "2025-08-19T08:58:00Z",
        "5104eee208a0a68681f06b201eaea19c57f61e36b0af01fce65c49a65118ced2", 4386.6,
        landcover_sha256="b8f3f9a64ec1d28810f8ab2f565534f5ba1e477d2798f75829a2ba500cb2c7b9", version="v2"),
    "EMSR837_AOI05": _rapid_mapping_incident(
        "EMSR837_AOI05", "EMSR837", "AOI05", "Jiménez de Jamuz", "León", "Castilla y León", 29,
        (-6.4, 41.9, -5.7, 42.5), "2025-08-16T21:18:44Z",
        "343b5fe0acde2dbf6f4403d58b5d907e350231cf1ac5ff9576ff6a462cc810d6", 32374.2,
        landcover_sha256="f5d7ebc42d6be2302c5194c4f42aca2b5c11329e03b7b17999aa480655126bd9"),
    "EMSR837_AOI06": _rapid_mapping_incident(
        "EMSR837_AOI06", "EMSR837", "AOI06", "Ferreruela de Tábara", "Zamora", "Castilla y León", 29,
        (-6.3, 41.6, -5.9, 42.0), "2025-08-19T16:45:21Z",
        "200f0d2c6c5ab743473c7fe63484c4c4620035bf5b359cb8e6615b41ad87e3ea", 6130.4,
        landcover_sha256="872cad96e1d3b283d4410d14b596953258b72c1565dd0fff2dd26939f1f7a2ac", version="v2"),
    "EMSR837_AOI07": _rapid_mapping_incident(
        "EMSR837_AOI07", "EMSR837", "AOI07", "Plasencia", "Cáceres", "Extremadura", 30,
        (-6.2, 40.0, -5.7, 40.4), "2025-08-17T20:19:10Z",
        "2ed78758fc0a953995c45f190de0d6467e447534ccdd66fe406e2c85bec7aa56", 6951.4,
        landcover_sha256="8f4ce74190d88d9038d847b122c0d3240eb8c0bcab9a69dd92b2e8263d405569"),
    "EMSR837_AOI08": _rapid_mapping_incident(
        "EMSR837_AOI08", "EMSR837", "AOI08", "Llerena", "Badajoz", "Extremadura", 29,
        (-6.3, 38.0, -5.9, 38.4), "2025-08-17T10:45:06Z",
        "52d3035177849bf9a4fb7c0fde1dc9357a1c6f560c1bc7413a2fa5c2f9b20e7d", 5370.7,
        landcover_sha256="4c0e36ab4a7befa423b7f36193e0a5cfcdc2394e511a1a644f51e1ab31e122e6"),
    "EMSR837_AOI14": _rapid_mapping_incident(
        "EMSR837_AOI14", "EMSR837", "AOI14", "Monforte de Lemos", "Lugo", "Galicia", 29,
        (-7.7, 42.2, -7.1, 42.7), "2025-08-27T00:15:11Z",
        "ec7eca22abe4c0cab85f7147d3e8c3b088b105871dc96c8d0335b5bd9de1eedf", 713.7,
        landcover_sha256="95c2607484ee705175db0369b39483fa1ef462c068c541657cb6e91b9571b8ac"),
    "EMSR837_AOI15": _rapid_mapping_incident(
        "EMSR837_AOI15", "EMSR837", "AOI15", "Garaño", "León", "Castilla y León", 30,
        (-6.0, 42.6, -5.6, 43.0), "2025-08-27T14:32:54Z",
        "bc7e52d38ffc7a92af3b6b798c44bcd76a830a34336e0c2500be3975fc16fdaa", 920.4,
        landcover_sha256="8fdcd341edc14086fbefbeff75d8c281e199117081d4608ea2d95e9dde758b27"),
    "EMSR837_AOI16": _rapid_mapping_incident(
        "EMSR837_AOI16", "EMSR837", "AOI16", "Canalejas", "León", "Castilla y León", 30,
        (-5.1, 42.5, -4.7, 42.9), "2025-08-27T18:26:58Z",
        "90eae47e02697752e3e997db3e75adb68e888ac53017b0222e33f3acb2b7ef33", 4586.6,
        landcover_sha256="1e80cea4c9db4453765655732bb64e99b84f153c1d1523b5aab0c341b2b7e13e"),
    "EMSR837_AOI17": _rapid_mapping_incident(
        "EMSR837_AOI17", "EMSR837", "AOI17", "San Cristóbal de los Mochuelos", "Salamanca", "Castilla y León", 29,
        (-6.7, 40.7, -5.7, 41.4), "2025-08-28T11:02:38Z",
        "5c7c87bb55d7d476d295b1a2f63c0b71dea1acfc0f58705e256de5a6ceac4773", 9716.7,
        landcover_sha256="615a17622d3e7027e3adfea850afeb0cb1d1ec6e7904a01fb0caffb8d8403c32"),
    "EMSR881": _rapid_mapping_incident(
        "EMSR881", "EMSR881", "AOI01", "Gibraleón", "Huelva", "Andalucía", 29,
        (-7.3, 37.3, -6.8, 37.7), "2026-06-10T22:00:16Z",
        "4055ce768927148f1a57a8b7ff320a9270c786849f78f42b2a011eea888acb01", 3783.2,
        landcover_sha256="3bea93f76637b47e84e04175d8c9b1ae30b4d45d60dccfdb7af4401891d69b19"),
    "EMSR888": _rapid_mapping_incident(
        "EMSR888", "EMSR888", "AOI01", "Santa Cristina d'Aro", "Girona", "Catalonia", 31,
        (2.9, 41.7, 3.2, 42.0), "2026-07-04T20:22:02Z",
        "0df0d944c444a9122b00f31e05528860d4005c30a9ce0af936cfed50133ebee6", 165.1,
        landcover_sha256="eadfaa8b001477c3c36736f572a20c032cd6565cdf2b0a8d5759cdb1cf92da75"),
    "EMSR892": _rapid_mapping_incident(
        "EMSR892", "EMSR892", "AOI01", "Los Gallardos", "Almería", "Andalucía", 30,
        (-2.1, 37.0, -1.8, 37.3), "2026-07-10T21:37:04Z",
        "9d6d91b3cc479044eb1eab0ce59e62d546c974b7b81141ead67bb2c79b162b01", 3198.1,
        landcover_sha256="0b2dfea0c3e6a68e1e0a47170a956f0ea30a364f8095dd5c0188f28c205a49df"),
    "EMSR896": _rapid_mapping_incident(
        "EMSR896", "EMSR896", "AOI01", "Asín", "Zaragoza", "Aragón", 30,
        (-1.3, 42.1, -0.8, 42.5), "2026-07-17T16:57:40Z",
        "1759639430e7f74a2a953979a20654635a863e8c89a7c312ea512c0c9735acf1", 8156.5,
        landcover_sha256="74bd3cefb2b9d502a5795921cd4d6b700c34bd9f09549973a791f5067ac92f18"),
    "EMSR898_AOI01": _rapid_mapping_incident(
        "EMSR898_AOI01", "EMSR898", "AOI01", "La Mierla", "Guadalajara", "Castilla-La Mancha", 30,
        (-3.4, 40.8, -2.7, 41.5), "2026-07-21T02:32:40Z",
        "9c8511a4fb12901a720f17eaa8548bd85e7eb2ae81d520d9ba5c5902208ba674", 12640.7,
        landcover_sha256="fc6799812cc5bd1445b09f09e157d63b83176c4ed6d56e1601bfc433355516dd"),
    "EMSR900_AOI01": _rapid_mapping_incident(
        "EMSR900_AOI01", "EMSR900", "AOI01", "Brieva", "Segovia", "Castilla y León", 30,
        (-4.2, 40.9, -3.8, 41.2), "2026-07-24T17:59:53Z",
        "0afb69c4633b2aecc6efdb1f98b6e26cc25150e47d4eee3fd7375d9ac06e7325", 2975.2,
        landcover_sha256="9bc487c218a2f5df5dd12a99ff0e29a3c6e6a27afc07eb96025733c99089f166"),
    "EMSR900_AOI02": _rapid_mapping_incident(
        "EMSR900_AOI02", "EMSR900", "AOI02", "Villa del Prado", "Madrid", "Comunidad de Madrid", 30,
        (-4.5, 40.1, -4.2, 40.4), "2026-07-24T15:45:07Z",
        "a1306415a460f7304b2f0af813310ab21dcdacbcffd160b49a962e483c889ac1", 657.8,
        landcover_sha256="e66e3945de22e0984d06fec39c09e9b4274440735ee3d85e40a2c1faa2058f1d"),
    "EMSR900_AOI03": _rapid_mapping_incident(
        "EMSR900_AOI03", "EMSR900", "AOI03", "La Atalaya", "Ávila", "Castilla y León", 30,
        (-4.9, 40.2, -4.2, 40.5), "2026-07-24T22:43:32Z",
        "2052ba3ab8a1626c3c381852203bfd7e6aab4b0fd8a0f41ea550c071a1985c90", 8255.7,
        landcover_sha256="d81f87e750cf517f5ac286b9c380f43f7659aec3333c3faa570a2e207f7c0cec"),
    "EMSR913": _rapid_mapping_incident(
        "EMSR913", "EMSR913", "AOI01", "Niebla", "Huelva", "Andalucía", 29,
        (-6.8, 37.3, -6.5, 37.6), "2026-08-08T17:25:09Z",
        "76b1ba2ecac23429a6d1aabd6f804c2ca9eb06eb548c9abb442b3ffd9224c29b", 3295.9,
        landcover_sha256="96e5a3f61760894877548f976f4578007cdaa4ad78a92758d14da96ea3c5cbf8"),
    "EMSR921": _rapid_mapping_incident(
        "EMSR921", "EMSR921", "AOI01", "Santa Cruz de la Serós", "Huesca", "Aragón", 30,
        (-1.0, 42.2, -0.4, 42.7), "2026-08-16T17:06:26Z",
        "7517107cefa55f8627d9072186cd4e260da693b31bdbbc414bd326b9afb303ef", 10560.3,
        landcover_sha256="7b1d75255208f7a834fe418077364b869fb2c1682325cf84cc418fd143cc1bf5"),
})

# New difficult fires (D-149 to D-152, docs/NEW_FIRES.md): ten areas for the final test and two for training.
# GRA is a grading, used when there is no finished delineation. The CORINE extracts come from the local GeoPackage and
# cover the tactical window, not the whole AOI: experiments/new-fires/inventory.py writes them, fetch-landcover does not.
# Province and region are not recorded. Burnt area and delivery time as above.
ACTIVATIONS.update({
    "EMSR673_AOI01": _rapid_mapping_incident(
        "EMSR673_AOI01", "EMSR673", "AOI01", "Panakto", "", "", 34,
        (23.4, 38.0, 23.6, 38.3), "2023-07-20T01:01:00Z",
        "d2609b8ada819affa986fc370eca87c83a55b35e35357525e49cea67d6bfdfb9", 9408.0,
        landcover_sha256="1461b92ec50c55571bd51332ce2774799266d7afc9874c08dae7ae60903da435",
        country="Greece", default_split="final_test"),
    "EMSR678_AOI01": _rapid_mapping_incident(
        "EMSR678_AOI01", "EMSR678", "AOI01", "Karistos", "", "", 35,
        (24.4, 37.9, 24.7, 38.2), "2023-07-25T22:20:00Z",
        "dcb438f1bcfc0ca0a25c6e0cb4374ad87d598abaa3ab52e7597240279a9011c7", 1704.1,
        landcover_sha256="21fb83b2dae4f68706e160a2e96514ef567148984cfa73321caaa6b7b4016404",
        country="Greece"),
    "EMSR679_AOI01": _rapid_mapping_incident(
        "EMSR679_AOI01", "EMSR679", "AOI01", "Agios Georgios Feron", "", "", 34,
        (22.6, 39.2, 23.0, 39.5), "2023-07-28T18:27:00Z",
        "0e8e7aabfdef72fb5681494307ebd5d7aa1a2e9f29406e380b1579fe1f67ae06", 8264.2,
        landcover_sha256="71b2b8361e8fee8cade6a084e82b09ca5d0e39b422f2c1a70648088f33220b7a",
        country="Greece", default_split="final_test"),
    "EMSR688_AOI01": _rapid_mapping_incident(
        "EMSR688_AOI01", "EMSR688", "AOI01", "Pissonas", "", "", 34,
        (23.5, 38.4, 23.8, 38.6), "2023-08-24T15:40:00Z",
        "1241b58b733986a4a6a0c9f180c29e79a1b44fe5e6a417bff8b7573784a52a42", 529.6,
        landcover_sha256="3d129d58f024a823e7e94735d8b888c7c3fedfd22e5ada81a44b3746b5fd4751",
        version="v2", country="Greece", default_split="final_test"),
    "EMSR730_AOI01": _rapid_mapping_incident(
        "EMSR730_AOI01", "EMSR730", "AOI01", "Latas", "", "", 34,
        (21.4, 37.8, 21.8, 38.1), "2024-06-24T03:19:32Z",
        "f67a127a1a9172180502ce15151301854e6c4050c115e682022241d9ca419dd6", 3866.3,
        landcover_sha256="fbdac24ecfb34816369e3b7d561aa44b10ae430c768de6cf8c4c628d52bbfded",
        product="GRA", country="Greece", default_split="final_test"),
    "EMSR743_AOI01": _rapid_mapping_incident(
        "EMSR743_AOI01", "EMSR743", "AOI01", "Petries", "", "", 35,
        (24.0, 38.3, 24.3, 38.5), "2024-08-01T11:18:19Z",
        "1bb2067ab5d7fb0bbf0d6080c8dd4d37c5155c1263e06a3f06af0decb2f9b566", 784.4,
        landcover_sha256="50d1de30548dc67324348ec923bb51563dae6aa7e4b7551d13ed718d87c64dd7",
        version="v2", product="GRA", country="Greece", default_split="final_test"),
    "EMSR812_AOI01": _rapid_mapping_incident(
        "EMSR812_AOI01", "EMSR812", "AOI01", "Pauls", "", "", 31,
        (0.3, 40.8, 0.7, 41.0), "2025-07-13T19:08:52Z",
        "59187c392f32f5f513e8e50a8aa8fba34eea680cb67119a2e98c6a0ba97b9a6e", 2033.9,
        landcover_sha256="2a3dc157e0518c5fb469897e9a60840b18187a59d1c650e2f87710a29347ca8c",
        product="GRA"),
    "EMSR817_AOI01": _rapid_mapping_incident(
        "EMSR817_AOI01", "EMSR817", "AOI01", "Navaluenga", "", "", 30,
        (-4.8, 40.3, -4.6, 40.5), "2025-07-26T13:53:29Z",
        "7fa000a5fab543d1e7edb51fdc61a9e739a4a1f9d3004096dd352cf234175911", 1351.0,
        landcover_sha256="104c19f0a4b59c7f3e34f0bb88347851d519903e411bd657cc2afccf0c0570be",
        version="v2", product="GRA", default_split="final_test"),
    "EMSR823_AOI01": _rapid_mapping_incident(
        "EMSR823_AOI01", "EMSR823", "AOI01", "Strati", "", "", 34,
        (23.6, 35.2, 23.9, 35.4), "2025-07-28T16:03:43Z",
        "5c29170284f1a769770e8cc4957905a79fa73c1d8372267db6c037f1d7826fd3", 707.8,
        landcover_sha256="ccedc6d01624b5c5813f552b29dc2d60271059067ed5dbf6599a891397b2a9c4",
        country="Greece", default_split="final_test"),
    "EMSR832_AOI01": _rapid_mapping_incident(
        "EMSR832_AOI01", "EMSR832", "AOI01", "Zakynthos Island", "", "", 34,
        (20.6, 37.6, 20.9, 37.9), "2025-08-13T15:53:28Z",
        "327892cfc3a8fbc2523486996435e3e7d2488f2a498b5b6ca8c8b82353003e5e", 2294.1,
        landcover_sha256="6b6320598628224317debed60737d28c9ffc85d7efd7369f6beb8a5803ae581f",
        country="Greece", default_split="final_test"),
    "EMSR889_AOI01": _rapid_mapping_incident(
        "EMSR889_AOI01", "EMSR889", "AOI01", "Trevillach", "", "", 31,
        (2.4, 42.5, 2.8, 42.8), "2026-07-08T21:20:23Z",
        "c2dfcf26ecacfbe0bf108fc6b9f764fb2dbbae58899b012c59904d45e16873a2", 3262.7,
        landcover_sha256="6a352db0bc983e9870eb052bfded48b8a73677aaa330374fb186fc43593bf250",
        product="GRA", country="France", default_split="final_test"),
    "EMSR908_AOI01": _rapid_mapping_incident(
        "EMSR908_AOI01", "EMSR908", "AOI01", "Fermoselle", "", "", 29,
        (-6.5, 41.2, -6.1, 41.6), "2026-07-31T20:11:30Z",
        "467976c418a02e0fd3d0163af73c7c3dae9f13335cdbe1778cd10481b53674db", 9578.6,
        landcover_sha256="4a99cef116f03fad04e946beede2dfad0a5d97a25a812efb0fa558ddad9fbab0",
        product="GRA", country="Spain and Portugal", default_split="final_test"),
})

# Additional training areas selected on 2026-12-26 (D-155).
ACTIVATIONS.update({
    "EMSR672_AOI01": _rapid_mapping_incident(
        "EMSR672_AOI01", "EMSR672", "AOI01", "Kouvaras", "", "", 34,
        (23.861929, 37.692285, 24.042608, 37.85804), "2023-07-18T18:35:00Z",
        "ccee5aec3aaba224bc95b6f5635577729199cf47de7703b2f320cec52b195cfe", 3472.4,
        landcover_sha256="6ef53f2984962a41d73be535e05955b529f4f24f50045ed2a9c8c8787be5983d", country="Greece"),
    "EMSR674_AOI01": _rapid_mapping_incident(
        "EMSR674_AOI01", "EMSR674", "AOI01", "Isthmia", "", "", 34,
        (22.988251, 37.907528, 23.073875, 37.984334), "2023-07-20T01:54:00Z",
        "8bd4cfd28f63bb96da85114e0700f5e5b052cdcad201048077a21dd205aee585", 1151.1,
        landcover_sha256="7d8e174ec970a5c96ac9b241109defe4175a255c699948b4e70c78a3cbccdead", country="Greece"),
    "EMSR690_AOI01": _rapid_mapping_incident(
        "EMSR690_AOI01", "EMSR690", "AOI01", "Parnitha Mountain", "", "", 34,
        (23.502931, 38.042013, 23.834023, 38.257268), "2023-08-23T20:27:00Z",
        "6de8e7885dee637f4320e0a2ee53c9156addc0924226a9eab5838eb7d2b3b53d", 3027.6,
        landcover_sha256="d7d9d45d802c85164f945a8dc79ebf3fd61daab439aba804ebc8be38921511a5", country="Greece"),
    "EMSR740_AOI02": _rapid_mapping_incident(
        "EMSR740_AOI02", "EMSR740", "AOI02", "Karpelevo", "", "", 34,
        (23.051473, 41.574369, 23.223517, 41.681544), "2024-07-31T18:02:19.317585Z",
        "0dfb61c418c2a9477e25d7a26cefae14729c615712191d1f7c8c823288984449", 519.7,
        landcover_sha256="5f933c9f5552e528567d94af0b7edf203eab01c15fa612a23cdadd41077c228e", country="Bulgaria"),
    "EMSR747_AOI01": _rapid_mapping_incident(
        "EMSR747_AOI01", "EMSR747", "AOI01", "Serres", "", "", 34,
        (23.600138, 41.136275, 23.773838, 41.247514), "2024-08-15T18:43:03.700881Z",
        "8159b5c90e56c3994bd852575c411444b5bc8c9aa8c01160a9a549b80d782c50", 1161.0,
        landcover_sha256="4f49ec6fd857c20ae1d539896209bbb0e5e2f03c04247fe2cd03335d1beddb58", country="Greece"),
    "EMSR749_AOI01": _rapid_mapping_incident(
        "EMSR749_AOI01", "EMSR749", "AOI01", "Paggaio", "", "", 35,
        (23.894195, 40.786726, 24.209844, 40.969826), "2024-08-25T16:32:06.101250Z",
        "ff751e9e3346581bb7e491cd6278331b30b616f435096719c16f72307d0834a1", 759.7,
        landcover_sha256="a44428123df411e74b254c7f7bee0df439388641f3afb9294d3eec02b753f576", country="Greece"),
    "EMSR806_AOI01": _rapid_mapping_incident(
        "EMSR806_AOI01", "EMSR806", "AOI01", "Chios", "", "", 35,
        (25.973471, 38.288257, 26.151035, 38.452066), "2025-06-23T19:29:22.611450Z",
        "b86b0c78a159914b7893f9209c05ebfd16b0104c5cfd82b89171fff75b7709e3", 2222.9,
        landcover_sha256="b82696bea7cee804616490aa09ac9e302a58e64286c1e8c0a2817e3ca40083f9", country="Greece"),
    "EMSR809_AOI01": _rapid_mapping_incident(
        "EMSR809_AOI01", "EMSR809", "AOI01", "Agia Fotia", "", "", 35,
        (25.744095, 34.987195, 25.990308, 35.110119), "2025-07-04T16:52:58.310688Z",
        "ba7ed04beb1047be75f085d93791df2fcf283f943479a26261509beb645ff524", 480.6,
        landcover_sha256="498b01866eb27d1c96d142717a6deaf73f27450fd7b4538aeda2951fec1d3cd4", country="Greece"),
    "EMSR815_AOI01": _rapid_mapping_incident(
        "EMSR815_AOI01", "EMSR815", "AOI01", "Kastania", "", "", 34,
        (22.301705, 37.786118, 22.459413, 37.915555), "2025-07-23T19:39:55.643248Z",
        "b59de089320e9057ecc02a5686334d05c92f86f4481f95a486735ab3a4056a1c", 1145.8,
        landcover_sha256="8d664a396ce73e11ccf0a54bbb9097e00d5282e609e657f41a8e4f7219310388", country="Greece"),
    "EMSR824_AOI02": _rapid_mapping_incident(
        "EMSR824_AOI02", "EMSR824", "AOI02", "Ponte da Barca", "", "", 29,
        (-8.395167, 41.730871, -8.120133, 41.907011), "2025-07-30T18:06:16.463590Z",
        "2650e01eba7b400b3c1f249a5f9cc0dd9755f53de16b334b789dbceac11aadbc", 1831.8,
        landcover_sha256="9b546857554c2fe731986251f83f7cdbd8eb0410376a74efd8d284e6fbfc4785", country="Portugal"),
    "EMSR824_AOI03": _rapid_mapping_incident(
        "EMSR824_AOI03", "EMSR824", "AOI03", "Vila Real", "", "", 29,
        (-7.936332, 41.250623, -7.758136, 41.403678), "2025-08-05T16:21:10.606550Z",
        "ae969d3fd19cc4515654b9ff1cea75f32d883af609178be7d14a7821971b4fe6", 2626.6,
        landcover_sha256="cfaa2671ca5288bd916d7bd0f6306b940cdbe2c73e817455be8dfd9724af8124", country="Portugal"),
    "EMSR825_AOI01": _rapid_mapping_incident(
        "EMSR825_AOI01", "EMSR825", "AOI01", "Assiros", "", "", 34,
        (22.946589, 40.748756, 23.19239, 40.90553), "2025-08-02T16:53:55.673902Z",
        "ea1b9b9c86e0fe3d05b979af968942fc8043fd5c5925387f93099c392008b857", 831.9,
        landcover_sha256="1a313bef014a60f225e3d9856a26b1f843424b757ef70f6d88f5813a0e96eb85", country="Greece"),
    "EMSR831_AOI01": _rapid_mapping_incident(
        "EMSR831_AOI01", "EMSR831", "AOI01", "Trancoso", "", "", 29,
        (-7.506803, 40.644287, -7.174731, 40.949222), "2025-08-11T21:01:39.401450Z",
        "f083461a6b6b3c9d3da9749da513385cfddeb2a880fde6e756efec811fe443b3", 8237.1,
        landcover_sha256="18436b730e485dd3f0c16226ab6ccfb89cd93fce94829fb774826cae64b77234", country="Portugal"),
    "EMSR833_AOI01": _rapid_mapping_incident(
        "EMSR833_AOI01", "EMSR833", "AOI01", "Agios Stefanos", "", "", 34,
        (21.526989, 38.052742, 21.772548, 38.187055), "2025-08-21T18:53:54.544854Z",
        "7a2d246a402ea35b53a0c6dc5507aa924f6c4f14a63a950d6fb2f1af4f6a2de8", 1906.6,
        landcover_sha256="1899a97c903aceaca970c72c0f6ca13433ac4aa1e061a76ba3623a81c0d73395", version="v2", country="Greece"),
    "EMSR833_AOI02": _rapid_mapping_incident(
        "EMSR833_AOI02", "EMSR833", "AOI02", "Sichaina", "", "", 34,
        (21.666658, 38.16357, 21.951277, 38.350442), "2025-08-14T15:29:19.454489Z",
        "f614616dbe84c98435bf3face42d47b4185ea2d53c22b5f8c4db46df613a7382", 761.7,
        landcover_sha256="5cd6e47fdc48739ebfa9c127ea009609653e1bf7fc3ad8a524fee259fca1b965", country="Greece"),
    "EMSR895_AOI01": _rapid_mapping_incident(
        "EMSR895_AOI01", "EMSR895", "AOI01", "Glenmore", "", "", 30,
        (-3.824316, 57.11506, -3.564677, 57.269923), "2026-07-17T16:50:36.373226Z",
        "595aa2767ff5930afb7f1b6b9b27a7db17cf92051ef37c35e75b1d3669edb472", 339.2,
        landcover_sha256="1f4abbd75a7e87d3576784be450fefd7d2569774bd26fbcbc6187d2e5cb14c2c", country="United Kingdom"),
    "EMSR906_AOI02": _rapid_mapping_incident(
        "EMSR906_AOI02", "EMSR906", "AOI02", "Murias-de-Ponjos", "", "", 29,
        (-6.1, 42.69, -5.93, 42.8), "2026-07-28T14:51:02.647472Z",
        "0e75c2f44fda6cd96f27618fc8e6ebe16df90aca93ab9c1ddeb054cd857698c2", 1634.8,
        landcover_sha256="7081bfbbacf2853d0918d7003530dd4ae202d1b012ff816d2577840689053ef1", product="GRA"),
    "EMSR907_AOI01": _rapid_mapping_incident(
        "EMSR907_AOI01", "EMSR907", "AOI01", "Agia Galini", "", "", 35,
        (24.37907, 35.028385, 24.833122, 35.301149), "2026-07-30T17:23:00.951285Z",
        "f1377de1cf0b2702c57cd91487ad8942e9adf18498ed1a586b533ece65065a43", 4055.2,
        landcover_sha256="2360325f2e76ea1ac73881f6af958e2b83f9fee9ea7e9ce262f4015b5238409a", country="Greece"),
    "EMSR923_AOI01": _rapid_mapping_incident(
        "EMSR923_AOI01", "EMSR923", "AOI01", "Atsitsa", "", "", 35,
        (24.419707, 38.829513, 24.530335, 38.930311), "2026-08-16T14:50:31.411971Z",
        "ad2abab988d86b84b541156996558d618eb5c055feab0cda160f3d93af329390", 363.7,
        landcover_sha256="29d6a7ffe3f383fa3218065821c0b5f49073f9250da6a29ffd84391789ea2182", country="Greece"),
    "EMSR925_AOI01": _rapid_mapping_incident(
        "EMSR925_AOI01", "EMSR925", "AOI01", "Gátova", "", "", 30,
        (-0.586205, 39.729122, -0.42586, 39.825399), "2026-08-22T19:04:45.989695Z",
        "b8eb3f3b4cb63680376a39e69ac933592168681f2c1ba990c47da1cbac10d158", 529.5,
        landcover_sha256="80a88ad13d1bd713dc0583fd854ee76f72f782246160a8a4e771e376054865ff", product="GRA"),
    "EMSR931_AOI01": _rapid_mapping_incident(
        "EMSR931_AOI01", "EMSR931", "AOI01", "Podhume", "", "", 33,
        (16.422988, 43.258114, 16.602027, 43.376501), "2026-09-12T21:41:20.819477Z",
        "3d5d5418b7c89ad14ad836522f113f41466e492c54652090c5a3a99e89f634f8", 2014.6,
        landcover_sha256="ce1a989fb3a385b4187cbc1260b55b8a1f200fdd1a9c52a84216f139dfa86bb0", country="Croatia"),
})

# D-163: older products are pinned both as delivered and as two GeoJSON layers.
# These entries use the inventory's rasterized area at 100 m as the reference area.
# Changing the reference changes the parent hash and would redraw the foci and shifted wind.
def _older_final_incident(key: str, name: str, country: str, zone: int,
                          bounds: tuple[float, float, float, float], archive: str,
                          source_sha256: str, layers_sha256: str, reference_area_ha: float,
                          cover_sha256: str, version: str, product: str) -> dict[str, Any]:
    code, aoi = key.split("_")
    entry = _rapid_mapping_incident(key, code, aoi, name, "", "", zone, bounds, "",
                                    source_sha256, reference_area_ha, cover_sha256,
                                    version=version, product=product, country=country,
                                    default_split="final_test")
    entry["source_page"] = f"https://mapping.emergency.copernicus.eu/activations/{code}/"
    entry["products"]["del"].update(
        vector_filename=archive.rsplit("/", 1)[-1],
        download_url=f"https://cems-mapping-website.s3.eu-west-1.amazonaws.com/static/activations/{archive}",
        layers_sha256=layers_sha256,
    )
    return entry


ACTIVATIONS.update({
    "EMSR369_AOI01": _older_final_incident(
        "EMSR369_AOI01", "Makrichori", "Greece", 34,
        (23.915334024, 38.484920447, 24.026348407, 38.586654933),
        "EMSR369/EMSR369_AOI01_GRA_PRODUCT_r1_RTP01_v3_vector.zip",
        "3fb0f8a1560582a745fd1ed4f78a87747b01ce960aac4053e873119c232b086f", "b4abbce0f5f3008198260caf6e70d1282aff00da11b1b9c4d2e1470f0f7eb4c6",
        494.0, "78d30823c6f4b67220c3b128481a0ac765cbd08c2bce227ae97ec1765e092c46", "v3", "GRA"),
    "EMSR370_AOI01": _older_final_incident(
        "EMSR370_AOI01", "Huecija", "Spain", 30,
        (-2.706, 36.897, -2.6, 36.96833333),
        "EMSR370/EMSR370_AOI01_GRA_PRODUCT_r1_RTP01_v1_vector.zip",
        "f061d745d7569c97ff77e3a7c643b5aeb4f3b56f90d71662602ac40ed1077b98", "d0f3c76cc3662cb316b62a17e000bc6d85d2a85b369dd1a5763314088b3cceca",
        1143.0, "6539decdffc55bd027dcdb084fedf4e62fdd0edec8421b9fe74c06460ec2d71e", "v1", "GRA"),
    "EMSR373_AOI01": _older_final_incident(
        "EMSR373_AOI01", "Lecinena", "Spain", 30,
        (-0.640882, 41.744863, -0.498149, 41.83456),
        "EMSR373/EMSR373_AOI01_GRA_PRODUCT_r1_RTP01_v2_vector.zip",
        "753aca64f9afed27ff5ebe59147db0948a3c3f61c66401e1e4e2bc930b742d3e", "11cd058d9062c4025413555aafb19ee6f6ab1ae2141d3c3e7724e3d4db718ef3",
        868.0, "5a81c2a1ff65d5ef5b9841d51cf64c64caedb8d84a70dfd478d541625b47df28", "v2", "GRA"),
    "EMSR377_AOI01": _older_final_incident(
        "EMSR377_AOI01", "Dualchi", "Italy", 32,
        (8.838996754, 40.197194828, 8.9501004, 40.293427465),
        "EMSR377/EMSR377_AOI01_GRA_PRODUCT_r1_RTP01_v1_vector.zip",
        "e316eb88d961b0ea4f0e59bd0ecd2585e0c195072aefd547ad6e95b3684a3801", "bb3ae7fbb241a22bdb6b167843706e35b40ceaab9a9f8e9ef5f07fe52e6528ae",
        336.0, "1d839e17c74ec80bd6e3ac8cd914e3499405db7ce7905c73a6f51cd81881ee0e", "v1", "GRA"),
    "EMSR455_AOI01": _older_final_incident(
        "EMSR455_AOI01", "Drosopigi", "Greece", 34,
        (22.393139388, 36.634379171, 22.526317306, 36.751590214),
        "EMSR455/EMSR455_AOI01_DEL_PRODUCT_r1_RTP01_v2_vector.zip",
        "edab8dfbce951cf37365aed62f1fcd7f8f773fb73f2463eb679a31555e3d2f04", "eea62c695684fe885b64e7b24d25fe65d15d4d9ce18bae6cc14a6d638a1cfd33",
        1855.0, "72480f2edb546ff3fbee924358a0be9d91806d7cdc092894b34b5987f32c2a55", "v2", "DEL"),
    "EMSR530_AOI01": _older_final_incident(
        "EMSR530_AOI01", "Fokida", "Greece", 34,
        (22.069649, 38.323186, 22.281712, 38.453272),
        "EMSR530/EMSR530_AOI01_DEL_PRODUCT_r1_RTP01_v1_vector.zip",
        "b687665d0abf19922c967bba6e16c14adcfd734dacf2fc2e9ea47c940e862a19", "a63a75e080b5259968c6b747e60d57395f67f4ddee41b403114a00d8c6ab04f4",
        2693.0, "cef1dc5c1d559214e20bd02232dd3501d29f68f5cd427946dc19eddb6083f7c0", "v1", "DEL"),
    "EMSR539_AOI01": _older_final_incident(
        "EMSR539_AOI01", "Castro Marim", "Portugal", 29,
        (-7.69715698, 37.127208122, -7.44147428, 37.388385203),
        "EMSR539/EMSR539_AOI01_DEL_PRODUCT_r1_RTP01_v1_vector.zip",
        "cee0c367e52cd9f2103c3bbc2f0db08b837f1493dfab65182321b339b721218c", "8fea830df68888edef57da9987352915398d8b726ae98bb902524e50dd240b61",
        5958.0, "8e2e41ee087d83a2c2c11f3d59216f56d79fcb3d09000e799eacf8c0dcf80889", "v1", "DEL"),
    "EMSR540_AOI01": _older_final_incident(
        "EMSR540_AOI01", "Bilia", "Greece", 34,
        (23.073925042, 37.969198575, 23.568755062, 38.276289679),
        "EMSR540/EMSR540_AOI01_DEL_PRODUCT_r1_RTP01_v1_vector.zip",
        "8c73379b60e5cd5b2a2ae531e82dc3688e9b6b9e12570c62589e777be749500e", "dad97bd3eae83af2c8f0fa1357402002805a5b587418cb63cd59c91388647591",
        6602.0, "0e7431b5eea5cc1edc70616346687176a0543ab5f8babe80de55b47439298cd5", "v1", "DEL"),
    "EMSR541_AOI01": _older_final_incident(
        "EMSR541_AOI01", "Gonfaron", "France", 32,
        (6.254583175, 43.124600783, 6.738815434, 43.374755365),
        "EMSR541/EMSR541_AOI01_DEL_PRODUCT_r1_RTP01_v1_vector.zip",
        "3cfdd5c51e04f78e70304a001bdb367f6069396bf6686a1cc9228ab7863f149b", "ba454328f4748f8b086e3363cb6892d254fb0dce692ba426105299ae831aaf4e",
        4498.0, "6c1f98a719cbaf3d3326aeeed708de061206e27005706b56c42a0b98e14f4e10", "v1", "DEL"),
    "EMSR580_AOI01": _older_final_incident(
        "EMSR580_AOI01", "Sierra Culebra", "Spain", 29,
        (-6.461632601, 41.780719743, -5.946607211, 42.023651541),
        "EMSR580/EMSR580_AOI01_GRA_PRODUCT_r1_RTP01_v1_vector.zip",
        "94fdede5522a041c41a776308cbfe01a736c06937b5c096029029d036635eae9", "8dec905956825dc4edc9a886a2874d9c78fa33f901840e78c141415daf3e4454",
        25235.0, "bcc6ef4ba088fc75e46d5af3df5babe8f9b5f7722e47f3f3525559430e4f9855", "v1", "GRA"),
    "EMSR588_AOI01": _older_final_incident(
        "EMSR588_AOI01", "Itea", "Greece", 34,
        (22.353474181, 38.414155131, 22.496896055, 38.547456147),
        "EMSR588/EMSR588_AOI01_GRA_PRODUCT_r1_RTP01_v1_vector.zip",
        "4556dd5472838d434455170468c3cdb7312b8ffa49eb5d563e46442da4b199a6", "dfa4f1bee7cc6092f7d76c7bfb72639a1224050f47247ffd4f432d76db87d94c",
        1208.0, "567f0533eace5eb4313161bdb7a32a39bb9f45c414ebebc8e05fafa65af721ae", "v1", "GRA"),
    "EMSR617_AOI01": _older_final_incident(
        "EMSR617_AOI01", "Pedro Bernardo", "Spain", 30,
        (-5.032037, 40.186641, -4.893777, 40.267509),
        "EMSR617/EMSR617_AOI01_GRA_PRODUCT_r1_RTP01_v2_vector.zip",
        "898dde5ad07e0c49092051c4c04688b79d4c9dd3caac822475fc7a017b508361", "77e6182044dac3021607384de95c74d4ceb9b7874622179f1950ac3bf8be234c",
        1498.0, "658cb2f92076861c16d21a98cd247c7511ab1f4880516e78293abc024492f783", "v2", "GRA"),
})


FIXED_SPLIT_INCIDENTS = {
    "validation": ("EMSR590",), "reserved": ("EMSR592", "EMSR600"),
    # D-152. No loader accepts this split: nothing flies here until the recipe and the weights are fixed.
    "final_test": tuple(key for key, info in ACTIVATIONS.items() if info["default_split"] == "final_test"),
}


# Development areas set apart to compare networks with the rule, drawn with a seed (2026-12-26):
# no training and no learned map may use them.
COMPARISON_AREAS = tuple(f"EMSR{number}_AOI01" for number in (674, 678, 690, 747, 749, 831, 895, 923, 925, 931))


def incidents_for_split(split: str) -> tuple[str, ...]:
    """Registered incidents designated for a split; only development grows."""
    if split in FIXED_SPLIT_INCIDENTS:
        return FIXED_SPLIT_INCIDENTS[split]
    if split != "development":
        raise ValueError(f"Unknown split: {split}")
    return tuple(key for key, info in ACTIVATIONS.items() if info["default_split"] == "development")


def raw_package_name(activation_id: str, stage: str = "del") -> str:
    """Local file name for a cached package, e.g. ``emsr578_del.zip`` or ``emsr625-aoi01_del.zip``."""
    return local_filename(f"{activation_id.lower().replace('_', '-')}_{stage}.zip", "CEMS package")


def cems_product_url(activation_id: str, stage: str = "del") -> str:
    """Return the official download URL for a CEMS vector package."""
    activation = ACTIVATIONS.get(activation_id.upper())
    if not activation:
        raise ValueError(f"Unknown activation: {activation_id}")
    prod = activation["products"].get(stage)
    if not prod:
        raise ValueError(f"Unknown stage '{stage}' for activation {activation_id}")
    if prod.get("download_url"):
        return prod["download_url"]
    folder = activation.get("cems_activation", activation_id.upper())
    return BASE_URL_TEMPLATE.format(activation=folder) + prod["vector_filename"]


def landcover_filename(activation_id: str) -> str:
    """Local file for an incident's CORINE 2018 extract, e.g. ``emsr837-aoi05_clc2018.geojson``."""
    return local_filename(f"{activation_id.lower().replace('_', '-')}_clc2018.geojson", "CORINE extract")


def _clc2018_query(bounds: Sequence[float], where: str) -> list[dict[str, Any]]:
    """CORINE 2018 polygons intersecting a WGS84 box, paged and ordered by OBJECTID."""
    from urllib.parse import urlencode
    features: list[dict[str, Any]] = []
    while True:
        params = {"where": where, "geometry": ",".join(f"{v:.6f}" for v in bounds),
                  "geometryType": "esriGeometryEnvelope", "inSR": 4326, "spatialRel": "esriSpatialRelIntersects",
                  "outFields": "OBJECTID,Code_18", "outSR": 4326, "orderByFields": "OBJECTID",
                  "resultOffset": len(features), "resultRecordCount": 500, "f": "geojson"}
        for attempt in range(6):  # the EEA service intermittently answers 500 under load
            try:
                with urlopen(CLC2018_QUERY_URL + "?" + urlencode(params), timeout=180) as response:
                    page = json.loads(response.read(), parse_constant=_finite_float, parse_float=_finite_float)
                    if not isinstance(page, dict) or not isinstance(page.get("features"), list):
                        raise ValueError(f"{CLC2018_QUERY_URL}: invalid CORINE feature page")
                break
            except (OSError, HTTPException) as exc:
                if isinstance(exc, HTTPError) and 400 <= exc.code < 500 and exc.code not in (408, 429):
                    # The request is refused, and asking again would not change the answer.
                    raise HTTPError(exc.url, exc.code, f"{exc.reason} (not retried; a local CORINE 2018 file "
                                    "can be read with --clc2018 FILE)", exc.headers, exc.fp) from exc
                if attempt == 5:
                    raise
                time.sleep(10 * (attempt + 1))
        batch = page.get("features", [])
        features.extend({"type": "Feature", "properties": {"OBJECTID": f["properties"]["OBJECTID"],
                                                           "Code_18": str(f["properties"]["Code_18"])},
                         "geometry": f["geometry"]} for f in batch)
        if not batch or not page.get("exceededTransferLimit", len(batch) == 500):
            return features


def landcover_bytes(land: list[dict[str, Any]], water: list[dict[str, Any]],
                    source_file: dict[str, Any] | None = None) -> bytes:
    """Canonical serialisation of a CORINE extract; its SHA-256 is what the catalog pins."""
    payload = {"type": "FeatureCollection", "source": "CORINE Land Cover 2018 (EEA), vector, Code_18",
               "features": land, "water_bodies": water}
    if source_file:  # only extracts made from a local file say so; those of the service keep their bytes
        payload["file_source"] = source_file
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def clc2018_extract(bounds: Sequence[float], water_bounds: Sequence[float],
                    clc2018_file: Path | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Land cover of one box and water bodies of another, from the service or from a local GeoPackage."""
    if clc2018_file is None:
        return (_clc2018_query(bounds, "1=1"),
                _clc2018_query(water_bounds, f"Code_18='{CLC_WATER_BODY_CODE}'"))
    return (read_clc2018(clc2018_file, bounds),
            read_clc2018(clc2018_file, water_bounds, CLC_WATER_BODY_CODE))


def clc2018_sea(bounds: Sequence[float], clc2018_file: Path | None = None) -> list[dict[str, Any]]:
    """Sea polygons of a box, from the service or from a local GeoPackage."""
    if clc2018_file is None:
        return _clc2018_query(bounds, f"Code_18='{CLC_SEA_CODE}'")
    return read_clc2018(clc2018_file, bounds, CLC_SEA_CODE)


def fetch_clc2018(activation_id: str, output_path: Path, clc2018_file: Path | None = None) -> str:
    """Download an incident's CORINE 2018 land cover (AOI box) and water bodies (box + ~30 km).

    With ``clc2018_file`` the polygons are read from that GeoPackage instead (see ``clc_gpkg``), and an
    existing extract with other contents is not replaced.
    Returns the SHA-256 of the written file; raises if a registered digest differs.
    """
    info = ACTIVATIONS.get(activation_id.upper())
    if not info:
        raise ValueError(f"Unknown activation: {activation_id}")
    west, south, east, north = info["aoi_bounds_wgs84"]
    m = CLC_WATER_SEARCH_MARGIN_DEG
    land, water = clc2018_extract((west, south, east, north), (west - m, south - m, east + m, north + m),
                                  clc2018_file)
    content = landcover_bytes(land, water)
    digest = sha256(content).hexdigest()
    expected = info["products"]["del"].get("landcover_sha256")
    if expected and digest != expected:
        why = ("" if clc2018_file is None else
               f"; made from {clc2018_file.name}, whose coordinates are converted and rounded differently from the "
               "service's, so it cannot reproduce the registered bytes: keep the original extract")
        raise ValueError(f"{activation_id}: CORINE extract hash {digest} differs from registered {expected}{why}")
    if clc2018_file is not None:
        if not expected:
            content = landcover_bytes(land, water, file_source(clc2018_file))
            digest = sha256(content).hexdigest()
        if output_path.exists() and output_path.read_bytes() != content:
            raise ValueError(f"{output_path} exists with other contents and is not replaced")
    atomic_write(output_path, content)
    return digest


def fetch_cems_package(activation_id: str, stage: str, output_path: Path) -> Path:
    """Download and verify SHA-256 digest of a CEMS vector package."""
    activation = ACTIVATIONS.get(activation_id.upper())
    if not activation:
        raise ValueError(f"Unknown activation: {activation_id}")
    prod = activation["products"].get(stage)
    if not prod:
        raise ValueError(f"Unknown stage '{stage}' for activation {activation_id}")

    expected_sha = prod["sha256"]
    if output_path.exists():
        current_sha = file_hash(output_path)
        if current_sha == expected_sha:
            _check_zip(output_path, output_path)
            return output_path

    url = cems_product_url(activation_id, stage)
    try:
        with urlopen(url, timeout=90) as response:
            content = response.read()
    except (OSError, HTTPException) as exc:
        raise ValueError(f"{output_path}: download failed: {exc}") from exc

    actual_sha = sha256(content).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(
            f"{output_path}: {activation_id} {stage} download hash ({actual_sha}) differs from reviewed hash ({expected_sha})"
        )

    _check_zip(content, output_path)
    atomic_write(output_path, content)
    return output_path


def _check_zip(source: Path | bytes, label: Path) -> None:
    from io import BytesIO

    try:
        with ZipFile(BytesIO(source) if isinstance(source, bytes) else source) as archive:
            members = archive.infolist()
            if not members:
                raise ValueError(f"{label}: empty ZIP")
            if sum(member.file_size for member in members) > 256 * 1024**2:
                raise ValueError(f"{label}: ZIP expands beyond 256 MiB")
            names = set()
            for member in members:
                name = member.orig_filename
                path = PurePosixPath(name.replace("\\", "/"))
                if (path.is_absolute() or PureWindowsPath(name).drive or ".." in path.parts or "\x00" in name
                        or S_ISLNK(member.external_attr >> 16) or path in names):
                    raise ValueError(f"{label}: unsafe or duplicate ZIP member {name!r}")
                names.add(path)
            damaged = archive.testzip()
            if damaged:
                raise ValueError(f"{label}: corrupt ZIP member {damaged!r}")
    except (BadZipFile, RuntimeError, NotImplementedError, ZlibError, EOFError) as exc:
        raise ValueError(f"{label}: corrupt ZIP: {exc}") from exc


def _read_layer(archive: ZipFile, name: str) -> dict:
    try:
        layer = json.loads(archive.read(name), parse_constant=_finite_float, parse_float=_finite_float)
        if not isinstance(layer, dict) or not isinstance(layer.get("features"), list):
            raise ValueError("expected a GeoJSON feature collection")
        return layer
    except (ValueError, BadZipFile, RuntimeError, NotImplementedError, ZlibError) as exc:
        raise ValueError(f"{archive.filename}: {name}: {exc}") from exc


def _validate_aoi_geographic_bounds(
    activation_id: str,
    features: list[dict[str, Any]],
    bounds: Sequence[float],
) -> None:
    """Reject a correctly hashed package whose AOI belongs to another location.

    Bounds are broad WGS84 envelopes recorded for each registered product AOI,
    ordered west, south, east, north. A package digest establishes byte
    identity; this independent check guards the catalog's geographic identity.
    """
    west, south, east, north = map(float, bounds)
    coordinates: list[tuple[float, float]] = []

    def collect(value: Any) -> None:
        if (isinstance(value, (list, tuple)) and len(value) >= 2
                and isinstance(value[0], (int, float))
                and isinstance(value[1], (int, float))):
            coordinates.append((float(value[0]), float(value[1])))
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)

    for feature in features:
        geom = feature.get("geometry") or {}
        if geom.get("type") in ("Polygon", "MultiPolygon"):
            collect(geom.get("coordinates", []))

    if not coordinates:
        raise ValueError(f"No polygon coordinates found in AOI for {activation_id}")

    outside = [(lon, lat) for lon, lat in coordinates
               if not (west <= lon <= east and south <= lat <= north)]
    if outside:
        lon, lat = outside[0]
        raise ValueError(
            f"{activation_id}: AOI coordinate ({lon:.6f}, {lat:.6f}) falls outside "
            f"registered WGS84 bounds ({west}, {south}, {east}, {north})"
        )


# CL-415 scooping needs a long, wide, open water surface (the manufacturer quotes
# roughly 1.3-1.4 km of water length and about 90 m width at sea level). CEMS
# hydrography also maps ponds, pools and marshes, so a water body is eligible
# only if it passes these geometric proxies; they are screening thresholds, not
# an operational assessment of depth, obstacles or approach paths.
SCOOPING_MIN_AREA_HA = 10.0
SCOOPING_MIN_EXTENT_M = 1300.0
SCOOPING_MIN_CLEARANCE_M = 45.0  # distance from the scooping point to the shore (half width)
NON_SCOOPABLE_TYPE_PREFIXES = ("BH090",)  # land subject to inundation (marsh, lagoons)

# Reviewed scooping sources outside the CEMS area of interest, per activation.
# CEMS maps hydrography only inside the AOI, so the reservoirs aircraft would
# actually use can be missing. Each entry: name, utm_easting_m, utm_northing_m
# (a point on open water, activation UTM zone), area_ha, source and reference.
#
# The entries below are OpenStreetMap natural=water / landuse=reservoir polygons
# within 30 km of the tactical window centre, retrieved from the Overpass API on
# 2026-10-05 and screened with _extract_water_waypoints (same thresholds and
# scooping_point as CEMS hydrography); the 1-3 nearest eligible bodies are kept.
# Excluded on review: Meandro El Melero (osm way/704298460, EMSR590), a river bend
# whose 1.4 km extent is the diagonal of a curve rather than a straight run.
# Data (c) OpenStreetMap contributors, available under the ODbL.
OSM_RETRIEVED_UTC = "2026-10-05"


def _osm_source(name: str, easting_m: float, northing_m: float, area_ha: float, extent_m: float,
                shore_clearance_m: float, osm_id: str) -> dict[str, Any]:
    return {"name": name, "utm_easting_m": easting_m, "utm_northing_m": northing_m, "area_ha": area_ha,
            "extent_m": extent_m, "shore_clearance_m": shore_clearance_m, "source": "OpenStreetMap",
            "reference": f"osm {osm_id}, retrieved {OSM_RETRIEVED_UTC}"}


def _sea_source(easting_m: float, northing_m: float, shore_clearance_m: float) -> dict[str, Any]:
    """Closest point of open sea to the window, as ``nearest_sea_point`` gives it (D-151)."""
    return {"name": "Sea", "utm_easting_m": easting_m, "utm_northing_m": northing_m, "area_ha": None, "extent_m": 1300.0,
            "shore_clearance_m": shore_clearance_m, "source": "CORINE Land Cover 2018",
            "reference": "class 523, closest point with 650 m of open water around"}


SCOOPING_SOURCES: dict[str, list[dict[str, Any]]] = {
    "EMSR369_AOI01": [_sea_source(761337.19, 4253985.72, 668.9)],
    "EMSR370_AOI01": [_sea_source(538963.63, 4073498.85, 657.9)],
    "EMSR455_AOI01": [_sea_source(634775.99, 4058147.47, 683.5)],
    "EMSR530_AOI01": [_sea_source(601160.23, 4243956.76, 686.2)],
    "EMSR540_AOI01": [_sea_source(694263.3, 4224886.52, 669.3)],
    "EMSR588_AOI01": [_sea_source(623110.81, 4255147.32, 675.7)],
    "EMSR578": [
        _osm_source("Pantà de Camarasa", 322486.15, 4643939.15, 551.08, 14160.5, 285.8, "relation/5598197"),
        _osm_source("Pantà de Sant Llorenç de Montgai", 320647.84, 4636430.05, 126.26, 4676.4, 360.5, "relation/6004039"),
        _osm_source("Pantà de Terradets", 325406.12, 4659203.28, 276.94, 5154.8, 410.0, "relation/5598230"),
    ],
    "EMSR590": [
        _osm_source("Embalse de Águeda", 205364.89, 4491741.66, 121.77, 7744.2, 148.4, "way/48120464"),
        _osm_source("Unnamed reservoir", 199781.31, 4485847.04, 16.01, 2606.0, 53.0, "way/675416760"),
    ],
    "EMSR625_AOI01": [
        _osm_source("Pantano del Regajo", 711437.29, 4418791.29, 75.01, 3210.5, 250.1, "way/30016888"),
        _osm_source("Embalse de Arenoso", 708428.31, 4440890.81, 294.76, 6192.4, 438.9, "relation/2566648"),
        _osm_source("Embassament d'Algar", 724426.17, 4407558.45, 13.45, 1427.7, 56.0, "way/981657125"),
    ],
    "EMSR602_AOI02": [
        _osm_source("Embalse de la Fuente del Azufre", 699460.02, 4715769.74, 23.5, 2573.0, 96.5, "way/23609119"),
        _osm_source("Embalse de Campañana", 683931.75, 4708094.96, 92.94, 1935.2, 360.4, "way/47234341"),
        _osm_source("Encoro de Penarrubia", 679858.92, 4703635.5, 112.26, 5832.6, 190.1, "relation/18080576"),
    ],
    # D-73 incidents without an eligible CEMS body, same query and screen.
    # OSM water=river sections were excluded on review (river reaches, not
    # scoopable straight runs), e.g. near EMSR458 and EMSR623.
    "EMSR375": [
        _osm_source("Embalse del Pontón Alto", 413016.94, 4529840.51, 66.56, 2687.3, 184.1, "relation/20054369"),
        _osm_source("Embalse de Pinilla", 432416.68, 4532088.12, 430.23, 5599.5, 630.9, "way/30822229"),
        _osm_source("Embalse de Navacerrada", 414840.17, 4507923.17, 73.12, 1522.2, 344.1, "way/19104785"),
    ],
    "EMSR458": [
        _osm_source("Unnamed reservoir", 277714.11, 4438195.69, 45.81, 1598.1, 178.7, "way/321883985"),
        _osm_source("Embalse de Baños", 254087.16, 4463454.91, 201.85, 3939.0, 424.4, "way/41763249"),
        _osm_source("Embalse de Navamuño", 263949.3, 4469790.62, 67.12, 2151.7, 253.7, "way/41762577"),
    ],
    "EMSR538": [
        _osm_source("Embalse de El Burguillo", 363916.61, 4476397.63, 855.5, 12799.9, 466.4, "relation/3836574"),
        _osm_source("Embalse del Castro de Las Cogotas", 357239.99, 4508457.15, 326.02, 6617.2, 286.9, "way/24314675"),
        _osm_source("Embalse del Charco del Cura", 372327.42, 4475796.18, 30.92, 2208.4, 113.4, "way/30141667"),
    ],
    "EMSR597": [
        _osm_source("Pantano de la Tranquera", 601308.99, 4566922.94, 440.38, 6601.2, 288.7, "relation/3875391"),
        _osm_source("Embalse de Maidevera", 603395.37, 4603655.55, 104.68, 2991.4, 209.6, "way/26438927"),
        _osm_source("Embalse de Monteagudo de las Vicarías", 568462.39, 4582142.74, 96.15, 2347.0, 273.4, "way/414475700"),
    ],
    "EMSR620": [
        _osm_source("Embalse de Riaño", 336750.37, 4759052.7, 2048.97, 16684.1, 644.5, "relation/254780"),
        _osm_source("Embalse de Besande", 347759.33, 4748148.6, 20.25, 1427.9, 99.5, "way/55081817"),
        _osm_source("Embalse de Compuerto", 351443.86, 4747454.94, 369.16, 8449.5, 314.9, "way/24365335"),
    ],
    "EMSR623": [
        _osm_source("Embalse del Val", 600420.21, 4636730.16, 97.39, 3151.2, 179.5, "way/243010131"),
        _osm_source("La Loteta", 638785.82, 4630443.69, 1051.66, 6664.8, 1206.0, "relation/20353654"),
    ],
    # New difficult fires whose closest water is the sea (D-151).
    "EMSR673_AOI01": [_sea_source(721372.68, 4212696.59, 687.5)],
    "EMSR678_AOI01": [_sea_source(287320.4, 4209509.61, 674.2)],
    "EMSR679_AOI01": [_sea_source(658768.09, 4349062.37, 650.6)],
    "EMSR688_AOI01": [_sea_source(728136.91, 4268826.29, 677.8)],
    "EMSR743_AOI01": [_sea_source(255173.24, 4253437.78, 708.8)],
    "EMSR812_AOI01": [_sea_source(306682.98, 4519176.91, 683.2)],
    "EMSR823_AOI01": [_sea_source(748639.1, 3902323.24, 692.9)],
    "EMSR832_AOI01": [_sea_source(479040.96, 4171165.32, 696.5)],
    # Sea points pinned by the training inventory (D-155).
    "EMSR672_AOI01": [_sea_source(754886.24, 4184292.04, 686.9)],
    "EMSR674_AOI01": [_sea_source(677310.93, 4198253.12, 670.9)],
    "EMSR690_AOI01": [_sea_source(725962.16, 4213185.79, 655.9)],
    "EMSR749_AOI01": [_sea_source(256054.14, 4522990.89, 690.2)],
    "EMSR806_AOI01": [_sea_source(425388.77, 4248157.02, 656.6)],
    "EMSR809_AOI01": [_sea_source(396317.04, 3874996.33, 651.1)],
    "EMSR833_AOI01": [_sea_source(555944.68, 4224015.92, 679.8)],
    "EMSR833_AOI02": [_sea_source(565965.84, 4238148.04, 650.1)],
    "EMSR907_AOI01": [_sea_source(281849.88, 3886111.89, 672.9)],
    "EMSR923_AOI01": [_sea_source(280847.81, 4304528.91, 704.7)],
    "EMSR931_AOI01": [_sea_source(619906.91, 4793734.27, 700.9)],
}


def _ring_area_m2(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))) / 2.0


def _inside_rings(points: np.ndarray, rings: list[np.ndarray]) -> np.ndarray:
    """Even-odd test over all rings of one polygon (outer ring and holes)."""
    inside = np.zeros(len(points), dtype=bool)
    px, py = points[:, 0][:, None], points[:, 1][:, None]
    for ring in rings:
        x1, y1 = ring[:, 0][None, :], ring[:, 1][None, :]
        x2, y2 = np.roll(ring[:, 0], -1)[None, :], np.roll(ring[:, 1], -1)[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            crosses = ((y1 > py) != (y2 > py)) & (px < x1 + (py - y1) * (x2 - x1) / (y2 - y1))
        inside ^= (crosses.sum(axis=1) % 2).astype(bool)
    return inside


def _shore_distance(points: np.ndarray, rings: list[np.ndarray]) -> np.ndarray:
    a = np.concatenate([ring for ring in rings])
    b = np.concatenate([np.roll(ring, -1, axis=0) for ring in rings])
    ab = b - a
    length2 = np.maximum((ab ** 2).sum(axis=1), 1e-12)
    best = np.full(len(points), np.inf)
    for chunk in range(0, len(points), 512):
        p = points[chunk:chunk + 512][:, None, :]
        t = np.clip(((p - a[None]) * ab[None]).sum(axis=2) / length2[None], 0.0, 1.0)
        nearest = a[None] + t[..., None] * ab[None]
        best[chunk:chunk + 512] = np.sqrt(((p - nearest) ** 2).sum(axis=2)).min(axis=1)
    return best


def scooping_point(polygons: list[list[np.ndarray]]) -> tuple[float, float, float]:
    """Point on open water farthest from the shore: (x, y, clearance_m).

    ``polygons`` are lists of UTM rings (outer ring first, then holes). A grid
    search is refined once around the best cell; the result always lies inside
    the water, unlike the mean of the polygon vertices.
    """
    best = (0.0, 0.0, -1.0)
    for rings in polygons:
        points = np.concatenate(rings)
        (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0)
        step = max(5.0, math.sqrt(max((x1 - x0) * (y1 - y0), 1.0) / 2500.0))
        centre, span = ((x0 + x1) / 2, (y0 + y1) / 2), ((x1 - x0) / 2 + step, (y1 - y0) / 2 + step)
        for _ in range(2):
            gx = np.arange(centre[0] - span[0], centre[0] + span[0] + step, step)
            gy = np.arange(centre[1] - span[1], centre[1] + span[1] + step, step)
            grid = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2)
            grid = grid[_inside_rings(grid, rings)]
            if not len(grid):
                break
            distance = _shore_distance(grid, rings)
            k = int(np.argmax(distance))
            if distance[k] > best[2]:
                best = (float(grid[k, 0]), float(grid[k, 1]), float(distance[k]))
            centre, span, step = tuple(grid[k]), (2 * step, 2 * step), step / 5
    return best


def nearest_sea_point(features: list[dict], centre_utm: tuple[float, float], utm_zone: int, reach_m: float,
                      step_m: float = 100.0) -> dict[str, Any] | None:
    """Closest point of the sea where a CL-415 can scoop, as a scooping source; None if there is none within ``reach_m``.

    The point farthest from the shore, used for lakes, would be far out at sea. Here it is the closest point of a grid
    with ``SCOOPING_MIN_EXTENT_M / 2`` of open water around it, so that a whole run fits in any direction. The outer
    limit of a sea polygon counts as shore. Waves, traffic and depth are not known.
    """
    cx, cy = centre_utm
    clearance = SCOOPING_MIN_EXTENT_M / 2
    limit = reach_m + clearance
    rings_utm = []  # every vertex, also the far ones: a row of constant northing can cross the coast at another latitude
    for feature in features:
        geometry = feature["geometry"]
        for rings in [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]:
            for ring in rings:
                rings_utm.append(np.array([wgs84_to_utm(point[0], point[1], zone=utm_zone) for point in ring]))
    if not rings_utm:
        return None
    a = np.concatenate(rings_utm)
    b = np.concatenate([np.roll(ring, -1, axis=0) for ring in rings_utm])
    offsets = np.arange(-int(reach_m // step_m), int(reach_m // step_m) + 1) * step_m
    found = []
    for y in cy + offsets:  # even-odd rule along each row; the classes of CORINE do not overlap
        crosses = (a[:, 1] > y) != (b[:, 1] > y)
        p, q = a[crosses], b[crosses]
        at = np.sort(p[:, 0] + (y - p[:, 1]) * (q[:, 0] - p[:, 0]) / (q[:, 1] - p[:, 1]))
        x = cx + offsets
        x = x[((len(at) - np.searchsorted(at, x, side="right")) % 2 == 1) & (np.hypot(x - cx, y - cy) <= reach_m)]
        found.append(np.column_stack([x, np.full(len(x), y)]))
    sea = np.concatenate(found)
    away = np.hypot(sea[:, 0] - cx, sea[:, 1] - cy)
    order = np.argsort(away, kind="stable")
    local = ((np.minimum(a, b) <= [cx + limit, cy + limit]) & (np.maximum(a, b) >= [cx - limit, cy - limit])).all(axis=1)
    a, ab = a[local], b[local] - a[local]
    length2 = np.maximum((ab ** 2).sum(axis=1), 1e-12)
    for first in range(0, len(order), 256):
        chunk = order[first:first + 256]
        gap = sea[chunk][:, None, :] - a[None]
        along = np.clip((gap * ab[None]).sum(axis=2) / length2[None], 0.0, 1.0)
        shore = np.sqrt(((gap - along[..., None] * ab[None]) ** 2).sum(axis=2)).min(axis=1, initial=np.inf)
        good = np.flatnonzero(shore >= clearance)
        if len(good):
            index = chunk[good[0]]
            open_m = float(shore[good[0]])
            return {"name": "Sea", "utm_easting_m": round(float(sea[index, 0]), 2), "utm_northing_m": round(float(sea[index, 1]), 2),
                    "area_ha": None, "extent_m": 2 * clearance, "shore_clearance_m": round(open_m, 1) if np.isfinite(open_m) else None,
                    "source": "CORINE Land Cover 2018", "reference": f"class {CLC_SEA_CODE}, closest point with {clearance:.0f} m of open water around"}
    return None


def _extract_water_waypoints(features: list[dict], utm_zone: int) -> list[dict[str, Any]]:
    """Hydrography polygons with size, extent and a scooping point on open water.

    ``eligible_for_scooping`` applies the CL-415 screening thresholds above.
    The point of an eligible body is the open-water point farthest from the
    shore; other bodies keep the mean of their vertices (informative only).
    """
    waypoints = []
    for hf in features:
        props = hf.get("properties", {})
        geom = hf.get("geometry", {})
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])
        if not coords:
            continue
        if gtype == "Point":
            polygons_ll = []
            all_ll = [(float(coords[0]), float(coords[1]))]
        elif gtype in ("Polygon", "MultiPolygon"):
            polygons_ll = [coords] if gtype == "Polygon" else coords
            all_ll = [(float(pt[0]), float(pt[1])) for poly in polygons_ll for ring in poly for pt in ring]
        else:
            continue
        if not all_ll:
            continue
        polygons = [[np.array([wgs84_to_utm(float(pt[0]), float(pt[1]), zone=utm_zone) for pt in ring])
                     for ring in poly if len(ring) >= 3] for poly in polygons_ll]
        polygons = [rings for rings in polygons if rings]
        area_ha = sum(_ring_area_m2(rings[0]) - sum(_ring_area_m2(h) for h in rings[1:])
                      for rings in polygons) / 1e4
        utm_points = np.concatenate([ring for rings in polygons for ring in rings]) if polygons else None
        extent_m = float(np.hypot(*(utm_points.max(axis=0) - utm_points.min(axis=0)))) if utm_points is not None else 0.0
        obj_type = props.get("obj_type", "Waterbody")
        name = props.get("name", obj_type)
        if name == "Unknown":
            name = obj_type
        candidate = (area_ha >= SCOOPING_MIN_AREA_HA and extent_m >= SCOOPING_MIN_EXTENT_M
                     and not str(obj_type).startswith(NON_SCOOPABLE_TYPE_PREFIXES))
        clearance = None
        if candidate:
            ux, uy, clearance = scooping_point(polygons)
            point = "open-water point farthest from the shore"
        else:
            clon = sum(p[0] for p in all_ll) / len(all_ll)
            clat = sum(p[1] for p in all_ll) / len(all_ll)
            ux, uy = wgs84_to_utm(clon, clat, zone=utm_zone)
            point = "mean of polygon vertices (may lie outside the water)"
        eligible = bool(candidate and clearance is not None and clearance >= SCOOPING_MIN_CLEARANCE_M)
        lon, lat = utm_to_wgs84(ux, uy, zone=utm_zone)
        waypoints.append({
            "name": name,
            "obj_type": obj_type,
            "lon_deg": round(lon, 6),
            "lat_deg": round(lat, 6),
            "utm_easting_m": round(ux, 2),
            "utm_northing_m": round(uy, 2),
            "area_ha": round(area_ha, 2),
            "extent_m": round(extent_m, 1),
            "shore_clearance_m": round(clearance, 1) if clearance is not None else None,
            "point": point,
            "eligible_for_scooping": eligible,
        })
    return waypoints


def build_cems_scenario(
    activation_id: str,
    zip_path: Path,
    cell_size_m: float = 100.0,
    stage: str = "del",
    landcover_path: Path | None = None,
) -> dict[str, Any]:
    """Build a georeferenced raster scenario from any reviewed Copernicus CEMS vector package.

    Parameters:
    - activation_id: reviewed activation code (e.g. 'EMSR578', 'EMSR590').
    - zip_path: path to vector zip archive.
    - cell_size_m: grid cell resolution in meters (default 100 m).
    - stage: product stage ('del', 'monit01', etc.).
    """
    if cell_size_m <= 0 or not math.isfinite(cell_size_m):
        raise ValueError("cell_size_m must be a positive finite number")

    act_info = ACTIVATIONS.get(activation_id.upper())
    if not act_info:
        raise ValueError(f"Unknown activation: {activation_id}")
    utm_zone = act_info["utm_zone"]
    epsg = act_info["epsg"]
    prod_info = act_info["products"].get(stage)
    if prod_info is None:
        raise ValueError(f"Unknown stage '{stage}' for activation {activation_id}")

    if not zip_path.exists():
        raise FileNotFoundError(f"Vector package not found: {zip_path}")
    actual_sha = file_hash(zip_path)
    if actual_sha not in (prod_info["sha256"], prod_info.get("layers_sha256")):
        raise ValueError(f"{zip_path}: {activation_id} {stage} source ZIP SHA-256 {actual_sha} differs from registered hash")

    _check_zip(zip_path, zip_path)
    with ZipFile(zip_path) as archive:
        names = archive.namelist()
        aoi_names = [n for n in names if "areaOfInterestA" in n and n.endswith(".json")]
        landuse_names = [n for n in names if "naturalLandUseA" in n and n.endswith(".json")]
        hydro_names = [n for n in names if "hydrographyA" in n and n.endswith(".json")]
        obs_names = [n for n in names if "observedEventA" in n and n.endswith(".json")]

        clc = prod_info.get("fuel_source") == "clc2018"
        if not aoi_names or not obs_names or not (landuse_names or clc):
            raise ValueError(f"{zip_path}: missing required GeoJSON layers (aoi, naturalLandUse, observedEvent)")

        aoi_data = _read_layer(archive, aoi_names[0])
        obs_data = _read_layer(archive, obs_names[0])
        if clc:
            landuse_data, hydro_data, from_file = _clc2018_layers(activation_id, prod_info, landcover_path)
        else:
            landuse_data = _read_layer(archive, landuse_names[0])
            hydro_data = (_read_layer(archive, hydro_names[0]) if hydro_names
                          else {"type": "FeatureCollection", "features": []})

    # An extract made from a local file names it; one from the service names the service.
    origin = ({"query_url": CLC2018_QUERY_URL} if not clc or from_file is None else from_file)

    _validate_aoi_geographic_bounds(
        activation_id.upper(),
        aoi_data.get("features", []),
        act_info["aoi_bounds_wgs84"],
    )

    # Compute bounding box in UTM coordinates from AOI polygon
    utm_coords: list[tuple[float, float]] = []
    for feat in aoi_data["features"]:
        geom = feat.get("geometry", {})
        coords = geom.get("coordinates", [])
        gtype = geom.get("type")
        if gtype == "Polygon":
            polys = [coords]
        elif gtype == "MultiPolygon":
            polys = coords
        else:
            continue
        for poly in polys:
            for ring in poly:
                for lon, lat in ring:
                    x, y = wgs84_to_utm(float(lon), float(lat), zone=utm_zone)
                    utm_coords.append((x, y))

    if not utm_coords:
        raise ValueError(f"No coordinates found in AOI for {activation_id}")

    xs = [c[0] for c in utm_coords]
    ys = [c[1] for c in utm_coords]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    # Grid dimensions aligned to cell_size_m
    cols = int(math.ceil((max_x - min_x) / cell_size_m))
    rows = int(math.ceil((max_y - min_y) / cell_size_m))

    # Grid cell center coordinates
    x_centers = min_x + (np.arange(cols) + 0.5) * cell_size_m
    y_centers = min_y + (np.arange(rows) + 0.5) * cell_size_m
    grid_x, grid_y = np.meshgrid(x_centers, y_centers)
    grid_points = np.column_stack((grid_x.ravel(), grid_y.ravel()))

    # Helper projection function for ray-casting
    def _proj(lon: float, lat: float) -> tuple[float, float]:
        return wgs84_to_utm(lon, lat, zone=utm_zone)

    # 1. Rasterize naturalLandUseA into Scott & Burgan fuel model codes
    fuel_flat = np.zeros(len(grid_points), dtype=np.int32)

    def _lookup_fuel(props: dict) -> int:
        info = props.get("info", "")
        code = info.split("-")[0].strip() if info else ""
        return universal_clc_to_scott_burgan(code)

    _rasterize_cems_polygons(landuse_data["features"], grid_points, fuel_flat, _lookup_fuel, _proj)

    # 2. Rasterize hydrographyA as nonburnable (code 0) and record water mask
    water_flat = np.zeros(len(grid_points), dtype=bool)
    if hydro_data["features"]:
        _rasterize_cems_polygons(hydro_data["features"], grid_points, fuel_flat, 0, _proj)
        _rasterize_cems_polygons(hydro_data["features"], grid_points, water_flat, True, _proj)

    # 3. Rasterize observedEventA (burn mask at stage)
    burn_flat = np.zeros(len(grid_points), dtype=bool)
    _rasterize_cems_polygons(obs_data["features"], grid_points, burn_flat, True, _proj)

    # Reshape to 2D
    fuel_grid = fuel_flat.reshape((rows, cols))
    water_mask = water_flat.reshape((rows, cols))
    burn_mask = burn_flat.reshape((rows, cols))

    cell_area_ha = (cell_size_m**2) / 10000.0
    burn_cells = int(np.sum(burn_mask))
    burn_area_ha = round(burn_cells * cell_area_ha, 4)

    # Extract water scooping waypoints
    utm_waypoints = _extract_water_waypoints(hydro_data.get("features", []), utm_zone=utm_zone)


    return {
        "schema_version": SCHEMA_VERSION,
        "scenario_id": f"cems-{activation_id.lower()}-{stage}-0.1",
        "activation_id": activation_id.upper(),
        "name": act_info["name"],
        "region": act_info["region"],
        "default_split": act_info["default_split"],
        "provenance": {
            "source": f"Copernicus Emergency Management Service On-Demand Mapping, {activation_id} ({act_info['name']})",
            "source_page": act_info["source_page"],
            "license": "Copernicus terms of use (open access, attribution required)",
            "source_zip_sha256": actual_sha,
            "source_stage": stage,
            "source_product_code": prod_info["product_code"],
            "source_product_filename": prod_info["vector_filename"],
            "source_url": cems_product_url(activation_id, stage),
            # Only Rapid Mapping incidents carry this key, so earlier scenario hashes are unchanged.
            **({"fuel_source": {"dataset": "CORINE Land Cover 2018 (EEA)", **origin,
                                "extract_sha256": prod_info["landcover_sha256"]}}
               if prod_info.get("fuel_source") == "clc2018" else {}),
            "image_acquired_at_utc": prod_info["acquired_at_utc"],
            "acquired_at_utc": prod_info["acquired_at_utc"],
            "units": {"coordinates": "m", "cell_size": "m", "burned_area": "ha"},
            "resolution_m": cell_size_m,
            "coordinate_contract": {
                "grid_origin": "southwest cell boundary in projected CRS meters",
                "array_axes": "row increases north; column increases east",
                "source_sampling": "cell centers at origin + (index + 0.5) * resolution",
                "fuel_coverage": "code 0 combines water, nonburnable, unmapped, and unavailable coverage; no independent source-coverage mask",
            },
        },
        "position_semantics": {
            "source_raster_samples": "cell centers",
            "discrete_drop_targets": "local cell-anchor proxies (column * resolution, row * resolution), not measured physical drop centers",
        },
        "crs": {
            "authority": "EPSG",
            "code": epsg,
            "utm_zone": utm_zone,
            "horizontal_datum": "ETRS89",
        },
        "grid": {
            "rows": rows,
            "cols": cols,
            "cell_size_m": cell_size_m,
            "origin_utm_easting_m": round(min_x, 3),
            "origin_utm_northing_m": round(min_y, 3),
            "origin_semantics": "southwest cell boundary",
            "extent_ha": round(rows * cols * cell_area_ha, 2),
        },
        "initial_perimeter": {
            "burned_cells_count": burn_cells,
            "rasterized_area_ha": burn_area_ha,
            "reported_satellite_area_ha": prod_info.get("reported_area_ha"),
            "discretization_error_ha": round(burn_area_ha - prod_info.get("reported_area_ha", burn_area_ha), 4),
        },
        "fuel_grid": fuel_grid.tolist(),
        "water_mask": water_mask.tolist(),
        "burn_mask": burn_mask.tolist(),
        "water_scooping_waypoints": utm_waypoints,
    }


def _clc2018_layers(activation_id: str, prod_info: dict[str, Any],
                    landcover_path: Path | None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Land use and hydrography stand-ins from a verified CORINE 2018 extract (D-75).

    Land cover polygons carry their Code_18 in ``info`` like CEMS naturalLandUseA,
    so the same crosswalk applies; CORINE water bodies (512) are the hydrography
    screened for scooping. CORINE has no names, so bodies are labelled by class.
    """
    if landcover_path is None or not landcover_path.is_file():
        raise FileNotFoundError(f"{activation_id}: CORINE 2018 extract {landcover_filename(activation_id)} is required; "
                                "fetch it with `python -m pandion.cems_catalog fetch-landcover`")
    content = landcover_path.read_bytes()
    digest = sha256(content).hexdigest()
    if digest != prod_info["landcover_sha256"]:
        raise ValueError(f"{activation_id}: CORINE extract SHA-256 {digest} differs from registered "
                         f"{prod_info['landcover_sha256']}")
    try:
        extract = json.loads(content, parse_float=_finite_float, parse_constant=_finite_float)
        if not isinstance(extract, dict) or any(not isinstance(extract.get(key), list) for key in ("features", "water_bodies")):
            raise ValueError("expected CORINE features and water bodies")
        from_file = extract.get("file_source")
        if from_file is not None and (not isinstance(from_file, dict) or set(from_file) != {"file", "md5", "record"}):
            raise ValueError("invalid file_source")
    except ValueError as exc:
        raise ValueError(f"{landcover_path}: {exc}") from exc
    land = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"info": f["properties"]["Code_18"]}, "geometry": f["geometry"]}
        for f in extract["features"]]}
    water = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"obj_type": "CLC 512", "name": "CORINE 512 water body"},
         "geometry": f["geometry"]} for f in extract["water_bodies"]]}
    return land, water, from_file


def _rasterize_cems_polygons(
    features: list[dict],
    grid_points: np.ndarray,
    target_grid: np.ndarray,
    value_lookup: Any,
    proj_func: Any,
) -> None:
    """Rasterize features into target_grid using bounding box ray-casting with proj_func."""
    for feat in features:
        val = value_lookup(feat["properties"]) if callable(value_lookup) else value_lookup
        geom = feat.get("geometry")
        if not geom:
            continue
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])
        if gtype == "Polygon":
            polys = [coords]
        elif gtype == "MultiPolygon":
            polys = coords
        else:
            continue

        for poly in polys:
            if not poly or not poly[0]:
                continue
            outer = np.array([proj_func(lon, lat) for lon, lat in poly[0]], dtype=float)
            bb_x0 = float(outer[:, 0].min())
            bb_x1 = float(outer[:, 0].max())
            bb_y0 = float(outer[:, 1].min())
            bb_y1 = float(outer[:, 1].max())

            sub_idx = np.where(
                (grid_points[:, 0] >= bb_x0) & (grid_points[:, 0] <= bb_x1) &
                (grid_points[:, 1] >= bb_y0) & (grid_points[:, 1] <= bb_y1)
            )[0]
            if len(sub_idx) == 0:
                continue

            in_poly = _points_in_polygon(grid_points[sub_idx], outer)
            for hole in poly[1:]:
                if not hole:
                    continue
                hole_pts = np.array([proj_func(lon, lat) for lon, lat in hole], dtype=float)
                in_hole = _points_in_polygon(grid_points[sub_idx], hole_pts)
                in_poly = in_poly & ~in_hole

            target_grid[sub_idx[in_poly]] = val


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "fetch", "fetch-landcover", "build"))
    parser.add_argument("--activation", type=str, default="EMSR578")
    parser.add_argument("--stage", type=str, default="del")
    parser.add_argument("--directory", type=Path, default=Path("data/raw/cems"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--clc2018", type=Path, metavar="FILE",
                        help="fetch-landcover: read this CORINE 2018 GeoPackage instead of asking the service")
    args = parser.parse_args()

    try:
        if args.action == "list":
            print(f"{'Activation':<10} {'Name':<28} {'Region':<20} {'UTM Zone':<10} {'Split':<12}")
            print("-" * 82)
            for act_id, info in ACTIVATIONS.items():
                print(f"{act_id:<10} {info['name']:<28} {info['region']:<20} {info['utm_zone']:<10} {info['default_split']:<12}")

        elif args.action == "fetch":
            target = args.directory / raw_package_name(args.activation, args.stage)
            path = fetch_cems_package(args.activation, args.stage, target)
            print(f"Downloaded and verified {args.activation} {args.stage} -> {path}")

        elif args.action == "fetch-landcover":
            target = args.directory / landcover_filename(args.activation)
            digest = fetch_clc2018(args.activation, target, args.clc2018)
            print(f"Wrote CORINE 2018 extract for {args.activation} -> {target} (sha256 {digest})")

        elif args.action == "build":
            activation = args.activation.upper()
            zip_path = args.directory / raw_package_name(activation, args.stage)
            product = ACTIVATIONS.get(activation, {}).get("products", {}).get(args.stage, {})
            landcover = args.directory / landcover_filename(activation) if product.get("fuel_source") == "clc2018" else None
            protect_inputs(args.output, zip_path, landcover)
            scenario = build_cems_scenario(activation, zip_path, stage=args.stage, landcover_path=landcover)
            payload = json.dumps(scenario, indent=2, allow_nan=False)
            if args.output:
                atomic_write(args.output, payload)
                print(f"Built scenario for {args.activation} -> {args.output}")
            else:
                print(payload)
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as exc:
        parser.error(f"{args.directory}: {exc}")


if __name__ == "__main__":
    main()
