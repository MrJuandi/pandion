# Data and validation

Where the data comes from, which parts are real and which are invented, and what was never validated. Reviewed on 2026-12-26.

**In one line:** the places are real, the fires are not. Maps, heights, vegetation and imagery come from public sources. The starting points and the wind are drawn at random, and the behaviour of fire and water has not been checked against real fires.

- [What is real and what is not](#what-is-real-and-what-is-not)
- [Fires](#fires)
- [Sources](#sources)
- [What was compared with real fires](#what-was-compared-with-real-fires)
- [What validation would need](#what-validation-would-need)
- [Rules for data](#rules-for-data)

## What is real and what is not

| Part of a scenario | Kind | Detail |
|---|---|---|
| Place and burnt area | **Observed** | Copernicus map made from a satellite image after the fire. It limits where the simulated fires start; it is not a history of how the fire spread |
| Heights | **Observed** | IGN (Spain) or Copernicus GLO-30 (elsewhere), which includes trees and buildings. The families of the main configuration have heights displaced by up to 95 m, with [no measurable effect](EVALUATION.md#displaced-elevations-d-113-2026-12-22). The [corrected baseline](../experiments/corrected-family/README.md#the-corrected-baseline) has them read again (D-160) |
| Water point | **Observed** | A lake, a reservoir or, since D-151, the sea, large enough for a CL-415 (D-70). Waves and depth are not known |
| Imagery | **Observed** | Sentinel-2, weeks before the fire |
| Vegetation | **Inferred** | Land cover translated to Scott and Burgan fuels with a written table. Land cover is not a measured fuel load. Code 0 mixes water, bare ground and missing data |
| Moisture | **Invented**, from published values | One of four Scott and Burgan (2005) scenarios, from very dry to moist (D-74). It is not the climate of those fires |
| Wind | **Invented** | Drawn at random, changes every 15 minutes, the same over the whole grid (D-60) |
| Starting points | **Invented** | Two to four single cells inside the burnt area (D-74) |
| Aircraft speed, refill time | **Assumed** | 80 m/s and 180 s ([sources](PHYSICAL_MODEL_V0.md#aircraft)) |
| What water does | **Assumed**, from a guide | Limits of a theoretical guide, on another fuel ([sources](PHYSICAL_MODEL_V0.md#water)) |
| What the controller sees | **Assumed** | The whole grid at every moment, without error (D-49) |

One fire, EMSR578, can use the half-hour weather of a real station ([how](ENVIRONMENT_INTEGRATION.md#weather)).

## Fires

One activation is one Copernicus request, and it can have several mapped areas. An activation is only used for one thing. The areas of the catalogue (`pandion.cems_catalog`):

| Use | Areas | State |
|---|---|---|
| Main configuration: training | 29 areas of 24 Spanish activations, 928 scenarios | In use |
| Main configuration: choosing the weights | EMSR457, EMSR632, EMSR719, EMSR892, 128 scenarios | In use |
| Main configuration: unseen | EMSR837 (nine areas) and EMSR590, 312 scenarios | Flown many times: they cannot confirm anything new |
| Reserved test | EMSR592 and EMSR600, 24 scenarios | [Opened once](RESERVED_TEST.md) on 2026-12-24, used up |
| New, for training | EMSR678 and EMSR812 (D-153), and 21 more (D-155) | Used in the [training of 2026-12-26](NEXT_TRAINING.md#step-3-in-detail). Ten of them are now [set apart to compare](NEXT_TRAINING.md#step-5-in-detail) (D-160) |
| New, final test | 22 areas, 704 cases (D-152 and D-163) | [Closed](NEW_FIRES.md#rules-for-choosing-and-using-them-2026-12-25): no rule or network may fly them |

All of EMSR837 and EMSR881 stayed out of the [training of 2026-12-26](NEXT_TRAINING.md#step-3-in-detail).

## Sources

| Need | Source | Limits |
|---|---|---|
| Burnt areas | [Copernicus EMS](https://mapping.emergency.copernicus.eu/) | One image after the fire |
| Land cover, fires before 2023 | The `naturalLandUseA` layer of the Copernicus package | Classes of CORINE |
| Land cover, fires from 2023 on | [CORINE Land Cover 2018](https://land.copernicus.eu/en/products/corine-land-cover/clc2018) | Eight years old for the last fires. The service answers 403; a [local file](NEW_FIRES.md#corine-from-a-local-file) works |
| Heights in Spain | [IGN 25 m terrain](https://servicios.idee.es/wcs-inspire/mdt), CC BY 4.0 | Date of the flight unknown |
| Heights elsewhere | [Copernicus GLO-30](https://copernicus-dem-30m.s3.amazonaws.com/readme.html) | A surface model, with trees and buildings |
| Imagery | [Sentinel-2 L2A](https://registry.opendata.aws/sentinel-2-l2a-cogs/) | A colour picture, not calibrated values. It cannot show the fire live: it passes every few days |
| Water | Copernicus hydrography, CORINE, [OpenStreetMap](https://www.openstreetmap.org/copyright) (ODbL) | Scooping is judged by size only |
| Station weather | [Meteocat](https://www.meteo.cat/wpweb/serveis/dades-obertes/) | One station, one fire |
| Surroundings in the viewer | [IGN PNOA orthophoto](https://www.ign.es/wms-inspire/pnoa-ma), CC BY 4.0 | Only for display (D-112) |

Terrain acquisition reads GLO-30 tiles as self-contained GeoTIFFs and disables GDAL's search for side files.

Considered and not used: [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) hotspots, [AEMET](https://www.aemet.es/en/datos_abiertos/AEMET_OpenData) and [ERA5](https://www.ecmwf.int/en/forecasts/datasets/era5-hourly-data-single-levels-1940-present) weather. Papers and consultation dates are in [REFERENCES.md](REFERENCES.md).

## What was compared with real fires

| Comparison | Result |
|---|---|
| [Annaburroo](history/VALIDATION_ANNABURROO.md): the first spread formula against 120 experimental grass plots | Mean error of 0.53 m/s. It says how well the formula transfers, and does not validate the simulator |
| [EMSR578](history/PILOT_ENVIRONMENT.md#diagnostic-evidence-and-next-gate): the same place on the days after | Far too much fire, 15,900 ha against 2,108 after one day, with constant weather and no firefighting. It does not reproduce that fire |
| Pyretechnics' own solver, on an inclined plane | Found the slope error of D-128: 4 % too fast at a slope of 0.3 and 16 % at 0.6 |
| A second solver written apart (D-141) | Same arrival times. It checks the code, not the physics |

**So no result says how a real fire would behave.** The project does not pursue that (D-109): it compares controllers inside one simulator.

## What validation would need

For whoever takes it up:

- Spread without firefighting, against observed perimeters at the same hours, on fires not used to adjust anything.
- Wind and moisture measured over the terrain, not at one station.
- Water drops measured on Mediterranean shrub: footprint, what they hold and for how long.
- Aircraft cycles from flight records.
- Errors and delays of a real sensor.
- The same comparisons with other cell sizes on uneven terrain.

[TRAINING_READINESS.md](history/TRAINING_READINESS.md) is the list of evidence that was written for it.

## Rules for data

- **Record the origin** of every layer: provider, version, date, projection, units, licence, SHA-256, and whether it is observed, inferred or invented.
- **Do not present as observed** something inferred because it is drawn on a real map.
- **Hashes.** Each scenario carries its own hash and that of the scenario it comes from. The loader refuses duplicates, missing files, a wrong use or a package that is not the one of the catalogue. A right hash does not prove that the fire is well identified: three of the first four were wrong until [2026-10-01](history/FIRST_REAL_FAMILIES.md#correction-of-the-source-identity).
- **Leaks.** Say of every input who would know it and when. Changing a hidden cell, or the weather to come, must not change the observation, the allowed orders or the rules.
- **Licences.** Copernicus, IGN and OpenStreetMap ask for credit. The licence of each source has to be reviewed before any data is published ([checklist](PUBLICATION_CHECKLIST.md)).
