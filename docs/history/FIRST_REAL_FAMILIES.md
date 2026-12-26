# The first families on real maps

**Historical record.** How the scenario families of October 2026 were built, step by step, with the checks of each one. It describes that moment and not the current configuration; for that, see [USAGE](../USAGE.md).

The main configuration uses the last one, `geographic-multi-ignition-family-d73-20261006`. The generator has changed since (D-113, D-133, the draw of the foci), so these commands no longer give the same files; [REPRODUCING.md](../REPRODUCING.md#inputs) identifies them by hash.

## The four first fires, with heights and weather (2026-10-01)

Build the offline interface with real heights in the simulation and historical station conditions for Artesa:

```sh
# Requires the four verified local CEMS ZIPs under data/raw/cems.
.venv/bin/python -m pandion.geographic_family --raw-dir data/raw/cems --output-dir runs/geographic-family-source-corrected-20261001
.venv/bin/python -m pip install -r requirements-terrain.txt
.venv/bin/python -m pandion.terrain_acquire --scenarios-dir runs/geographic-family-source-corrected-20261001 --output-dir data/raw/geographic-environment-source-corrected-20261001
.venv/bin/python -m pandion.environment_family --scenarios-dir runs/geographic-family-source-corrected-20261001 --terrain-dir data/raw/geographic-environment-source-corrected-20261001 --weather-audit runs/pilot-environment-20260930/weather.json --pilot-scenario runs/emsr578-pilot-scenario.json --output-dir runs/geographic-environment-family-20261001
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pandion.workspace --scenarios-dir runs/geographic-environment-family-20261001 --output-dir runs/environment-workspace
```

Every output directory must be new or empty. The weather audit and original pilot are prepared with the commands in [PILOT_ENVIRONMENT.md](PILOT_ENVIRONMENT.md). Omit both `--weather-audit` and `--pilot-scenario` to use clearly labeled synthetic constant weather with real heights. Acquisition uses IGN/CNIG terrain in Spain and Copernicus GLO-30 surface heights for France/Italy; it needs network access, `curl`, and optional Rasterio for the latter. Terrain acquisition publishes its files after every requested crop is valid, so a failed run can use the same destination on retry. Environment enrichment requires terrain for each incident in the input family. The derived family records hashes, CRS, source and resolution and rejects missing heights. Its grid remains 100 m; source resolution is 25/30 m.

The default runs three baselines on the first two development cases, showing the remaining cases as static maps. `--episodes 0` produces cartography only. The 24 cases represent four incidents, not 24 independent fires: Artesa (EMSR578), Ladrillar/Las Hurdes (EMSR590), Landiras (EMSR592, France), and Massarosa (EMSR600, Italy). Validation/reserved cases never run episodes through this command. The 2026-10-01 source audit corrected the previous incident names, acquisition times and Massarosa CRS. Regenerate stale `geographic-family-real-v2` outputs; they are rejected by current provenance checks.

**The new environment family uses sourced elevations in Pyretechnics slope and public PPO terrain channels.** Artesa uses time-dependent Baldomar 2 m station wind as an explicitly uncalibrated, spatially uniform midflame proxy. Temperature/RH drive a Simard equilibrium plus 1/10/100 h moisture-lag estimate; initial/live moisture remains modeled. The dry-interval mode rejects rain instead of inventing wetting. Other incidents retain synthetic weather. Half-hour aggregates reach the controller only at interval end; source delivery latency is unknown and assumed zero. These assumptions are exploratory, not a reconstruction or physical validation. See [ENVIRONMENT_INTEGRATION.md](../ENVIRONMENT_INTEGRATION.md).

To train fresh weights on this changed environment and show them alongside baselines:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pandion.geographic_ppo --train --updates 6 --episodes-per-update 1 --scenarios-dir runs/geographic-environment-family-20261001 --seed 42 --checkpoint runs/geographic-environment-ppo-20261001/model.pt --output runs/geographic-environment-ppo-20261001/train.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pandion.workspace --scenarios-dir runs/geographic-environment-family-20261001 --output-dir runs/environment-workspace-with-ppo --checkpoint runs/geographic-environment-ppo-20261001/model.pt --training-report runs/geographic-environment-ppo-20261001/train.json
```

Keep weights with their matching report. Manifest-bound development hashes must match; old flat-terrain checkpoints cannot be represented as trained on the new family. Weights do not embed report identity or optimizer state. The optional `--terrain` + `--terrain-scenario` display overlay remains for legacy flat episodes and full pilot cartography; it is unnecessary for the environment family. The full pilot is historical cartography without an episode. Training is development-only and exploratory; the number of updates does not demonstrate skill or geographic generalization.

## More fires and small ignitions (D-56, D-57, D-73 to D-75)

Small ignitions inside the CEMS burned area replace the delineation as the initial state (D-56), and five more Spanish delineation products extend development only (D-57). Validation and reserved incidents are unchanged.

```sh
# Requires the five additional verified packages in data/raw/cems (emsr583_del.zip, emsr625-aoi01_del.zip, emsr625-aoi02_del.zip, emsr602-aoi02_del.zip, emsr602-aoi04_del.zip).
.venv/bin/python -m pandion.geographic_family --raw-dir data/raw/cems --output-dir runs/geographic-family-expanded-20261002 --extra-development all
.venv/bin/python -m pandion.terrain_acquire --scenarios-dir runs/geographic-family-expanded-20261002 --output-dir data/raw/geographic-environment-new-incidents-20261002 --activations EMSR583 EMSR625_AOI01 EMSR625_AOI02 EMSR602_AOI02 EMSR602_AOI04
# Combine with the earlier four terrain files and sources.json entries into data/raw/geographic-environment-expanded-20261002, then:
.venv/bin/python -m pandion.environment_family --scenarios-dir runs/geographic-family-expanded-20261002 --terrain-dir data/raw/geographic-environment-expanded-20261002 --weather-audit runs/pilot-environment-20260930/weather.json --pilot-scenario runs/emsr578-pilot-scenario.json --output-dir runs/geographic-environment-family-expanded-20261002
.venv/bin/python -m pandion.ignition_family --scenarios-dir runs/geographic-environment-family-expanded-20261002 --output-dir runs/geographic-ignition-family-expanded-20261002 --development-ignitions 4
```

D-73 adds fourteen more Spanish delineation products to development (EMSR365, EMSR375, EMSR457, EMSR458, EMSR522, EMSR538, EMSR545, EMSR581, EMSR597, EMSR599 AOI01/AOI02, EMSR620, EMSR623, EMSR632), giving 20 development incidents. Fetch each with `python -m pandion.cems_catalog fetch --activation ID`, then:

```sh
.venv/bin/python -m pandion.geographic_family --raw-dir data/raw/cems --output-dir runs/geographic-family-d71-20261006 --extra-development all
.venv/bin/python -m pandion.terrain_acquire --scenarios-dir runs/geographic-family-d71-20261006 --output-dir data/raw/geographic-environment-d71-new-incidents-20261006 --activations EMSR365 EMSR375 EMSR457 EMSR458 EMSR522 EMSR538 EMSR545 EMSR581 EMSR597 EMSR599_AOI01 EMSR599_AOI02 EMSR620 EMSR623 EMSR632
# Combine with data/raw/geographic-environment-expanded-20261002 into data/raw/geographic-environment-d71-20261006, then:
.venv/bin/python -m pandion.environment_family --scenarios-dir runs/geographic-family-d71-20261006 --terrain-dir data/raw/geographic-environment-d71-20261006 --weather-audit runs/pilot-environment-20260930/weather.json --pilot-scenario runs/emsr578-pilot-scenario.json --output-dir runs/geographic-environment-family-d71-20261006
.venv/bin/python -m pandion.multi_ignition_family --scenarios-dir runs/geographic-environment-family-d71-20261006 --output-dir runs/geographic-multi-ignition-family-d71-20261006
# Imagery for the new incidents only (--activations), merged with the earlier 8 px directory, then downsampled to 4 px:
.venv/bin/python -m pandion.imagery_acquire runs/geographic-multi-ignition-family-d71-20261006 runs/geographic-imagery-s2-d71-new-20261006 --activations EMSR365 ...
```

D-74 changes the physics and the scenario mix: a drop treats one cell that holds only fronts up to 1,000 kW/m, fuel moisture follows the Scott and Burgan D1L1–D4L4 scenarios and multi-focus ignitions are single cells (family 0.2). Regenerate the chain above (same terrain and imagery) into `runs/geographic-family-d72-20261006`, `runs/geographic-environment-family-d72-20261006` and `runs/geographic-multi-ignition-family-d72-20261006`; results from earlier families are not comparable.

D-75 adds 22 Rapid Mapping incidents (2023–2026) whose fuel comes from CORINE 2018. For each, fetch the package and the pinned land-cover extract, then regenerate the chain (terrain and imagery only for the new incidents, `--activations`):

```sh
.venv/bin/python -m pandion.cems_catalog fetch --activation EMSR921
.venv/bin/python -m pandion.cems_catalog fetch-landcover --activation EMSR921
```

## Correction of the source identity

The prior registered ZIP bytes were real, but catalog names/times were wrong. A hash check alone did not establish geographic identity. The official AOI01 DEL maps and source GeoJSON/XML identify:

| Product | Actual selected location | Post-event acquisition UTC | CRS |
|---|---|---|---|
| EMSR578 | Artesa de Segre, Spain | 2022-06-17 10:06 | EPSG:25831 |
| EMSR590 | Ladrillar / Las Hurdes, Spain | 2022-07-14 10:48 | EPSG:25830 |
| EMSR592 | Landiras, France | 2022-07-17 10:26 | EPSG:25830 |
| EMSR600 | Massarosa, Italy | 2022-07-21 10:23 | EPSG:25832 |

EMSR592 AOI01 is not Sierra de Mijas; EMSR600 is not Vall d'Ebo; EMSR590 is not Casas de Miravete. The catalog now checks broad WGS84 location envelopes after digest verification. Massarosa is regenerated in zone 32, so all derived positions/rasters/hashes change. Its old zone-30 coordinates were outside the useful projection region. EMSR592 reported burned area is the sum of nine source feature areas (6,726.49 ha), not the first polygon (41.68 ha). Original products and ZIP digests are preserved. Stale families fail current catalog provenance checks and must be regenerated. Official map links and primary references are in [REFERENCES.md](../REFERENCES.md).

## Recorded evidence of 2026-10-01

| Tactical crop | Height range (m) | Source | Raw crop SHA256 |
|---|---:|---|---|
| EMSR578 | 290–1025 | IGN/CNIG 25 m terrain | `32616c5a5add1bedbdf8d3eae1d4c5db1da2cda42e90473f9a13f0326edcb1eb` |
| EMSR590 | 587–1408 | IGN/CNIG 25 m terrain | `17c43516bdb44536142a435f768f75e74114650b8ed3cdc238ca29158311961d` |
| EMSR592 | 58.696–95.783 | Copernicus GLO-30 DSM | `89414204bb0d9990782c182ec67a8bfd3052a4f1b53be5a6ca760cebdfdfc6ae` |
| EMSR600 | 1.979–455.177 | Copernicus GLO-30 DSM | `f9635dd6c3e41815cdd0d82dd526607340ea0fcd01ce92e4513bc5d7020224d7` |

The acquired environment family manifest SHA256 is `3c03697a4d25aab328f27ce6e465e9b788d574c61cb78d36736281a14545cdc7`; weather audit SHA256 is `a87db3582da6215cea8f31db3a5f0958e0b9e83fa3dd953ad83d2b00c1a07837`. Development/validation/reserved membership remains 8/8/8. Reserved/validation data were acquired and inspected as static maps, with no episodes or policy selection on either split.

A fresh recurrent geographic PPO run used seed 42, six updates, one episode per update and the eight development cases. Its first development deterministic rollout produced 1,356 ha final reached area (initial footprint 1,146 ha), 14 drops/refills, 85,918 L, 123.521 km and zero rejected orders in 29 steps. These are technical endpoint records from a changed environment and six training episodes, not evidence of policy improvement or physical/generalization performance. Initial cumulative burned cells remain the engine's ignition proxy. Older flat-terrain metrics are not comparable as a controlled policy improvement experiment.

Weights SHA256: `6d4120424e5b0081fc7c493cd6ab91fd3a8903a4ec04cb22c67883774811943d`. Training report SHA256: `548ca91037b22defc592efb16b6bdc973a7618f0876bea52d893726cf8587299`. The report binds dataset hashes; the bare weights/report pair remains caller-associated and has no optimizer or RNG state.

Checks run on 2026-10-01:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
PANDION_PYTHON=.venv/bin/python node tests/viewer_browser.cjs
PANDION_PYTHON=.venv/bin/python node tests/scene_browser.cjs
PANDION_PYTHON=.venv/bin/python node tests/landscape_browser.cjs
PANDION_PYTHON=.venv/bin/python node tests/catalog_browser.cjs
```

Python: 216 tests passed, no skips. Browser: scenario/policy boundaries, rectangular 2D/3D, altitude/slope colors, delivered-weather timing, distinct current/completed intervals, synthetic-weather blanks, comparisons, static controls, orbit/playback and 390 px overflow checks passed. The browser command requires resolvable Playwright/Chromium; local verification used bundled Node 24.19.0 and Playwright Chromium 151.0.7922.34, and the same test passed with system Chrome. Actual workspace inspection at 1440 and 390 px reported zero page errors and zero horizontal overflow. Fixtures are deterministic and do not establish statistical policy performance. Missing/nonfinite/misaligned heights, variable gaps/units/quality, duplicate weather rows and premature delivery are rejected by focused tests.

## First imagery acquisition (2026-10-02)

Acquisition on 2026-10-02 for `runs/geographic-environment-family-expanded-20261002` (output `runs/geographic-imagery-s2-20261002`, 9 grids) used one clear scene for eight grids, dated 2022-05-28 to 2022-08-03 and 14–24 days before each activation, and a three-scene spring composite for EMSR578 (2022-04-30, 47 days before activation, for 91.9% of pixels; 2022-05-30 and 2022-05-15 filling 5.0% and 3.1% of cloud-buffered pixels). As a registration check, the correlation between burnable cells in the fuel map and cell greenness (green minus red) is highest for the stored orientation where the fuel map has nonburnable contrast: EMSR600 +0.50 (flipped +0.02, mirrored +0.21), EMSR583 +0.23 (−0.11, −0.01), EMSR602_AOI04 +0.24 (−0.03, +0.15). Grids with almost no nonburnable cells give no usable signal.

## Data checks of the four-fire family

An audited candidate observed series is documented in [VALIDATION_EMSR578.md](VALIDATION_EMSR578.md): three Copernicus EMSR578 AOI01 cumulative burned-area polygons with source ZIP checksums and image acquisition times. Under Decision D-34, this is generalized into a multi-incident catalog (`pandion.cems_catalog`) incorporating EMSR578 (Artesa de Segre), EMSR590 (Ladrillar/Las Hurdes), EMSR592 (Landiras, France), and EMSR600 (Massarosa, Italy). The universal geodesy module (`pandion.geodesy`) projects across UTM zones including 30N, 31N and 32N using a truncated transverse-Mercator series without GIS dependencies. The geographic family builder requires all four source bases by default; `--raw-dir data/raw/cems` expects the four `<activation>_del.zip` files and performs no automatic download. Reserved scenarios alternate EMSR592 and EMSR600, with at least two reserved scenarios required. Explicit `--synthetic` generation marks both manifest and scenarios `synthetic_fixture`; it supports offline checks, not incident evidence. Output into a non-empty directory is rejected to prevent stale or mixed family membership. Each real base records the computed source ZIP SHA-256 (checked against the catalog before rasterization), product stage/code/filename, official URL and activation page, image acquisition time, CRS, units, and raster resolution. Derived scenarios retain the base hash, canonical parent hash, crop indices/origin/window, and their own canonical hash in the family manifest. Fuels remain an inferred land-cover crosswalk; wind, moisture, and survey timing are synthetic; topography is explicitly flat (no DEM is currently required). The satellite acquisition timestamp applies to the product's mapped static perimeter; it does not reconstruct a continuously observed active-front chronology or represent a live controller observation. Geographic PPO requires a complete, valid, manifest-matched split of the requested source kind; fixture loading is explicit and requires a previously generated synthetic family. Training/selection reports identify scenario IDs, hashes, source kinds, and directory. These ingestion checks do not validate fuels, terrain, weather, suppression, or physical performance.

**Geographic data verification (initial source audit):** independent end-to-end verification generated 24 static maps from the four locally cached CEMS ZIPs and matched their registered SHA-256 digests. Persisted scenario content hashes, embedded hashes, and manifest hashes agreed for all 24. Direct source reconstruction also matched the family parent hash for development-00 (EMSR578; `ed1c1b200a9eb3bb5cddc0b205ba6b2c9ad3cd52279bc84c63ab424a92024cb1`) and validation-00 (EMSR590; `c22c9b1116a5958d9efc9df5961dd6fc72c402a797a8a433793f5e674513d04a`). The reproducible generation command is `.venv/bin/python -m pandion.geographic_family --raw-dir data/raw/cems --output-dir runs/geographic-family-real-v2`; it requires all four verified local products and a new or empty output directory. Development-only integration and benchmark CLI checks passed using the smoke and benchmark output paths documented in `README.md`. The full test suite passed (160 tests, 20 PyTorch-dependent skips); no reserved episodes, evaluations, or PPO training were run for this verification. The byte/hash checks passed, but the 2026-10-01 source identity audit found wrong incident labels/times and the Massarosa UTM zone; this earlier audit did not close geographic identity. Regenerate the family with the corrected catalog. No physical-validation or operational gate is closed.

The separate [2026-09-30 PPO technical verification](GEOGRAPHIC_PPO_VERIFICATION.md) exercised real development scenarios only, with training seed 42 and unchanged scenario identities. Reports identify that seed and the two-scenario pool. Exact model weights and deterministic rollout metrics survived save/load; model weights remain paired with their report and manifest because the raw checkpoint does not embed dataset identity. No real validation or reserved episodes were run. This additional execution evidence does not change the source-audit or physical-validation conclusions.

### Workspace display layers (2026-10-01)

The offline workspace reuses the existing source-audited 24-case family (four incidents) and can add the full EMSR578 pilot landscape. Only development episodes are generated; other cases show the initial mapped burned footprint and inferred fuel/water layers with no episode outcome. Displaying static reserved cartography does not execute reserved controllers or inspect their outcome metrics.

An optional terrain artifact must pass the existing pilot scenario hash, CRS, shape, orientation, timestamp, unit and validity checks. EMSR578 tactical windows sample that already aligned DEM by metric offsets; origin rounding differences up to 0.1 m are accepted, while other offsets, CRS/resolution mismatches and out-of-bounds crops fail. This legacy display-overlay path applies no DEM to EMSR590/592/600; the new derived environment family supplies all four incidents with sourced heights. The IGN/CNIG source, raw hash, unknown acquisition epoch and source footprint remain visible in display provenance. This reuse introduces no new geographic source or physical-validation claim; see [PILOT_ENVIRONMENT.md](PILOT_ENVIRONMENT.md) for the acquisition audit.

For PPO/baseline replays the DEM is explicitly a visual overlay on flat-terrain dynamics, never a change to the training dataset or controller inputs. The separate environment family now implements terrain-backed physics and observations; its development experiment is documented in [ENVIRONMENT_INTEGRATION.md](../ENVIRONMENT_INTEGRATION.md). The workspace saves scenario hashes, family/terrain/checkpoint/report hashes, UTC creation time, units and CRS inventory under ignored `runs/` paths. The supplied geographic checkpoint/report pair is caller-associated; weights have no embedded provenance, optimizer or random-state identity.


The workspace now accepts the D-71 development catalog (twenty areas) using
the pinned registrations from training commit `79d5a7b` (unpublished working
commit; `da057c3` has the same catalogue), including the fourteen
additional development areas and existing OSM refill-source registrations.
No acquisition was performed for this correction; archived family payloads and
hashes are checked as stored. Fixed validation/reserved membership is unchanged.

## Workspace checks of 2026-10-06

- Python suite: 335 tests, OK, four optional external-data skips (Python 3.12,
  existing local PyTorch/Pyretechnics environment).
- Browser regression: WebGL and compatibility map, two independent aircraft
  tracks/tanks, exact water totals, chase selection, comparison, mobile layout
  and zero runtime errors passed with Chromium 151.
- A saved D-70 recurrent image/thermal parametric two-aircraft checkpoint loaded
  through the workspace and the report-driven evaluation CLI. Both scored the
  same first development scenario at 398 ha, with identical fleet/forced-step
  configuration. This is execution parity, not new policy-quality evidence.
- Catalog inspection of the existing D-70/D-71 fold directories indexed 36
  artifacts without loading models or altering their files. Legacy associations
  remain unbound. A development-only preview and catalog are generated under
  ignored `runs/research-workspace-review/`; no training campaign or reserved
  evaluation was run.


### Fold workspace correction (2026-10-06)

The earlier preview used D-70 `EMSR583.pt`, not the six D-71 checkpoints.
`workspace --folds-dir` loads each completed selection report's same-stem `.pt`
and selects that report's held-out development cases. The training family and
held-out scenario hashes are checked after the fleet override; validation and
reserved scenarios are not run. It rejects missing weights, unmatched held-out
cases and incompatible family content. `--episodes` applies per fold. Checkpoint
name, fold and weights hash appear in the viewer and each PPO replay's metadata.
Archived reports remain marked legacy; their original association is not
retroactively certified. For D-71 use `--skip-forced`, as recorded in `run.sh`.

The D-71 registered catalog entries are carried forward from the training
commit `79d5a7b` (unpublished working commit; `da057c3` has the same catalogue) so its twenty development areas
pass source/partition checks.
This adds no new acquisitions and preserves the original package hashes.
Refill arrivals and service intervals are separate track events. Missions still
in progress at the horizon retain their actual position and water; completion
is not moved earlier to the episode boundary. The policy still chooses HOLD
when its trained action distribution prefers waiting.


Verification after correction: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m
unittest discover -s tests -v` passed 339 tests with four optional-data skips.
`PANDION_PYTHON=... node tests/viewer_browser.cjs` passed with Chromium 151;
the generated D-71 viewer also showed the correct checkpoint, two aircraft and
no page errors. All six first-case PPO areas matched the archived fold rows
(201, 74, 61, 68, 27, 215 ha); all 24 replay tracks ended within the horizon.
The first D-71 EMSR578 case executes 17 drops, compared with four in the older
D-70 preview. These are matched-input checks, not a claim of winning every case.

After integrating the current training-batching main, the complete suite passed
353 tests with four optional-data skips. The six first-case D-71 areas were
checked again and still matched; all 24 tracks remained within the horizon.
