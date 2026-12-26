# Development and use

Commands, workflows and interface notes for running Pandion. Project summary and results: [README](../README.md).

A command refuses an `--output` that is one of the files it reads, also through a link. While a training report is replaced, the `.artifact.json` file next to the weights accepts the old and the new report, so a run killed at that moment leaves a report that still loads.

Run these from the repository root. The commands down to `discrimination_family` use only Python 3 and the standard library. The rest need the [installation](GETTING_STARTED.md#2-install-the-simulator), and those that name `geographic-family-real-v2` or `geographic-multi-ignition-family-d73` also need data that is not in Git:

```sh
mkdir -p runs
python3 -m pandion examples/synthetic_aircraft.json examples/synthetic_orders.json --output runs/aircraft-replay.json
python3 -m pandion.fire examples/synthetic_fire.json --output runs/fire-replay.json
python3 -m pandion.fire_rothermel examples/fm1_fire.json --output runs/fm1-fire-replay.json
python3 -m pandion.observation runs/fm1-fire-replay.json examples/synthetic_observation_schedule.json --time-s 400 --output runs/observation-400s.json
python3 -m pandion.sensitivity --output runs/fm1-resolution.json
python3 -m pandion.sensitivity --varied --output runs/fm1-varied-resolution.json
python3 -m pandion.integrated examples/synthetic_integrated.json --policy heuristic --output runs/integrated-heuristic.json
python3 -m pandion.integrated_benchmark examples/synthetic_integrated.json --output runs/integrated-comparison.json
python3 -m pandion.scenario_family --output-dir runs/scenario-family
python3 -m pandion.challenge_family --output-dir runs/challenge-family
python3 -m pandion.discrimination_family --output-dir runs/discrimination-family
python3 -m pandion.cems_catalog list
python3 -m pandion.geographic_family --raw-dir data/raw/cems --output-dir runs/geographic-family-real-v2
# Offline fixtures must be requested explicitly and are labeled synthetic:
python3 -m pandion.geographic_family --synthetic --output-dir runs/geographic-family-synthetic
python3 -m pandion.geographic_integrated runs/geographic-family-real-v2/development/geographic-dev-emsr578-00.json --policy heuristic --output runs/geographic-family-real-v2/smoke-development-00.json
python3 -m pandion.geographic_benchmark runs/geographic-family-real-v2/development/geographic-dev-emsr578-00.json --output runs/geographic-family-real-v2/benchmark-development-00.json
# Sensitivity of reference-policy results to the CL-415 water-effect parameters (D-74, D-76, D-78); development scenarios only, the output path must not exist:
python3 -m pandion.water_sensitivity runs/geographic-multi-ignition-family-d73-20261006/development --output runs/water-sensitivity.json --scenarios 64 --seed 7 --workers 6
python3 -m pandion.geographic_ppo --smoke --scenarios-dir runs/geographic-family-real-v2
# Offline PPO checks require the synthetic family generated above and explicit mode:
python3 -m pandion.geographic_ppo --smoke --synthetic --scenarios-dir runs/geographic-family-synthetic
# Train and select a recurrent tactical PPO checkpoint before running reserved evaluation:
python3 -m pandion.ppo --select --candidates 2 --updates 40 --episodes-per-update 12 --seed 0 --recurrent --domain-randomization --action-mode tactical --output runs/ppo-tactical-v2.json --checkpoint runs/ppo-tactical-v2.pt
python3 -m pandion.evaluate_reserved --split-version v2
python3 -m pandion.viewer runs/integrated-heuristic.json --output runs/heuristic-viewer.html
python3 -m unittest discover -s tests -v
```

An optional synthetic path uses [Pyretechnics](https://github.com/pyregence/pyretechnics) and numbered standard fire-behavior fuel models. Install its pinned dependency in a virtual environment, then run:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-standard.txt
.venv/bin/python -m pandion.fire_standard examples/standard_fuel_fire.json --output runs/standard-fuel-fire.json
```

The example mixes GR1 (101), SH1 (141), and nonburnable (0) cells. It is a synthetic, no-intervention spread example with hand-assigned fuels; geographic land-cover mapping is implemented separately in `pandion.cems_catalog`. Its replay does not feed the aircraft episode. See [STANDARD_FUEL_PATH.md](STANDARD_FUEL_PATH.md) for the full contract, evidence, and next steps.

The same unit suite runs in GitHub Actions for pushes and pull requests. The `unit` job checks the standard-fuel path; `unit-rl` also installs CPU PyTorch and requires its import before running the suite. Tests that need a downloaded external source skip when the audited file is absent.

`runs/` is ignored by Git. Omit `--output` to print a result to standard output for commands that accept it. The aircraft example exercises movement, a full-water drop, return, and refill. The fire examples produce first-arrival times and grid-cell affected area without intervention. The resolution command compares the FM1 assumptions on one physical domain at several cell sizes. Scenario contracts and limitations are in [ARCHITECTURE.md](ARCHITECTURE.md) and [PHYSICAL_MODEL_V0.md](PHYSICAL_MODEL_V0.md). `pandion.viewer` bundles one or more replay files (add `--imagery DIR`, repeatable, to drape the pre-fire Sentinel-2 base image of matching grids) into the self-contained offline 3D viewer described under [Explore the geographic 3D workspace](#explore-the-geographic-3d-workspace).

The integrated example compares no intervention, a seeded valid random choice, and a deterministic downwind heuristic over the same synthetic scenario. At its 600 s horizon, the example gives 2.00 ha without intervention, 0.25 ha with the heuristic, and 1.05 ha mean over ten random-policy seeds. These figures depend on the assumed permanent one-cell water barrier and do not estimate real suppression effectiveness; see [EVALUATION_HISTORY.md](EVALUATION_HISTORY.md).

## Explore the geographic 3D workspace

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

Pre-fire Sentinel-2 base images for the planned image-based policy input (D-50) are acquired per activation grid with:

```sh
.venv/bin/python -m pandion.imagery_acquire runs/geographic-environment-family-20261001 data/raw/geographic-imagery-s2
```

It needs network access and Rasterio (`requirements-terrain.txt`); Pillow is optional and only writes north-up previews. By default, the search covers 89 to 14 days before activation. `--margin-days` sets the cutoff relative to activation, and `--window-days` sets the search duration before the cutoff. See [ENVIRONMENT_INTEGRATION.md](ENVIRONMENT_INTEGRATION.md#pre-fire-sentinel-2-base-imagery-d-50) for scene screening, compositing and limits.

Train the D-49 image policy (Sentinel-2 view plus per-cell layers and a global vector, D-52) on the same development split; `--action-mode spatial` gives one drop action per cell and `--ros` adds the Rothermel rate-of-spread channel:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pandion.geographic_ppo --smoke --seed 42 --scenarios-dir runs/geographic-environment-family-20261001 --input-mode image --imagery-dir data/raw/geographic-imagery-s2
```

On Apple silicon, `--device mps` (or `--device auto`) runs the network on the GPU, about ten times faster for image inputs (D-54). `--ppo-epochs 4 --minibatches 4 --gae-lambda 0.95 --reward-scaling --target-kl 0.02` enables the D-55 PPO settings; the defaults keep the original single-step update. For throughput (D-64) add `--skip-forced --rollout-workers 8` and use 4 px per cell imagery from `python -m pandion.imagery_acquire IMAGERY_DIR OUT_DIR --downsample 2`; one two-aircraft image update then takes about 4 s instead of 34 s. For long runs, keep macOS from throttling background work with `caffeinate -i` and save intermediate weights with `--checkpoint-every N`, for example `caffeinate -i .venv/bin/python -m pandion.geographic_ppo --select ... --device auto --checkpoint runs/x/model.pt --checkpoint-every 10`.

`python3 -m pandion.geographic_integrated SCENARIO.json --policy hold_aware_heuristic` runs the third reference policy (D-83): the downwind heuristic that skips cells whose water already holds the front and prefers fronts a drop can hold. `pandion.geographic_benchmark` and the PPO holdout and evaluation reports include it. `--policy blind_hold_aware_heuristic` is the same rule without knowing what water can hold (D-95, D-96): untreated cells first, then the dimmer bordering fire, then the downwind rank. `--policy finish_urgent_heuristic` and `--policy finish_dimmest_heuristic` drop on burning cells only and finish a started cell before a new one (D-131), and `--policy finish_limited_heuristic` also leaves for last a cell still alight after three drops (D-146); they need `water_model.burning_cells`, without which they fly the previous rule. Training with `--thermal --measured-intensity` (and without `--ros`) gives the policy the fire as a thermal image and the brightness, slope, wind and fuel at each target (D-97): no intensity, no drop numbers; `--learned-speed FILE.npz` adds the learned head speed (D-92). `--learned-hold FILE.npz` adds the learned effect of water on each target (D-98; with `--measured-intensity`). `--learned-burn FILE.npz` adds the learned burn map (D-100). `--action-skip` adds a linear path from action features to the target logit (D-101); `--resume` may add it to an earlier checkpoint. `--action-mode frontier --drop-distances 0 --action-features` lets the policy drop on any candidate cell of any front instead of four cells per front (D-104). `--scenario-weights FILE.json` draws training fires with the given weights ({scenario_id: weight}, unlisted fires 1; D-103).

With `--select`, `--selection-activations EMSR583 EMSR602_AOI04` leaves those development incidents out of training and keeps the best weights by their scenarios instead of by the validation split (D-84); they must differ from `--holdout-activation`. `--exclude-activations EMSR538 EMSR898` leaves more incidents out of training without flying them at the end; the report lists them as `excluded_activations` (D-126).

`--vine-states 4 --vine-actions 4` trains on branched advantages (D-85): at four decisions of every training episode, four actions are sampled from the policy and each is followed to the end of the episode with common random numbers, and the policy term uses those branch returns instead of Monte Carlo advantages. It needs `--gamma 1.0` (the default), image or cells inputs and `--rollout-envs 1`; `--rollout-workers N` runs the branches in N processes. Two variants of where to branch were tried and did not improve on the default ([EVALUATION_HISTORY.md](EVALUATION_HISTORY.md), 2026-11-18 and 2026-11-19): `--vine-weighting remaining` (D-88) picks the branched decisions with probability proportional to the time left in the episode, and `--vine-allocation growth` (D-89) keeps the same number of branched decisions per update but gives each episode one and the rest in proportion to how much its fire grew.

With parametric actions, `--reward-reference heuristic` trains on hectares saved relative to the heuristic in the same scenario (D-81; evaluation and selection still score final burned area), and `--action-features` lets the head see, for each drop action, the cell it would drop on, including how many stacked drops the front reaching it needs (D-82). Both are off by default, and both work with `--drop-distances` and with either collection mode.

`--rollout-envs 8 --rollout-workers 4` offers a second collection mode (D-71): up to eight independent policy decisions run together on the parent GPU, while four persistent CPU processes prepare inputs and step simulators. With `--rollout-envs 1`, the existing CPU model-copy worker mode above is retained. Defaults remain serial (`--rollout-envs 1 --rollout-workers 1`); zero workers uses local simulation. Keep `--episodes-per-update` at the intended training budget, since batching does not multiply it. This mode preserves the configured imagery, actions, recurrent memory and PPO settings and supports `--skip-forced`, augmentation, slot features and periodic best-checkpoint selection. Reports record collection settings; logs separate collection from reward-target/PPO update time. Batched sampling changes the seeded random sequence. The initial implementation measured 35% less time over five updates against `4c56a22`; that historical ratio is not a speed estimate against the newer D-64–D-68 code. See [TRAINING_PERFORMANCE.md](TRAINING_PERFORMANCE.md) for source-specific evidence, limits and an exercised command.

Open `runs/environment-workspace/index.html` in a browser, or serve the folder locally (for example `python3 -m http.server 8000 --bind 127.0.0.1 --directory runs/environment-workspace`). This workspace uses the 3D viewer in `pandion.viewer` (`python3 -m pandion.viewer REPLAY.json --output runs/viewer.html` bundles individual replays). It is one self-contained page: a Three.js map, a header with the scenario and policy selectors, a timeline, and a side panel with three figures for the selected time (burned area, active fire, water dropped). **Details** opens the rest: burned area over time for every policy, the current decision, the fleet, the decision list, a terrain profile and the episode totals. **3D map**, **Comparison**, **Conditions** and **Data and models** are separate views that keep the selected scenario and time.

The scene draws the DEM as a lit mesh on a base with side walls and a reference floor that extends beyond the modelled grid, so refill positions outside the crop remain visible; [Real surroundings](#real-surroundings) replaces that base with the actual landscape where it has been downloaded. **Layers**, closed on load, holds the display options. **Color** offers fuel, elevation, slope and, when the bundle includes D-50 imagery, **Sentinel-2 imagery** (the default): the pre-fire true-colour image of that grid with a light hillshade, for display only. Add it with `python3 -m pandion.viewer REPLAY.json --imagery runs/geographic-imagery-s2-20261002`, or with `--imagery-dir` in `pandion.workspace`. `--display-imagery-dir` (repeatable) supplies images used only for drawing and takes precedence, so the viewer can show 12.5 m pixels while the policy reads the 25 m array it was trained on. A replay receives an image only when a manifest records exactly its grid size, cell size, origin and CRS, and the array hash must match; the map shows the Copernicus attribution and **Data and models** the acquisition date, scene count and hash.

At the selected time the map shows burned cells as a scar tinted over the terrain (warm for cells reached in the last 10 minutes, ash afterwards), the active fire as a glowing line where cells still burning touch burnable cells the fire has not reached, delivered detections as dashed outlines, and drop-treated cells. The active fire is the reached cells whose recorded end of burning has not come. A replay without those times shows an estimated front instead: reached cells with at least one burnable 4-neighbour not yet reached. **State** switches between everything combined, simulator truth, only what the controller saw, or historical mapping. Learned-policy replays record the observation delivered at each decision, as the baselines do; replays built before 2026-12-22 lack it and must be rebuilt. The smoke is a visual effect and is not simulated.

The aircraft is a stylised amphibious tanker (CL-415 reference, 6,137 L tank), labelled `PN-01`, `PN-02`, that follows the recorded horizontal track, interpolated linearly between samples. A short water curtain plays after each recorded drop. Altitude and symbol size are display choices, not replay data. The camera buttons are **3D**, **Top** (orthographic, north up), **Aircraft** (follows the unit selected in the fleet panel; while it is outside the mapped area the view stays on the terrain and says so) and **Front** (centres the active front). Drag to orbit, right-drag or Shift-drag to pan, wheel to zoom, double-click to centre a point; with the map focused, arrow keys or WASD pan, +/− zoom, Home resets and Space plays. **Terrain** sets vertical exaggeration (1×, 1.5×, 2×, 3×; default 1.5×); the active factor is always shown on the map, at every window width, and the physics uses unexaggerated heights. The displayed surface interpolates cell-corner heights (Catmull-Rom) without adding physical resolution. Without WebGL, a message appears and a 2D map with pan and zoom remains available.

Every controller keeps one colour in all charts and labels. The current decision and its highlight in the list follow the selected aircraft. The cell tooltip reports coordinates, fuel, elevation and slope; the observation state does not expose simulator arrival times. Initial burned area is a cumulative footprint, not active flames.

**Conditions** follows the selected time: elevation range, UTC time, wind, temperature, relative humidity, interval rain and estimated dead-fuel moisture, plus weather already delivered to the controller. **Comparison** shows two policies of the same scenario side by side with a shared clock and camera and a table with their burned area now and at the end; shorter episodes keep their final state. **Policy** selects the primary episode and **Compare with** the reference; clicking a panel title swaps them. Scenarios with a single episode say so. **Data and models** records source, assumptions, training provenance and the display conventions above. The page is an offline replay inspector; it adds no simulation or policy capabilities. [Three.js r128, its OrbitControls and the MIT license](../pandion/viewer_assets/vendor/README.md) are embedded in it, with no runtime CDN dependency.

The default runs three baselines on the first two development cases, showing the remaining cases as static maps. `--episodes 0` produces cartography only. The 24 cases represent four incidents, not 24 independent fires: Artesa (EMSR578), Ladrillar/Las Hurdes (EMSR590), Landiras (EMSR592, France), and Massarosa (EMSR600, Italy). Validation/reserved cases never run episodes through this command. The 2026-10-01 source audit corrected the previous incident names, acquisition times and Massarosa CRS. Regenerate stale `geographic-family-real-v2` outputs; they are rejected by current provenance checks.

**The new environment family uses sourced elevations in Pyretechnics slope and public PPO terrain channels.** Artesa uses time-dependent Baldomar 2 m station wind as an explicitly uncalibrated, spatially uniform midflame proxy. Temperature/RH drive a Simard equilibrium plus 1/10/100 h moisture-lag estimate; initial/live moisture remains modeled. The dry-interval mode rejects rain instead of inventing wetting. Other incidents retain synthetic weather. Half-hour aggregates reach the controller only at interval end; source delivery latency is unknown and assumed zero. These assumptions are exploratory, not a reconstruction or physical validation. See [ENVIRONMENT_INTEGRATION.md](ENVIRONMENT_INTEGRATION.md).

To train fresh weights on this changed environment and show them alongside baselines:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pandion.geographic_ppo --train --updates 6 --episodes-per-update 1 --scenarios-dir runs/geographic-environment-family-20261001 --seed 42 --checkpoint runs/geographic-environment-ppo-20261001/model.pt --output runs/geographic-environment-ppo-20261001/train.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pandion.workspace --scenarios-dir runs/geographic-environment-family-20261001 --output-dir runs/environment-workspace-with-ppo --checkpoint runs/geographic-environment-ppo-20261001/model.pt --training-report runs/geographic-environment-ppo-20261001/train.json
```

Keep weights with their matching report. Manifest-bound development hashes must match; old flat-terrain checkpoints cannot be represented as trained on the new family. Weights do not embed report identity or optimizer state. The optional `--terrain` + `--terrain-scenario` display overlay remains for legacy flat episodes and full pilot cartography; it is unnecessary for the environment family. The full pilot is historical cartography without an episode. Training is development-only and exploratory; the number of updates does not demonstrate skill or geographic generalization.

## Initial-attack scenarios and additional development incidents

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

The service answers 403 since 2026-12-24. Without the pinned extract already on disk, `fetch-landcover --clc2018 FILE` can read the same layer from a local GeoPackage ([NEW_FIRES.md](NEW_FIRES.md#corine-from-a-local-file)), but its bytes cannot match the pinned `landcover_sha256` of these incidents, so it refuses to write them.

`python -m pandion.fold_report RUN_DIR [RUN_DIR ...] --output report.json` collects the `--holdout-activation` selection reports of a cross-validation sweep (one per fold and seed, same configuration) and prints, per held-out incident and pooled over folds, the policy and baseline means and the paired policy - heuristic difference with a 95% bootstrap interval (D-73).

Checks for the workspace and presentation adapters:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
```

The standalone browser checks use temporary deterministic fixtures and the bundled project page. They require Node, Playwright and Chromium. Install Playwright in a scratch directory and add its `node_modules` to `NODE_PATH` when running the commands below from the repository root. The project-page check defaults to Google Chrome for H.264 playback. Set `PANDION_CHROMIUM_EXECUTABLE` to use another compatible browser build.

```sh
PANDION_PYTHON=.venv/bin/python node tests/viewer_browser.cjs
PANDION_PYTHON=.venv/bin/python node tests/scene_browser.cjs
PANDION_PYTHON=.venv/bin/python node tests/landscape_browser.cjs
node tests/site_browser.cjs
```

The viewer checks cover live fire and fleet state, water release timing, aircraft loss, very short and no-drop replays, comparison across different horizons, the camera and layer controls, and a forced WebGL-disabled fallback. The page check covers video timing, keyboard and touch controls, reduced motion, missing videos and offline playback at widths from 390 to 1920 px. The 3D checks use headless SwiftShader and step the frames themselves (`tests/browser_helpers.cjs`) and wait up to two minutes for each action; on a computer with no free processor they can still run out of time. Rendering times and pixels vary across platforms. These checks establish interface behavior only.

Replay files generated before geographic replay 0.2 may lack arrival rasters and recorded resolution. Regenerate those files; the viewer rejects ambiguous dimensions. `pandion.viewer` also accepts individual synthetic and geographic replay files.

The scenario-family command writes eight fixed synthetic variants, a manifest, 96 full replays, and a per-run comparison report under ignored `runs/scenario-family/`. Four variants are marked development and four reserved. Four base configurations vary ignition, wind, and starting position; each is paired at 35 and 55 m provisional water radii. The reserved results are included in this diagnostic, so they are **not an untouched test** for a future controller selected after reading them. The heuristic returns the same affected area across all four base configurations at a given radius, suggesting these cases are too simple for a meaningful training comparison; see [EVALUATION_HISTORY.md](EVALUATION_HISTORY.md) for the numbers and limits.

The challenge-family command keeps the FM1 fire and 35 m water rule but extends each episode to 20 minutes and adds synthetic nonburnable cells and longer observation delays. It writes eight versioned scenarios and evaluates only the four development cases: 48 full replays and a report. Four separately generated scenarios were opened during a prior exploratory controller test and cannot be treated as untouched test cases. In development, the downwind heuristic burns 0.25 ha in all four cases and beats the random-policy mean in each (1.03 to 1.88 ha). This tests whether action choices matter without implying that the simulator matches a real fire.

A prior exploratory linear-controller trial did not show a convincing gain over the heuristic or seeded random baseline. Its implementation has been removed; the four challenge outcomes it opened remain documented in [EVALUATION_HISTORY.md](EVALUATION_HISTORY.md).

The discrimination-family command generates 48 synthetic scenarios under `nightjar-discrimination-family-0.1` in separate splits: 8 development, 32 validation and 8 reserved. It features multi-foci ignitions in separate quadrants, edge water refill locations, and observation delays of 60–120 s. All eight evaluated development cases exceed 4.0 ha unmitigated; the command does not check the other splits. The command evaluates only the development split (104 full replays) across four policies: `no_intervention` (10.44 ha mean), greedy `heuristic` (7.19 ha mean), `containment_heuristic` (6.28 ha mean), and `random_valid` (8.45 ha mean). The validation split has been used to choose models and the reserved one has been opened, so neither is an untouched test; see [EVALUATION_HISTORY.md](EVALUATION_HISTORY.md).

The geographic family command requires the four verified local CEMS products `emsr578_del.zip`, `emsr590_del.zip`, `emsr592_del.zip`, and `emsr600_del.zip` under `data/raw/cems/` (or `--raw-dir`). It never downloads during generation. Fetching existing catalog products is explicit, for example `.venv/bin/python -m pandion.cems_catalog fetch --activation EMSR578`; repeat for EMSR590, EMSR592, and EMSR600 before generating. Fetch verifies each registered SHA-256. Run `.venv/bin/python -m pandion.geographic_family --raw-dir data/raw/cems --output-dir runs/geographic-family-real-v2` only after all four are present; output must be new/empty. Development uses EMSR578, validation EMSR590, and reserved scenarios round-robin EMSR592/EMSR600. Use `--synthetic` only for offline fixtures; the manifest and each scenario identify `synthetic_fixture`. Rows increase north, columns east, and source rasters sample cell centers from a southwest-boundary origin; discrete DROP targets remain cell-anchor proxies, not measured physical drop centers. This base builder leaves topography flat and environmental settings modeled; use the derived environment-family workflow above to attach sourced heights and Artesa station forcing. This is not physical validation. See [DATA_AND_VALIDATION.md](DATA_AND_VALIDATION.md) for the source-coverage limitation and geographic data gate.


The catalog's `build` action reads the same cached package name as `fetch`, including hyphens in AOI-suffixed file names. It also reads the cached CORINE extract for products that require one. Activation codes are case-insensitive.

`--extra-development` accepts each development activation once. Since D-153 `all` includes EMSR678_AOI01 and EMSR812_AOI01; to repeat the D-73 family, name its 41 extra activations instead. With extra incidents, `--num-dev` is capped at 1,000 per incident. The geographic builder rejects any split count that reaches the next seed band's starting seed. Single- and multi-ignition families each allow up to 50 children per parent per split.

The same fixed scenario now has a small headless interface for exploratory controller code:

```python
import json
from pandion.training_env import IntegratedTrainingEnv

with open("examples/synthetic_integrated.json") as source:
    env = IntegratedTrainingEnv(json.load(source))
observation = env.reset(seed=42)
done = False
while not done:
    observation, reward, done, info = env.step({"type": "HOLD"})
```

`env.action_mask` lists valid orders for the current delivered observation; `step` rejects others. The reward is negative newly affected area in hectares. This interface remains an exploratory synthetic contract.

For exploratory PPO research (Stage 1), install `requirements-rl.txt` (`torch==2.14.0`) and run the development-only smoke training command:

```sh
python3 -m pandion.ppo --output runs/ppo-smoke.json --updates 1 --episodes-per-update 1
# Or with recurrent memory (LSTM), tactical macro-actions, and procedural domain randomization:
python3 -m pandion.ppo --recurrent --domain-randomization --action-mode tactical --updates 1 --episodes-per-update 1
```

The command writes no artifact unless `--output` is supplied, and never opens validation or reserved scenarios. Results are synthetic diagnostics only. To train multiple candidates on development and select one deterministically on validation, save per-case metrics, provenance, and a checkpoint with:

```sh
python3 -m pandion.ppo --select --output runs/ppo-selection.json --checkpoint runs/ppo-selection.pt --candidates 2 --updates 1 --episodes-per-update 1 --action-mode tactical
```

Selection minimizes mean validation affected area, breaking exact ties by seed and candidate index; reserved scenarios are never evaluated. Each validation case records PPO, `heuristic`, and `containment_heuristic` metrics matched by `scenario_id`, with paired PPO-minus-baseline means, counts, wins/losses, and rejected-order criteria for the selected candidate. The completed 16x8 five-seed run selected a validation mean of 8.625 ha, a 0.53125 ha reduction versus the heuristic.

To evaluate a selected checkpoint strictly once against all eight reserved scenarios and baselines under the predeclared protocol:

```sh
python3 -m pandion.evaluate_reserved --checkpoint runs/ppo-matched-5seeds-16x8.pt --output runs/reserved-evaluation/report.json
```

On the held-out reserved split, the selected policy achieved zero rejected orders and improved over valid random choice (`6.719 ha` vs `7.013 ha`, 6 wins), but failed to surpass transparent heuristics (`6.531 ha` greedy, `6.281 ha` containment); see [EVALUATION_HISTORY.md](EVALUATION_HISTORY.md). The `pandion.model` module provides observation tensorization (10 spatial raster channels including public normalized elevation, slope magnitude, and forward physical spread risk heatmap, plus 10 vector features), discrete action mapping (spatial $2 + H \times W$ or 9 tactical macro-actions), and a hybrid CNN+MLP `SpatialActorCritic` with invalid-action masking and optional recurrent memory (`recurrent=True`):

```python
from pandion.model import ActionMapper, ObservationTensorizer, SpatialActorCritic

mapper = env.action_mapper()
tensorizer = env.observation_tensorizer()
model = SpatialActorCritic(grid_rows=11, grid_cols=11, recurrent=True)

# Step using discrete action indices with action masking and recurrent memory
observation = env.reset(seed=42)  # the loop above finished the episode
state = None
action_idx, state = model.select_action(observation, tensorizer, mapper, deterministic=True, state=state)
observation, reward, done, info = env.step_discrete(action_idx)
```

For real-world geographic decision research with Copernicus CEMS scenarios:

Geographic PPO requires complete manifest membership with no duplicate scenario IDs across files. Real source metadata must match a single registered catalog product, including its stage, checksum, code, filename, and acquisition time. Smoke reports identify the development training pool of at most two scenarios.

```sh
# Requires the verified real family generated above:
.venv/bin/python -m pip install -r requirements-standard.txt -r requirements-rl.txt
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pandion.geographic_ppo --smoke --seed 42 --scenarios-dir runs/geographic-family-real-v2 --checkpoint runs/geographic-ppo-verification/smoke.pt --output runs/geographic-ppo-verification/smoke.json
```

`--seed` defaults to 42 and is recorded in training reports. `--smoke --checkpoint` saves model weights; `--resume` requires an existing weights file and creates a fresh optimizer. It does not restore optimizer or random-generator state. The [geographic PPO verification](GEOGRAPHIC_PPO_VERIFICATION.md) records the development-only smoke, checkpoint checks, and reproducibility limits.

For an interruptible training run, add `--state PATH --continue-state` to the training command. It starts fresh if the state file is missing and otherwise resumes after the last saved update, using the original total `--updates`. The trainer saves atomically before the first update, after each update by default, and at the end of each candidate. Set `--state-every N` to save less often between those points.

Reuse the same training options, input files, code and numeric runtime. The state includes the optimizer, random generators and selection history. Reports record the candidate index (starting at 0) and update of each recorded continuation. Bit-for-bit continuation is tested on CPU. Accelerator execution can be nondeterministic; one short check on Apple's GPU (three updates with the D-107 options, stopped after the first) gave the same weights as the run in one go. `experiments/headline-d107/train.sh` accepts the file in `STATE`.

The [corrected training launcher](../experiments/corrected-family/README.md#inputs-for-training) sets the state file and requires an explicit update count. With `--select` and explicit `--selection-activations`, `--selection-reference` runs `finish_limited_heuristic` on those same scenarios and records its results in the selection report.

A mismatch is refused with a list of what differs. An existing state is never overwritten without `--continue-state`. With `--state`, a non-finite loss or gradient, a full disk, a dead rollout worker or exhausted memory stops the run with a message and leaves the last complete state in place. For the D-107 network the state takes 4.3 MB and about 10 ms per save on CPU.

With a fleet, `--team separate` gives each aircraft a network of its own instead of one that flies them all, and `--blind-team` takes the other aircraft out of the inputs: every input has the value of a flight without others. Both need `--fleet-size` of two or more, image or cells inputs and parametric or frontier actions. In a recurrent team each network has its own memory, which advances only when its aircraft decides. `--blind-team` with a single network also needs `--feedforward`, because one shared memory would still know what the other aircraft did. The simulator goes on refusing a drop that overlaps the one another aircraft is flying to, for every controller: that is a rule of the airspace, and a blind network meets it as orders it cannot choose. Water already dropped stays on the map. Reports record both options, and a policy loaded from its report flies with them. [experiments/teams](../experiments/teams/README.md) compares the three configurations with one recipe.

The observation example reads the FM1 replay and a synthetic schedule of capture and delivery times. It exposes only delivered, covered cells. It is an information-flow test, not a real satellite sensor model.

An independent-data source audit is also available:

```sh
python3 -m pandion.emsr578 fetch
python3 -m pandion.emsr578 report --output runs/emsr578-aoi01.json
```

The audited Copernicus polygons are not a validation of FM1; see [VALIDATION_EMSR578.md](VALIDATION_EMSR578.md). Downloads remain in ignored `data/raw/`.

The independent grass-rate diagnostic requires `curl` and retrieves two small tables from the versioned CSIRO Annaburroo collection:

```sh
python3 -m pandion.annaburroo --output runs/annaburroo-source.json
python3 -m pandion.annaburroo_compare --output runs/annaburroo-fm1-diagnostic.json
```

The downloader checks each requested byte range, ZIP CRC-32 and both audited table SHA-256 digests before saving the tables. Its 120 eligible plots yield 0.5264 m/s mean absolute error for unchanged FM1; scope and exclusions are in [VALIDATION_ANNABURROO.md](VALIDATION_ANNABURROO.md). This does not close the training gate.


To inspect completed leave-one-incident-out folds with their own checkpoints,
use `--folds-dir` instead of a single `--checkpoint`. This selects held-out
cases from the development family and shows the fold/checkpoint in the viewer:

```sh
python3 -m pandion.workspace --scenarios-dir runs/geographic-multi-ignition-family-d71-20261006 --folds-dir runs/geographic-holdout-folds-d71-20261006 --output-dir runs/workspace-d71 --episodes 1 --skip-forced
```

`--scenario ID` (repeatable) replays exactly those held-out cases instead of the first ones. It also works with `--checkpoint`, where a case the policy trained on or was selected with is rejected.

In the replay, **Map key** explains the colors and switches layers. **Jump to drop** pauses at a recorded release for the selected policy and selects the aircraft that dropped the water. The aircraft panel shows the latest issued order, the flight phase, and the last drop. The target and the reported fire cells give context for the order. Replays do not give a reason for choosing a particular target.

**First spread** is the first recorded arrival in a new cell after time zero. **Comparison** states the final area difference when both runs end at the same time and both totals are available. With the 3D map focused, use the arrows to pan and Shift + arrows to orbit. System reduced motion turns off animated effects and camera easing.

### Real surroundings

By default the map is a cut-out of the scenario grid. `pandion.landscape` downloads the ground around one grid from the Spanish IGN (Spain only): the PNOA orthophoto at about 1.5 m and 5 m terrain for the grid plus 1 km on each side, and 6 m and 25 m versions for the surrounding 24 km. About 25 MB, kept outside Git:

```sh
python3 -m pandion.landscape runs/geographic-multi-ignition-family-d73-20261006/development/geographic-dev-emsr837_aoi07-06-mf00.json --output data/raw/ign-context-plasencia-20261222 --name plasencia --photo-note "The black ground in the north-east is an older burn already visible in it."
python3 -m pandion.viewer REPLAY.json --landscape data/raw/ign-context-plasencia-20261222
```

The heights always come in UTM zone 30, the only one the service offers; for fires in zones 29 and 31 they are read at the exact position of each point. An area with sea or another country inside it can have gaps, and is then rejected. Each file is checked before it is kept, so after a service error the same command can simply be run again; valid files are not downloaded twice. Use a new folder for each place: a folder that belongs to another grid, name or coordinate system is refused.

If Python reports a certificate error on macOS, use the certificates that macOS itself trusts (`/etc/ssl/cert.pem` lacks the one of the terrain service):

```sh
security find-certificate -a -p /System/Library/Keychains/SystemRootCertificates.keychain > runs/macos-roots.pem
export SSL_CERT_FILE=runs/macos-roots.pem
```

Repeat `--landscape` to put several places in one page. Replays on exactly that grid are then drawn inside the real landscape, at true scale, with daylight, haze, trees, flames and smoke. This adds about 11 MB to the page per place. Check the flight dates printed by the command: a photograph taken after the fire already shows the burn.

The landscape is for display only. The simulator keeps its 100 m cells and its own elevations, and the fire cannot leave the dashed **Simulated area**. The recorded cells decide where the fire is; the smooth outline, flames, smoke and trees are illustrative. For the five published Plasencia episodes, sampled every five minutes, the drawn outline covers within 4 % of the recorded area from 16 ha upwards, and about 1 ha more than recorded when the fire is 5 to 10 ha. **Exact cells** in **Map key** draws the simulated cells, and every figure on the page comes from them.

### Rebuilding the project page

`site/` shows one held-out scenario of the main configuration (D-107), first seed (42):

```sh
python3 -m pandion.workspace --scenarios-dir runs/geographic-multi-ignition-family-d73-20261006 --checkpoint runs/geographic-free-water-20261126/v1.pt --training-report runs/geographic-free-water-20261126/v1.json --output-dir runs/workspace-site --imagery-dir runs/geographic-imagery-s2-d73-px4-20261006 --display-imagery-dir runs/geographic-imagery-s2-d73-new-20261006 --scenario geographic-dev-emsr837_aoi07-06-mf00
python3 site/extract_episode.py runs/workspace-site/index.html data/raw/ign-context-plasencia-20261222
node site/render_media.cjs
node site/render_readme.cjs
```

The extractor requires an HTML file with an embedded replay bundle.

The run is inference only. It must give 141 ha for the policy, 152 ha for the fair rule (`blind_hold_aware_heuristic`, same observation without the learned maps) and 336 ha without aircraft. On this fire seed 44 also gives 141 ha and seed 43 gives 152 ha, a tie with the rule; the page says so.

The rules fly with the fleet and the water model of the policy they are compared with.

`render_media.cjs` records the page's videos and posters (`site/media/`, about 7 MB) from `site/viewer.html`. It needs Playwright, ffmpeg and a computer with a graphics card; `--still SECONDS` writes one picture to check a camera. Each video position stands for one episode time, so the hectares on the page are counted from the recorded cells at the frame shown. If a clip's times change, change them in `site/landing.js` too; `tests/site_browser.cjs` compares both. `render_readme.cjs` then records the README animation from the finished page, and its viewer picture (`docs/assets/viewer-3d.jpg`). The page's replay is copied from the viewer, not recomputed. To see the page, run `python3 -m http.server 8000 --bind 127.0.0.1 --directory site` and open `http://127.0.0.1:8000/`.

### Notes on fold workspaces

`--episodes` is per fold. D-71's archived reports omitted `skip_forced`; the
explicit flag reproduces their recorded launch configuration. Existing output
directories are never overwritten. Water sources can lie outside the tactical
map; aircraft remain at the source when the policy issues HOLD after refilling.
Refill tracks distinguish arrival from service, and unfinished missions at the
episode horizon do not teleport or complete a refill.

## Headline evaluation

`python -m pandion.headline_eval evaluate --report REPORT.json --scenarios-dir FAMILY --imagery-dir IMAGERY --checkpoint LABEL=PATH [...] --output EVAL.json` scores checkpoints deterministically against `heuristic`, `hold_aware_heuristic` and `no_intervention` on the report's held-out activation and on a seeded development sample (`--sample 120 --sample-seed 0`), with paired 95 % bootstrap intervals. `python -m pandion.headline_eval summarize --evaluation EVAL.json --policy NAME=L1,L2,L3 [--pair A B] --output SUMMARY.json` averages seeds per scenario before the bootstrap.

Options for `evaluate`: `--reference NAME=POLICY[:burning_only]` flies one more rule (repeatable), `--validation-activation ACTIVATION ...` adds validation incidents to the held-out set, and `--learned-dir DIR` looks for the learned maps named in the report in another folder. Options for `summarize`: `--reference NAME` chooses the rules to compare with (repeatable), `--blocks` adds intervals that resample whole mapped areas, and `--seed-intervals`, with `--blocks`, adds others that resample the training seeds as well. `--few-blocks`, also with `--blocks`, adds a t interval and an exact sign-flip test, which suit about ten areas better than the bootstrap.

`python -m pandion.reserved_test` rehearses, opens (once) and scores the reserved test: see [RESERVED_TEST.md](RESERVED_TEST.md#commands).

`python -m pandion.fleet_metrics --report REPORT.json --learned-dir DIR --scenarios-dir FAMILY --imagery-dir IMAGERY [--checkpoint LABEL=PATH ...] [--reference NAME=POLICY[:burning_only] ...] --output FLEET.json` flies the development scenarios and measures what each aircraft does ([definitions](EVALUATION.md#per-aircraft-activity)). It only accepts the development split. `--exclude-activations ID ...` leaves whole incidents out, `--limit N` takes an evenly spaced sample, and `--workers N` flies in parallel. `--variant NAME` changes the fleet for networks and rules alike (`pandion.fleet_variants`): both aircraft start at the base (`both_from_base`) or at the water (`both_from_water`), fly at 75 % or 125 % of the speed (`slow`, `fast`), take twice as long to refill (`slow_refill`), or the second one is lost at the start, after 10 or after 30 minutes (`lose_second_at_start`, `lose_second_10min`, `lose_second_30min`). It also accepts the stress tests of `pandion.stress_variants` (D-130): drops that fail (`drops_fail_10`, `drops_fail_20`, `drops_fail_30`), stronger wind (`wind_x1.25`, `wind_x1.5`) and drier dead fuel (`dry_x0.75`, `dry_x0.5`).

An aircraft that is lost during a mission finishes it first. The fleet metrics count its time as mission time up to the end of that mission and as lost time from then on.

Compare the frozen rules with recorded network flights using this command. It flies the unseen fires and prints the tables. For the other fires it reads `direct`, `finish_urgent_heuristic` and `finish_dimmest_heuristic`, flown before into the same `FOLDER` with `experiments.rules.fly` for `design`, `confirmation` and `selection`. `RUNS` holds the recorded flights of the networks, which are not published yet.

```sh
python -m experiments.rules.against_networks --runs RUNS --out FOLDER
```

The next command flies `finish_limited_heuristic` (D-146) once on the selection and unseen fires; it needs `CRITERION.md` in `FOLDER`. With `training` in place of `test` it checks the rule against the variant it comes from, and with `report` it prints the tables again.

```sh
python -m experiments.rules.limited test --runs RUNS --out FOLDER
```

Each rule file must contain the expected scenarios once each, with matching order across rules. The unseen cache must match the recorded unseen scenario IDs. Fresh unseen flights are checked before writing the cache atomically. The intervals use 10,000 bootstrap draws, resampling mapped areas for the unseen set and activations for the development sets.

`python -m experiments.joint-decision.summarize FLIGHTS.json [--reference NAME=ROWS.json:FIELD ...]` compares teams flown on the same scenarios. It reports the mean of the three solo networks when all three flew, compares a turned network with its solo flight when both are available, and uses any supplied references. A file with no available comparison produces an error.

`experiments/headline-d107/evaluate.sh` rebuilds the flights and areas of the main configuration, and `experiments/headline-d85/evaluate.sh` the earlier D-85 table ([REPRODUCING.md](REPRODUCING.md) says which README figures need another command).
