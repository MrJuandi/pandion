# The synthetic simulators

**Historical record.** These are the invented scenarios of September 2026, before real maps: a one-aircraft kinematics example, two small fire solvers, delayed reports and the episode that joins them. The code still runs and its tests still pass. No result in the README uses it. It describes that moment and not the current configuration; for that, see [ARCHITECTURE](../ARCHITECTURE.md).

Texts moved here on 2026-12-26 from ARCHITECTURE, USAGE and DATA_AND_VALIDATION. "Current", "new" and "open" mean at the time of writing. Results are in [EVALUATION_HISTORY.md](../EVALUATION_HISTORY.md).

## Commands

Only Python 3 and the standard library, except `fire_standard` (the [installation](../GETTING_STARTED.md#2-install-the-simulator)) and `ppo` (PyTorch):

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
python3 -m pandion.fire_standard examples/standard_fuel_fire.json --output runs/standard-fuel-fire.json
# Train and select a recurrent tactical PPO checkpoint before running reserved evaluation:
python3 -m pandion.ppo --select --candidates 2 --updates 40 --episodes-per-update 12 --seed 0 --recurrent --domain-randomization --action-mode tactical --output runs/ppo-tactical-v2.json --checkpoint runs/ppo-tactical-v2.pt
python3 -m pandion.evaluate_reserved --split-version v2
python3 -m pandion.viewer runs/integrated-heuristic.json --output runs/heuristic-viewer.html
```

The example mixes GR1 (101), SH1 (141), and nonburnable (0) cells. It is a synthetic, no-intervention spread example with hand-assigned fuels; geographic land-cover mapping is implemented separately in `pandion.cems_catalog`. Its replay does not feed the aircraft episode. See [STANDARD_FUEL_PATH.md](STANDARD_FUEL_PATH.md) for the full contract, evidence, and next steps.

The integrated example compares no intervention, a seeded valid random choice, and a deterministic downwind heuristic over the same synthetic scenario. At its 600 s horizon, the example gives 2.00 ha without intervention, 0.25 ha with the heuristic, and 1.05 ha mean over ten random-policy seeds. These figures depend on the assumed permanent one-cell water barrier and do not estimate real suppression effectiveness; see [EVALUATION_HISTORY.md](../EVALUATION_HISTORY.md).

The scenario-family command writes eight fixed synthetic variants, a manifest, 96 full replays, and a per-run comparison report under ignored `runs/scenario-family/`. Four variants are marked development and four reserved. Four base configurations vary ignition, wind, and starting position; each is paired at 35 and 55 m provisional water radii. The reserved results are included in this diagnostic, so they are **not an untouched test** for a future controller selected after reading them. The heuristic returns the same affected area across all four base configurations at a given radius, suggesting these cases are too simple for a meaningful training comparison; see [EVALUATION_HISTORY.md](../EVALUATION_HISTORY.md) for the numbers and limits.

The challenge-family command keeps the FM1 fire and 35 m water rule but extends each episode to 20 minutes and adds synthetic nonburnable cells and longer observation delays. It writes eight versioned scenarios and evaluates only the four development cases: 48 full replays and a report. Four separately generated scenarios were opened during a prior exploratory controller test and cannot be treated as untouched test cases. In development, the downwind heuristic burns 0.25 ha in all four cases and beats the random-policy mean in each (1.03 to 1.88 ha). This tests whether action choices matter without implying that the simulator matches a real fire.

A prior exploratory linear-controller trial did not show a convincing gain over the heuristic or seeded random baseline. Its implementation has been removed; the four challenge outcomes it opened remain documented in [EVALUATION_HISTORY.md](../EVALUATION_HISTORY.md).

The discrimination-family command generates 48 synthetic scenarios under `nightjar-discrimination-family-0.1` in separate splits: 8 development, 32 validation and 8 reserved. It features multi-foci ignitions in separate quadrants, edge water refill locations, and observation delays of 60–120 s. All eight evaluated development cases exceed 4.0 ha unmitigated; the command does not check the other splits. The command evaluates only the development split (104 full replays) across four policies: `no_intervention` (10.44 ha mean), greedy `heuristic` (7.19 ha mean), `containment_heuristic` (6.28 ha mean), and `random_valid` (8.45 ha mean). The validation split has been used to choose models and the reserved one has been opened, so neither is an untouched test; see [EVALUATION_HISTORY.md](../EVALUATION_HISTORY.md).

## Contracts

### Implemented synthetic aircraft contract (`schema_version: "0.1"`)

`python3 -m pandion SCENARIO.json ORDERS.json [--output REPLAY.json]` runs one headless episode. The scenario requires `scenario_id`, integer `seed`, `provenance: "synthetic"`, `crs: "LOCAL_METERS"`, `horizon_s`, `decision_interval_s`, one `water_source_m: [x_m, y_m]`, and `aircraft` with `initial_position_m`, `initial_water_l`, `loaded_ground_speed_m_s`, `empty_ground_speed_m_s`, and `refill_time_s`. All durations and speeds are positive; positions are finite; initial water is between 0 and 6,137 L. See the executable example in `examples/`.

`ORDERS.json` is a list indexed by decision interval. Each item is `{"type":"HOLD"}`, `{"type":"DROP","target_m":[x,y]}`, or `{"type":"RETURN_TO_REFILL"}`. Missing entries mean `HOLD`. A busy aircraft rejects new missions; `HOLD` lets an existing mission continue. `DROP` travels to the target and releases the entire current load on arrival. `RETURN_TO_REFILL` travels to the one declared source and fills to capacity after the declared service time. Movement is straight line at the scenario's **synthetic ground-speed proxies**; wind, acceleration, approach, airspace, waterbody suitability, partial drops, fuel, and fire are absent. A drop has no effect on any fire state.

The replay contains decision-time observations (time, aircraft state, water-source coordinates), submitted orders, rejection reasons, timed execution events, final aircraft state, and flight time/water/rejection counts. It includes `replay_schema_version`, scenario ID and SHA-256 of the input JSON, seed, CRS, provenance, and units. There is no latent fire state in this component. The seed is recorded for the future stochastic environment; this executor makes no random draw. The aircraft state is considered directly observable in this synthetic slice; future sensor restrictions must be specified explicitly.

### Implemented unmitigated synthetic fire (`schema_version: "fire-synthetic-0.1"`)

`python3 -m pandion.fire SCENARIO.json [--output REPLAY.json]` computes the first time fire reaches each cell centre on a local metre grid. Inputs are scenario ID, integer seed, synthetic provenance, local CRS, positive row/column counts, `cell_size_m`, `horizon_s`, nonnegative `base_ros_m_s` and finite `elevation_m` grids, `wind_to_m_s: [east, north]`, nonnegative `wind_coefficient_s_m` and `slope_coefficient`, and at least one burnable ignition cell `[row, col]`. Row numbers increase northward and column numbers eastward. A zero base rate is an impassable cell. The replay records arrival seconds (`null` for unreachable cells), affected area in hectares, and the scenario hash.

For each directed horizontal, vertical, or diagonal edge, let `d` be centre-to-centre distance, `u` its unit direction, and `s` signed elevation rise divided by `d`. The synthetic directional multiplier is `exp(k_w * dot(wind_to_m_s, u) + k_s * s)`. Travel time is `d/(2*R_source*multiplier) + d/(2*R_target*multiplier)`. A diagonal cannot pass between blocked orthogonal neighbours. A shortest-path calculation gives first arrival. The exponent is limited to `[-20, 20]` to reject extreme synthetic inputs. An ignition starts at its cell centre at time zero. A cell counts as affected when its centre arrival is at or before the horizon; each counted cell contributes its full area. There is no combustion duration, fuel consumption, reignition, spotting, crown fire, physical time step, or aircraft interaction. The displayed area is grid dependent and is **not** a validated burned-area estimate.

### FM1 Rothermel/Albini calculation (`schema_version: "rothermel-fm1-0.1"`)

`python3 -m pandion.fire_rothermel SCENARIO.json [--output REPLAY.json]` uses a local-metre grid and arrival-time solver. The scenario requires ID, integer seed, synthetic provenance, local CRS, positive rows/columns, cell size and horizon, `fuel_model` (`FM1` or `NONE` per cell), `dead_fuel_moisture_fraction` in `[0,1]`, `elevation_m`, `midflame_wind_to_m_s: [east,north]`, and ignition cells. FM1 cells at or above 0.12 dead-fuel moisture do not spread; `NONE` blocks travel. The replay records first arrivals, area counted by reached cell centres, units, provenance, seed, and scenario hash. Example: `examples/fm1_fire.json`.

The local FM1 calculation implements the **one-size dead-fuel** equations in Andrews (2018), table 3, with the published FM1 parameters. Wind and slope factors form a head-spread vector; the section 6 ellipse yields rate in the edge direction. Each edge uses half its length at the source and destination rates. A shortest-path solver produces first arrivals. This edge coupling and the 8-neighbour discretization are Pandion numerical choices. Elevation gradients use centered differences in the interior and one-sided differences at boundaries. Input wind is already at **midflame height**; no 10 m or 20 ft wind conversion is implied. There is no wind-speed cap, spotting, crown fire, fuel consumption, weather change, fire-atmosphere feedback, or suppression. This is a narrow published equation implementation, not a validated incident model.

`python3 -m pandion.sensitivity [--output RESULT.json]` holds a 1,000 m centre-to-centre domain, flat uniform FM1, 6% dead moisture, 2 m/s eastward midflame wind, one central ignition, and a 600 s horizon fixed while testing 100, 50, 25, 10, and 5 m cells. It reports affected area and successive percent changes. This tests one homogeneous configuration only; it does not certify a grid size for other fuels or topography.

`python3 -m pandion.sensitivity --varied` repeats 25, 10, and 5 m comparisons for seven uniform moisture, wind, and slope cases. It reports each scenario input hash and the coarse-to-fine area difference. This probes the FM1 numerical grid choice; it does not provide a time-varying spread model or incident calibration.

### Standard fuel-model calculation (`schema_version: "standard-fuel-0.1"`)

`.venv/bin/python -m pandion.fire_standard SCENARIO.json [--output REPLAY.json]` requires the optional pinned Pyretechnics dependency. Its synthetic, local-metre scenario has ID, integer seed, positive grid dimensions/cell size/horizon, numeric `fuel_model` cells (0 or supported standard model number), finite `elevation_m`, six fixed moisture fractions under `fuel_moisture_fraction` (`dead_1h`, `dead_10h`, `dead_100h`, `dead_herbaceous`, `live_herbaceous`, `live_woody`), fixed `midflame_wind_to_m_s: [east,north]`, and burnable ignition cells. Moisture fractions are constrained to `[0,3]`. The replay has first arrivals, whole-cell affected area, units, ID, seed, scenario hash, and dependency version. The Pyretechnics local directional rates feed Pandion's eight-neighbour half-edge shortest-arrival solver. The input grid is a fuel-model map, not a vegetation classification or a geographic loader. The standard-fuel fire path is separate from the aircraft/observation integration. Example: `examples/standard_fuel_fire.json`. The full scope and next evidence steps are in [STANDARD_FUEL_PATH.md](STANDARD_FUEL_PATH.md).

### Synthetic observation timing (`synthetic-fire-observation-0.1`)

`python3 -m pandion.observation FIRE_REPLAY.json SCHEDULE.json --time-s T [--output VIEW.json]` consumes a precomputed true arrival-time map. Each scheduled report has `source_id`, `observed_at_s`, `available_at_s`, and explicit `coverage_cells`. Capture records whether fire had reached each covered cell at `observed_at_s`. A decision at `T` sees only reports with `available_at_s <= T`; each cell uses the latest delivered capture and carries its source, capture time, and age. Uncovered cells are `null`, not assumed unburned. An observation at a later capture time cannot leak through an earlier delivery. Tests change hidden cells and future arrivals without changing the current view.

This component deliberately uses exact synthetic fire presence in covered cells and a user-provided schedule. Real sensor false detections, omissions, cloud/smoke masks, geolocation uncertainty, and latency distributions are still unimplemented. The integrated episode uses the same capture/delivery functions; the standalone CLI still creates one view.

### Integrated synthetic episode (`integrated-synthetic-0.1`)

`python3 -m pandion.integrated examples/synthetic_integrated.json --policy heuristic [--output REPLAY.json]` combines the versioned FM1 and aircraft scenarios with equal ID, seed, CRS, and horizon. `observation_schedule` entries use the existing capture/delivery times and either explicit `coverage_cells` or `coverage: "all"`; the latter expands to every grid cell. The example grid has 50 m cells, a 600 s horizon, 60 s decisions, an initial full 6,137 L load, and a full-coverage survey captured every 60 s (30 s delivery delay except the initial survey). The reference aircraft's speeds and refill time remain synthetic. Policy choices are `no_intervention`, `random_valid`, `heuristic`, and `containment_heuristic`; random draws use an explicit policy seed. Each decision observation includes the static water-source position so the containment policy can estimate refill transit from the same information available to every controller.

The fire solver processes ignition and neighbor arrivals in time order. At each decision, the policy receives only delivered fire reports, the static fuel map, public elevation grid, wind, its aircraft state, and cells covered by its own previous drops. A candidate is an observed-unburned FM1 cell orthogonally adjacent to an observed burning cell, excluding known treated cells. Busy aircraft hold; empty idle aircraft return to refill. The random policy samples uniformly from the same candidates; the heuristic prefers the largest source-to-target downwind projection, then shortest aircraft distance and coordinate order. A drop travels and consumes its full load through the existing executor. At arrival it creates a **permanent barrier** in not-yet-burning FM1 cells whose centres fall within `water_effect.radius_m` of the target; cells already reached remain reached. The example radius is 35 m, so a centre-targeted drop affects one 50 m cell. This is an explicitly unsourced software-test hypothesis, not a water deposition or fire-suppression law. Fire arrivals at the same timestamp are processed before a drop; a survey capture at that timestamp precedes the drop. The barrier has no decay, dose dependence, canopy interaction, or extinguishing action on burning cells.

The replay stores observations, candidate sets, orders, accepted flags, drop times and newly blocked cells, arrival times through the horizon, area, water and flight metrics, seed, units, and scenario hash. `python3 -m pandion.integrated_benchmark examples/synthetic_integrated.json` runs all three baselines on the same inputs with ten fixed random-policy seeds and writes per-run area, difference from no intervention, drops, water, and flight time. This remains a diagnostic comparison.

### Exploratory step interface

`IntegratedTrainingEnv(scenario).reset(seed=None)` returns the first delivered observation. A supplied seed must match the scenario seed. `env.action_mask` lists valid order objects for that observation. `step(action)` accepts `HOLD`, `RETURN_TO_REFILL`, or `DROP` at a current candidate-cell centre, and returns `(next_observation, reward, terminated, info)`; `info["action_mask"]` describes the next decision. Invalid orders raise an error rather than silently becoming a different action. Each step advances one decision interval, and a terminal step reaches the scenario horizon. The returned terminal observation is the last decision observation; `info["time_s"]` gives the actual terminal time. A defensive copy of the full replay is available from `env.replay` only after termination. The implementation replays the stored action prefix deterministically on each transition; this prioritizes a transparent first contract over runtime efficiency.

The step reward is `-(A_t - A_{t-1})` hectares, with `A` the simulator's cumulative cell-count affected area at adjacent decision boundaries. Its sum is minus final area apart from area already reached at reset; it has no water-use or flight-time coefficient. True affected area is used only for reward and evaluation after the transition, never for action generation, and is absent from the returned observation and action mask. The interface is for a frozen synthetic experiment; the 35 m permanent barrier, fixed weather, exact covered-cell detections, and one scenario remain provisional.

`IntegratedTrainingEnv` provides `env.action_mapper()`, `env.observation_tensorizer()`, and `env.step_discrete(action_index)` from `pandion.model`. The exploratory `pandion.ppo` path collects rollouts from this interface, tensorizes only delivered observations, applies the environment's boolean action mask to `SpatialActorCritic`, and updates it with a small clipped PPO objective. Evaluation uses deterministic masked actions and reports simulator outcomes separately from reward. The discrete action space maps index 0 to `HOLD`, index 1 to `RETURN_TO_REFILL`, and indices $2 + r \cdot W + c$ to `DROP` at cell $(r, c)$. `ObservationTensorizer` extracts nine spatial raster channels and ten vector features strictly from delivered observations with zero latent leakage, and `SpatialActorCritic` provides a PyTorch Actor-Critic module with invalid-action masking. The two topographic channels are public normalized elevation and finite-difference slope magnitude clamped to [0, 1].

`python3 -m pandion.scenario_family --output-dir runs/scenario-family` makes eight fixed variants from the committed integrated example. It retains the same 11×11 grid, 50 m cells, 600 s horizon, 60 s decisions, FM1 fuel, and observation schedule. Four base configurations vary ignition, constant wind direction, and initial aircraft position; each is paired across barrier radii of 35 and 55 m. Each scenario and component file carries its schema version, synthetic provenance, seed, local-metre CRS, units, and a declared synthetic UTC time origin; each replay carries those metadata and the scenario hash. The family runner writes a manifest before policy execution, then 96 complete policy replays and a descriptive report. Development and reserved labels do not imply independent incidents.

`python3 -m pandion.challenge_family --output-dir runs/challenge-family` uses the same integrated solver, action contract, FM1 fuel model, and 35 m provisional water radius. It generates an 11×11 grid with seeded `NONE` cells, a seeded ignition and wind vector, a 1,200 s horizon, and full-grid synthetic surveys captured every 60 s with 30, 90, or 150 s delivery delay after the initial report. Four development indices were chosen after exploratory baseline inspection; four initially reserved indices use a separate seed stream. This command writes all eight scenario files and their hashes, but runs baselines only on development. It emits 48 full development replays (one no-intervention, one heuristic, ten seeded random choices per case). A prior exploratory controller trial opened the four initially reserved outcomes; they cannot be reused as untouched tests. The scenario files and replay carry synthetic provenance, schema, local CRS, units, seed, and a declared synthetic UTC origin.

### First networks

Raster channels are numerical geospatial data, not an RGB screenshot. `pandion.model.ObservationTensorizer` formats ten explicit raster channels (burnable fuel, fire detected, unburned observed, unobserved mask, known treated, candidate perimeter, observation age, normalized public elevation, finite-difference slope magnitude, and physical spread risk heatmap) and ten non-spatial vector features (normalized aircraft position, water fraction, idle/busy state, water source position, reported wind, and decision time). A 3-layer CNN processes spatial inputs, a 2-layer MLP processes non-spatial features, and their fusion feeds an Actor-Critic architecture (`SpatialActorCritic`) with invalid-action masking over $2 + H \times W$ discrete actions (in spatial mode) or 9 macro-actions (in tactical mode).

To address delayed observation amnesia (where 60–120s reporting latency blinds the controller to recent spread and suppression status), `SpatialActorCritic` supports an optional recurrent LSTM memory core (`recurrent=True`). When enabled, an `nn.LSTMCell` updates a hidden state $(h_t, c_t)$ across decision steps, propagating temporal intent and latent spread estimates without leaking ground-truth simulator state. With several aircraft one network and one memory serve them all by default; `--team separate` (D-137) keeps a network and a memory per aircraft, each advancing only when its aircraft decides, and `--blind-team` removes the other aircraft from the inputs. During training, `ppo_update` evaluates trajectory sequences with Backpropagation Through Time (BPTT). Furthermore, `generate_domain_randomized_scenario` provides procedural domain randomization across ignitions, winds, fuel discontinuities, and report delays to eliminate geometric overfitting.

The action mapper supports two complementary granularities:
1. `spatial`: $2 + H \times W$ actions (`HOLD`, `RETURN_TO_REFILL`, and coordinate drops at $(r, c)$), where the policy directly predicts grid coordinates.
2. `tactical`: 9 structured macro-actions (`HOLD`, `RETURN_TO_REFILL`, `ATTACK_HEAD_NEAREST`, `ATTACK_HEAD_LARGEST`, `ATTACK_CONTAINMENT_NEAREST`, `ATTACK_FLANK_LEFT`, `ATTACK_FLANK_RIGHT`, `ATTACK_REAR`, `ATTACK_CLOSEST`). The tactical executor groups observed burning cells using connected components and scores candidate perimeter cells via vector projections against the observed wind ($\Delta \vec{p} \cdot \vec{w}$ for head/rear, $\vec{w} \times \Delta \vec{p}$ for flanks) or downstream fuel corridors and multi-burning bottlenecks (`ATTACK_CONTAINMENT_NEAREST`). This collapses the action space from 123 to 9, prevents cross-map transit oscillation across multiple fire foci, and enables pure reinforcement learning over operational firefighting strategy without reading latent state.

### Step interface and first trainings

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

On the held-out reserved split, the selected policy achieved zero rejected orders and improved over valid random choice (`6.719 ha` vs `7.013 ha`, 6 wins), but failed to surpass transparent heuristics (`6.531 ha` greedy, `6.281 ha` containment); see [EVALUATION_HISTORY.md](../EVALUATION_HISTORY.md). The `pandion.model` module provides observation tensorization (10 spatial raster channels including public normalized elevation, slope magnitude, and forward physical spread risk heatmap, plus 10 vector features), discrete action mapping (spatial $2 + H \times W$ or 9 tactical macro-actions), and a hybrid CNN+MLP `SpatialActorCritic` with invalid-action masking and optional recurrent memory (`recurrent=True`):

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

The observation example reads the FM1 replay and a synthetic schedule of capture and delivery times. It exposes only delivered, covered cells. It is an information-flow test, not a real satellite sensor model.

## What is invented in them

The executable `examples/synthetic_aircraft.json` has `provenance: "synthetic"` and local metre coordinates. Its ground speeds and refill duration are test inputs without empirical provenance. The v0.1 replay records a seed but uses no randomness. Passing its deterministic checks establishes accounting and time behavior only, not aircraft or fire realism.

`examples/synthetic_fire.json` likewise declares synthetic provenance and local coordinates. Its per-cell base spread rates and wind/slope coefficients are unsourced test values; no fuel model, moisture measurement, or observational fire perimeter is present. The replay stores a SHA-256 of the input scenario JSON for traceability. Directional-response tests are structural checks, not physical calibration. Actual spread-model validation, sensitivity to grid resolution, and held-out incident comparison remain open.

The FM1 example uses a **published stylized fuel model**, but its assignment to every cell, constant 6% dead moisture, flat terrain, 2 m/s midflame wind, ignition, and horizon are synthetic. FM1 load, depth, SAV, extinction moisture, and heat content come from Anderson (1982) and Andrews (2018), as recorded in [PHYSICAL_MODEL_V0.md](../PHYSICAL_MODEL_V0.md). The implementation reproduces the approximate 4 mi/h reference in Andrews figure 16. A fixed-domain 100–5 m grid comparison is recorded there; it is a numerical sensitivity check, not calibration to an observed incident. Geographic fuel mapping, observed-weather conversion to midflame wind, independent perimeter validation, and convergence under heterogeneous conditions remain open.

The `standard-fuel-0.1` example adds a direct grid of Scott and Burgan numeric fuel codes and a Pyretechnics calculation. This is an input contract, not a geographic fuel map: GR1 and SH1 are hand-assigned on a local synthetic grid. A real scenario requires an explicit, documented vegetation-to-fuel crosswalk with uncertainty, independently sourced six-class moisture, midflame-wind conversion, terrain alignment, and validation against held-out perimeters. A geographic land-cover crosswalk is implemented in `pandion.cems_catalog`; independently matched moisture/wind and physical validation remain open. The [standard-fuel path](STANDARD_FUEL_PATH.md) records the current contract and evidence sequence.

`examples/synthetic_observation_schedule.json` tests information timing and coverage on a synthetic arrival map. Its capture and delivery times are illustrative, not measurements of a real sensor. Tests confirm no change to the controller view from unobserved cells or undelivered reports. Real acquisition cadence, missed detections, and uncertainty distributions still need sourced definitions before interpreting a learned policy as relevant to real incidents.

`examples/synthetic_integrated.json` combines the FM1 grid, one aircraft, and a repeated full-grid survey. Every spatial input, aircraft speed, refill time, survey time, and `water_effect.radius_m: 35` is synthetic. The 35 m permanent barrier blocks future arrivals at cell centres but leaves already reached cells burning; it has no empirical water footprint, dose, or persistence basis. Its only legitimate use is an integration and evaluation smoke test. A sensitivity range for water effect, independent spread data, measured aircraft cycles, and observed drop response are still required before interpreting policy outcomes physically. The integrated replay records what the controller received, its orders, and the hidden outcome separately.

The exploratory scenario family keeps this base contract and explicitly varies ignition, wind, aircraft start, and the assumed water radius. Four base configurations are each paired at 35 and 55 m water radii, keeping all other inputs and the simulator seed equal within a pair. Its source is the committed synthetic example; none of its variants acquires real-world provenance through geographic naming or a different seed. Development and reserved splits test sensitivity within this simulator only. They are not independent incidents, and the reserved outcomes are already visible in the diagnostic report. A controller chosen after looking at them would need a new untouched evaluation set.

The separate decision challenge also derives from the committed synthetic example. Seeded `NONE` cells stand for hypothetical obstacles, not mapped nonburnable terrain. Its 30–150 s report delays are test settings, not measured sensor latencies; the 1,200 s horizon and wind remain synthetic. The four development cases were selected after exploratory baseline runs. The four separately seeded cases were kept without outcomes until the first learned checkpoint was selected; their outcomes were opened in a prior exploratory controller trial. They cannot be reused as untouched tests or establish physical transfer or independent incident performance.

