# Architecture

How the current system is built: the simulator on real maps, what a controller sees, the network of the main configuration (D-107), its training, and the replays. Reviewed on 2026-12-26.

Every field of the files is in [SCENARIO_FORMAT.md](SCENARIO_FORMAT.md) and every reason in [DECISIONS.md](DECISIONS.md). The earlier simulators on invented maps still run; they are described in [history](history/SYNTHETIC_SIMULATORS.md).

- [The parts](#the-parts)
- [Simulator](#simulator)
- [What a controller sees](#what-a-controller-sees)
- [Controllers](#controllers)
- [The network](#the-network)
- [Training](#training)
- [Replays and viewer](#replays-and-viewer)
- [Boundaries that every change must keep](#boundaries-that-every-change-must-keep)

## The parts

| Part | What it does | Modules (`pandion/`) |
|---|---|---|
| Sources | Copernicus fire maps, land cover, heights, imagery, water points | `cems_catalog`, `clc_gpkg`, `terrain_acquire`, `imagery_acquire`, `geodesy` |
| Scenario builders | Cut a 4 × 4 km window, translate land cover to fuel, add heights, weather and starting cells | `geographic_family`, `environment_family`, `ignition_family`, `multi_ignition_family`, `geographic_split` (loads a family) |
| Simulator | Fire, water, aircraft and time | `geographic_integrated`, `environment`, `scenario_check` |
| Written rules | Choose an order from the observation | `policies` |
| Network inputs and actions | Turn the observation into arrays, and a chosen number into an order | `policy_inputs`, `imagery_composite`, `action_features`, `parametric_actions` |
| Learned maps | Speed, water effect and arrival, fitted to simulated fires | `learned_spread`, `learned_hold`, `learned_burn` |
| Network and training | Actor-critic, PPO, branches, workers, saved state | `image_model`, `team_model`, `geographic_ppo`, `geographic_training_env`, `geographic_rollouts`, `vine`, `augmentation`, `varied_weather`, `cpu_convolution`, `training_state` |
| Evaluation | Same scenarios for every controller, intervals, tests that open once | `headline_eval`, `fold_report`, `fleet_metrics`, `reserved_test`, `final_test` |
| Variants | Change the fleet or the conditions of a scenario, for evaluation only | `fleet_variants`, `stress_variants`, `water_sensitivity` |
| Identity | Hashes that bind scenarios, weights and reports | `identity`, `policy_artifact`, `experiment_catalog` |
| Viewer | Offline pages from recorded replays | `replay_view`, `viewer`, `workspace`, `landscape` |

## Simulator

`geographic_episode` in `pandion.geographic_integrated` is a generator. It keeps the true state, gives an observation at each decision and receives an order. `run_geographic_integrated` flies a rule with it, and `GeographicTrainingEnv` steps the same generator for training, so both fly the same simulator (D-54).

**Time.** Nothing advances in fixed steps: the simulator jumps between events (fire arrivals, drops, refills, weather changes). An episode lasts one hour in every current family. A controller is asked each time an aircraft is free. `HOLD` waits 60 s.

**Fire.**

- Cells of 100 m. Each one has a Scott and Burgan fuel code and a height.
- Pyretechnics gives the Rothermel spread rate and the fireline intensity in each of eight directions, for the wind and moisture of the interval. Pandion joins cell to cell: a front takes the time that the harmonic mean of both cells' speeds gives, also across a change of weather. This join is Pandion's choice, not the propagation method of the library.
- A cell counts as burned, whole, when the fire reaches it. It is `burning` while its flames last or the fire can still pass to a neighbour, and `burned` afterwards (D-69).
- **Known error:** the default measures distance on the map, so fire runs too fast on slopes. `fire.spread_distance: "along_slope"` corrects it (D-128, D-129). The results of D-107 use the default; the training of 2026-12-26 uses the correction.
- Not modelled: crown fire, spotting, moisture that changes with the fire, wind bent by the terrain (D-109).

**Water.** A drop empties the tank on one cell.

- One drop holds a front of up to 1,000 kW/m and three hold up to 3,200 (D-74, D-76). A stronger front crosses, after the time needed to boil that water away (D-78).
- By default water goes ahead of the fire and a cell takes three drops. The main configuration also allows drops on burning cells and removes the limit (D-105, D-107). A burning cell whose open sides are all held goes out for the rest of the episode.
- Held cells never light again. That is optimistic (D-108).

**Aircraft.** Identical, with a CL-415 tank of 6,137 L, straight flights at 80 m/s and 180 s to refill, plus the flight to one water point. Two aircraft in the main configuration. The first free aircraft decides, one at a time; a drop closer than two cells to one that another aircraft is flying to is refused (D-62, D-63). An aircraft can be lost during the episode, in evaluation only (D-132).

**Positions.** The origin of a grid is its south-west corner; rows grow to the north and columns to the east. Source maps are read at cell centres. Drop targets use the south-west corner of the cell as its address, so a target is an address and not a measured release point (D-39).

## What a controller sees

[The full table](SCENARIO_FORMAT.md#what-a-controller-sees) says what is seen and what is hidden. In short:

- **Seen:** the whole grid now, with no delay or noise (D-49): which cells burn and how hot they look, vegetation, heights, wind, moisture, past drops and the fleet.
- **Hidden:** the weather to come, how strong a front water can stop, the speed of the fire, whether water already holds a front, failed drops and the loss of an aircraft before it happens.

**How hot a cell looks.** `thermal_byte` goes from 76 (0 kW/m) to 255 (20,000 kW/m or more) on a log scale. It comes from the largest intensity of the cell in any direction, whatever the water or the neighbours (D-94 to D-96). `visible_state` is the fire as a camera would show it: water ahead of a burning cell does not make it look out.

`observation_mode: "scheduled"` delivers reports late instead. No result in the README uses it.

## Controllers

An order is `DROP` on a cell, `RETURN_TO_REFILL` or `HOLD`. `policies.candidate_cells` lists where a drop is allowed, from the observation only.

**Rules:** `heuristic`, `containment_heuristic`, `hold_aware_heuristic`, `blind_hold_aware_heuristic` (the fair rule), `finish_urgent_heuristic`, `finish_dimmest_heuristic` and `finish_limited_heuristic` (the reference of every new training). The [glossary](GLOSSARY.md#rules-used-as-references) says what each one does.

**Networks:** they choose among the same cells.

## The network

`ImageActorCritic` in `pandion.image_model`, with these inputs in the main configuration:

- **Image:** the Sentinel-2 picture from before the fire, at 4 pixels per cell, with the burning, burned and treated cells drawn over it, and a fourth channel with the simulated thermal band. The fire reaches the network through it.
- **Per cell:** height and its two slopes, fuel family (seven), treated cells, distance to the aircraft that decides and to the other one, the cells other aircraft are flying to, and two learned maps: fire speed, and the probability of arrival in ten minutes and by the end.
- **For the whole grid:** wind, temperature and humidity when there is a station, the six moistures, water on board, refill time, the share of the hour gone and a summary of the other aircraft.
- **Per possible drop:** drops already there, neighbours reached, distances, brightness, slope, wind and fuel of the front that reaches it, and the learned effect of the water it has and of one more drop. For water on a burning cell, most of these describe the unburned neighbour that the drop protects; a flag and the drops on the burning cell, up to three, describe the cell itself.
- **Per possible drop, with `--target-state`:** four more values, all of the cell that gets the water, so that the network has what the finishing rules sort by. Brightness is `thermal_byte` / 255; time burning is in hours, at most 4; the distance to the aircraft is divided by 10 km, at most 5; the drops *n* on the burning cell enter as *n* / (*n* + 3), which keeps 3, 4 and more apart. Brightness, time and drops are zero for a cell that is not burning. The downwind value of the list above already orders the drops as the rules do. A network keeps the setting it was trained with.

The spread formula, kW/m and the water limits are not inputs. Two things come close and are stated with the results: the brightness is computed from the simulator's intensity, and after a drop everybody sees whether the cell went out.

**Structure.** The image becomes one vector per cell, joins the per-cell channels and goes through three residual blocks conditioned on the whole-grid values. An LSTM remembers earlier decisions. One output is the value; the others are the actions: `HOLD`, `RETURN_TO_REFILL` and one per candidate cell in row order, up to 320 (`--action-mode frontier`, D-104). Orders that are not possible are masked.

**Learned maps.** Three small models fitted to simulated flights over the training scenarios, never to the formula: speed (D-92), effect of water (D-98) and arrival (D-100, D-102). A test that leaves fires out has to fit them again without those fires.

**Other modes** stay for old weights and for comparisons: `tactical`, `spatial` and `parametric` actions; explicit fire channels without the image (`--input-mode cells`); the formula as an input (`--ros`); one network per aircraft (`--team separate`) and inputs that hide the other aircraft (`--blind-team`, D-137). Without `--measured-intensity`, `--action-features` gives the drops that each front needs, computed with the formula (D-82).

## Training

`pandion.geographic_ppo` with the options of [`train.sh`](../experiments/headline-d107/train.sh).

- **Reward:** at each step, how much less the fire grew than with the downwind heuristic in the same scenario, in hectares (D-81). Without discount (D-80), its sum is the difference in final area.
- **Branched advantages** (D-85, `pandion.vine`): the simulator returns to four decisions of each episode (all of them in the next trainings, D-171), tries four sampled orders in each, and follows every one to the end with the same random numbers. The areas burned say which order was better. It is used only while training: nothing is simulated when a network decides.
- **Turned copies** (D-65): seven of every eight episodes fly a turned or mirrored scenario.
- **Weights kept:** every 25 updates the network flies four selection fires that it does not train on, and the best weights are saved (D-66, D-84). `--keep-last-evaluations` also keeps those of the last evaluations.
- **Workers:** simulators run in CPU processes and the learning on the GPU. Flights on the CPU repeat bit by bit. Learning on an Apple GPU may differ by rounding (D-148).
- **Interruptions:** `--state` saves everything needed to go on exactly (D-134). `--resume` only loads weights.

Weights are a plain `state_dict`. The report next to them has the options, the hashes of the data and of the learned maps, and the code version; `<checkpoint>.artifact.json` ties both ([RESEARCH_WORKFLOWS.md](RESEARCH_WORKFLOWS.md)).

## Replays and viewer

A replay stores the maps, when the fire reached each cell, every observation, order, drop and flight ([fields](SCENARIO_FORMAT.md#replay)). Its version is `nightjar-geographic-replay-0.4`; schema names keep the old name of the project (D-86).

`pandion.viewer` and `pandion.workspace` turn replays into offline pages. They simulate nothing, and no figure of the project is taken from them. `pandion.workspace` flies development scenarios, and [held-out ones](USAGE.md#workspace) when asked; validation and reserved fires appear only as maps. `pandion.landscape` adds photographs and terrain for display.

## Boundaries that every change must keep

1. **The controller never reads the true state.** This includes the list of allowed drops, the masks and the normalisation of the inputs. Tests change hidden cells and later weather, and require the same observation.
2. **Nothing is simulated when deciding** (D-91, D-100). Plans made knowing the future are a measurement, not a controller (D-139).
3. **Rules and networks fly the same scenario,** with the same fleet, water and allowed cells. What one of them knows and the other does not is said with the result.
4. **The result is measured on the true state,** apart from the reward: hectares burned at the end.
5. **A change of physics is an option with a default that keeps published results,** and it is recorded in the scenario and its hash.
6. **A fire belongs to one use:** training, selection or test, by whole Copernicus activation.
