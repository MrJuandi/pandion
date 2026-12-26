# Scenario and replay files

Every field that the geographic simulator reads or writes. The source is the code: `pandion.geographic_integrated` (simulator), `pandion.geographic_family` (makes scenarios), `pandion.environment` (weather), `pandion.observation` (delayed reports), `pandion.fleet_variants` and `pandion.stress_variants`. Written on 2026-12-24, reviewed on 2026-12-26.

The files under `examples/` belong to earlier, simpler simulators, [described in history](history/SYNTHETIC_SIMULATORS.md).

- [Conventions](#conventions)
- [Scenario](#scenario)
- [What a controller sees](#what-a-controller-sees)
- [Observation](#observation)
- [Orders](#orders)
- [Replay](#replay)

## Conventions

- Files are JSON. **Default** is what the simulator uses when the field is missing: "required" means it stops, and "not read" means the simulator ignores the field, which is there for people and for other tools.
- **Grid** means a list of rows, each a list with one value per column. Row 0 is the southern edge and column 0 the western edge (D-39).
- Local positions are `[x, y]` in metres from the south-west corner of the grid, east and north. The simulator places cell `[row, col]` at `[col × cell_size_m, row × cell_size_m]`. UTM positions add the origin of the grid.
- Times are seconds from the start of the episode, unless the name ends in `_utc`.
- Wind is a vector `[east, north]` that points where the air goes, not where it comes from.
- `[]` after a name means "each item of the list". **D** is the [decision](DECISIONS.md) that explains the field; a dash means there is none.

## Scenario

Current files say `nightjar-geographic-scenario-0.1` (flat ground) or `0.2` (real heights). The simulator does not check the version.

Before the flight, `pandion.scenario_check` refuses a scenario with a required field missing, a grid of another size, a value out of range or a fuel code that does not exist. It raises a `ValueError` that names the scenario and the field, such as `my-fire: aircraft.cruise_speed_m_s must be a positive number`. Numbers must be finite, and true or false cannot be written as text or as 0 and 1. Fields marked "not read" are not checked.

### Identity

| Field | Type | Unit | Default | Meaning | D |
|---|---|---|---|---|---|
| `schema_version` | text | — | not read | Version of the format | D-45 |
| `scenario_id` | text | — | `geographic-scenario` | Name, copied to the replay | D-34 |
| `scenario_hash` | text | — | null | SHA-256 of the whole scenario without this field. The simulator copies it; the loaders of families check it | D-38 |
| `seed` | integer | — | null | Seed that made the scenario. The random rule uses it if it gets no other; then the default is 42 | D-34 |
| `split` | text | — | not read | `development`, `validation`, `reserved` or `final_test`. Training and evaluation do not load `final_test`; it is opened only by [its own program](../experiments/final-test/README.md), once | D-34, D-153 |
| `source_kind` | text | — | not read | `copernicus_cems` (real map) or `synthetic_fixture` (invented) | D-38 |
| `activation_id` | text | — | not read | Copernicus code, with the area if there are several | D-34 |
| `name` | text | — | not read | Title for people | — |
| `crs` | object or text | — | `LOCAL_METERS` | Map projection, copied to the replay: `authority`, `code`, `utm_zone`, `horizontal_datum` | D-34 |
| `observation_mode` | text | — | `realtime` | `realtime`: the controller sees everything now. `scheduled`: only delivered reports | D-49 |

### grid

| Field | Type | Unit | Default | Meaning | D |
|---|---|---|---|---|---|
| `grid.rows` | integer | cells | required | South to north | D-39 |
| `grid.cols` | integer | cells | required | West to east | D-39 |
| `grid.cell_size_m` | number | m | required | Side of a cell; 100 in every family | D-34 |
| `grid.origin_utm_easting_m` | number | m | 0 | South-west corner of the grid | D-39 |
| `grid.origin_utm_northing_m` | number | m | 0 | South-west corner of the grid | D-39 |
| `grid.origin_semantics` | text | — | not read | States that the origin is a corner, not a cell centre | D-39 |
| `grid.extent_ha` | number | ha | not read | Area of the grid | — |

### fire

If `fire` is missing, the simulator looks for these fields at the top level, as in the older `nightjar-cems-scenario-0.1` files.

| Field | Type | Unit | Default | Meaning | D |
|---|---|---|---|---|---|
| `fire.fuel_grid` | grid of integers | code | required | Vegetation as Scott and Burgan codes. 0 does not burn: water, bare ground or no data. Other codes must be in the fuel table of Pyretechnics, which includes 91, 92, 93, 98 and 99 (not burnable) | D-32 |
| `fire.burn_mask` | grid of booleans | — | required | Cells already reached at time 0. `initial_burn_mask` is accepted too | D-34 |
| `fire.water_mask` | grid of booleans | — | all false | Water on the map. Only copied to the replay for drawing | D-39 |
| `fire.elevation_m` | grid of numbers | m | flat | Height of each cell. It sets the slope. If present, no gaps are allowed | D-45 |
| `fire.wind_to_m_s` | two numbers | m/s | `[1.5, 1.5]` | Constant wind at flame height. Not used when `environment` has `forcing` | D-35 |
| `fire.moisture` | object | fraction | see below | Constant moisture of the vegetation, by dry weight. Not used when `environment` has `forcing` | D-74 |
| `fire.moisture.dead_1h` | number | fraction | 0.04 | Fine dead fuel | D-74 |
| `fire.moisture.dead_10h` | number | fraction | 0.05 | Small dead branches | D-74 |
| `fire.moisture.dead_100h` | number | fraction | 0.07 | Larger dead branches | D-74 |
| `fire.moisture.dead_herbaceous` | number | fraction | 0.04 | Cured grass | D-74 |
| `fire.moisture.live_herbaceous` | number | fraction | 0.30 | Green grass | D-74 |
| `fire.moisture.live_woody` | number | fraction | 0.60 | Live shrubs | D-74 |
| `fire.horizon_s` | number | s | 3600 | Length of the episode, above 0 | D-35 |
| `fire.spread_distance` | text | — | `horizontal` | How far the fire must travel to cross a cell: `horizontal` uses the map distance and `along_slope` the longer one over the ground. Every published result uses `horizontal`; the effect is in D-128 | D-129 |

The moisture defaults apply only if the whole object is missing; an incomplete one is an error.

### environment

Weather that changes during the episode. Without this object, or with `weather_mode` `constant_synthetic`, wind and moisture are those of `fire`.

| Field | Type | Unit | Default | Meaning | D |
|---|---|---|---|---|---|
| `environment.schema_version` | text | — | required | Must be `nightjar-environment-0.1` | D-45 |
| `environment.weather_mode` | text | — | required | `constant_synthetic`, `synthetic_intervals` (invented) or `station_intervals` (measured) | D-60 |
| `environment.forcing` | list | — | required in the last two modes | Consecutive intervals that cover the whole episode without gaps | D-45 |
| `environment.forcing[].start_s` | number | s | required | Start of the interval | D-45 |
| `environment.forcing[].end_s` | number | s | required | End of the interval | D-45 |
| `environment.forcing[].available_at_s` | number | s | required | When the interval is known: its start if invented, its end or later if measured. Only `scheduled` mode waits for it | D-49 |
| `environment.forcing[].midflame_wind_to_m_s` | two numbers | m/s | required | Wind at flame height, the same over the whole grid | D-45 |
| `environment.forcing[].moisture` | object | fraction | required | The six values listed under `fire.moisture` | D-45 |
| `environment.forcing[].interval_start_utc` | text | UTC | required if measured | Start of the half hour of the station | D-45 |
| `environment.forcing[].interval_end_utc` | text | UTC | required if measured | End of the half hour of the station | D-45 |
| `environment.forcing[].station_weather` | object | — | absent | What the station measured | D-45 |
| `environment.forcing[].station_weather.air_temperature_c` | number | °C | — | Air temperature | D-45 |
| `environment.forcing[].station_weather.relative_humidity_pct` | number | % | — | Relative humidity | D-45 |
| `environment.forcing[].station_weather.precipitation_mm` | number | mm | — | Rain | D-45 |
| `environment.forcing[].station_weather.wind_speed_2m_m_s` | number | m/s | — | Wind speed at 2 m | D-45 |
| `environment.forcing[].station_weather.wind_from_deg` | number | ° | — | Direction the wind comes from | D-45 |
| `environment.time_origin_utc` | text | UTC | required if measured | Real time of second 0 | D-45 |
| `environment.station` | object | — | not read | Identity of the station | D-45 |
| `environment.sources` | object or list | — | not read | Origin of the measurements | D-45 |
| `environment.units` | object | — | not read | Units of the measurements | D-45 |
| `environment.assumptions` | object | — | not read | How wind and moisture were derived from the station | D-45 |

The family builders add two records here that the simulator does not read: `terrain` (origin of the heights) and `synthetic_wind` (recipe of the invented wind). Older files also have `created_at_utc`.

### aircraft

All aircraft are identical. They always start with a full tank.

| Field | Type | Unit | Default | Meaning | D |
|---|---|---|---|---|---|
| `aircraft.tank_capacity_l` | integer | L | 6137 | One drop empties the tank. A drop treats one cell whatever the capacity; more water only delays a strong front longer | D-74 |
| `aircraft.cruise_speed_m_s` | number | m/s | 80 | Speed in every flight, loaded or empty; above 0 | D-35 |
| `aircraft.refill_service_time_s` | number | s | 180 | Time to approach, scoop and climb, after flying to the water. Must be above 0 if drops are unlimited | D-107 |
| `aircraft.water_scooping_utm` | two numbers | m | first of `water_waypoints`; else the origin | Where aircraft refill. It may be outside the grid | D-70 |
| `aircraft.water_waypoints` | list | — | empty | Water bodies near the fire. Only the first is read, and only without `water_scooping_utm` | D-70 |
| `aircraft.water_waypoints[].utm_easting_m` | number | m | origin | Position | D-70 |
| `aircraft.water_waypoints[].utm_northing_m` | number | m | origin | Position | D-70 |
| `aircraft.initial_position_utm` | two numbers | m | 80 % of the grid to the east and to the north | Start of the first aircraft | D-35 |
| `aircraft.fleet_size` | integer | aircraft | 1 | Number of aircraft; 2 in the main configuration | D-62 |
| `aircraft.fleet_initial_positions_utm` | list of positions | m | at the water | Starts of the second aircraft and the next ones | D-62 |
| `aircraft.fleet_available_until_s` | list | s | all null | One entry per aircraft. From that time the aircraft gets no new orders: it finishes the current one and stays there. At least one entry must be null | D-132 |
| `aircraft.model` | text | — | not read | `CL-415` | D-35 |
| `aircraft.initial_water_l` | integer | L | not read | Written by the builder; a different value changes nothing | — |
| `aircraft.drop_speed_m_s` | number | m/s | not read | Written by the builder; a different value changes nothing | — |

Each water body also carries a description for people: name, type, latitude and longitude, area, length, and whether an aircraft can scoop there (`eligible_for_scooping`).

`pandion.fleet_variants` makes copies of a scenario that change one of these: `initial_position_utm`, `fleet_initial_positions_utm`, `cruise_speed_m_s`, `refill_service_time_s` or `fleet_available_until_s`. `both_from_water` puts both aircraft at the water source, including when the second has an explicit initial position. `pandion.stress_variants` changes the wind, the dead fuel moisture or `water_model.drop_failure`. Wind and moisture variants scale each forcing interval when present and use the simulator's defaults for omitted constant values when there is no forcing.

### water_model

| Field | Type | Unit | Default | Meaning | D |
|---|---|---|---|---|---|
| `water_model.burning_cells` | boolean | — | false | Drops may fall on burning cells (direct attack). True in the main configuration | D-105 |
| `water_model.max_stacked_drops` | integer or null | drops | 3 | Drops a cell accepts; null removes the limit, as in the main configuration | D-107 |
| `water_model.candidates` | text | — | absent | `burning_only` allows only burning cells. It needs `burning_cells`; with any other value nothing changes | D-105 |
| `water_model.record_held_burning_drops` | boolean | — | false | A drop on a cell that looks alight but is already held is also listed in `known_burning_drops`. Without it the controller is not told | D-129 |
| `water_model.drop_failure` | object | — | absent | Some drops wet nothing. The trip and the water are spent, and the drop is not listed among the known ones | D-130 |
| `water_model.drop_failure.rate` | number | fraction | required | Share of the drops that fail, from 0 to 1 | D-130 |
| `water_model.drop_failure.seed` | integer | — | required | Fixes which ones fail: the n-th drop of each aircraft has the same luck under every controller | D-130 |

A burning cell is offered as a target only if one of its four side neighbours is still unburned fuel. Fire also spreads by the diagonals, so some cells that are still spreading are never offered: 19 % of the spreading burning cells of the training flights of the finishing rule, and at least one in 9 % of its decisions. Offering them too made that rule slightly worse (+0.10 ha [+0.05, +0.17]). The networks were not tested.

How much fire a drop stops is not in the file. It is fixed in the code: 1,000 kW/m with one drop on the cell and 3,200 kW/m with three (D-74, D-76). A stronger front crosses after the time it needs to boil the water away (D-78). A drop that only delays a front can deliver it into a later, stronger wind, and the water ahead no longer holds it. So one more drop can make a cell burn earlier, or burn more. In 6,105 drops removed one at a time from flights over 400 small random scenarios, 936 had reduced the burned area, 7 had made some cell burn earlier and 3 had increased the area.

### observation_schedule

Read only in `scheduled` mode. The results in the README do not use it.

| Field | Type | Unit | Default | Meaning | D |
|---|---|---|---|---|---|
| `observation_schedule[].observed_at_s` | number | s | required | When the picture is taken | D-49 |
| `observation_schedule[].available_at_s` | number | s | `delivered_at_s`; else `observed_at_s` | When the controller receives it | D-49 |
| `observation_schedule[].delivered_at_s` | number | s | — | Older name of the same time | — |
| `observation_schedule[].source_id` | text | — | `survey-N` | Name of the report | — |
| `observation_schedule[].coverage` | text | — | whole grid | `all`: the whole grid | — |
| `observation_schedule[].coverage_cells` | list of `[row, col]` | — | whole grid | Cells in the picture. Ignored if `coverage` is `all` | D-106 |

### provenance

The simulator reads only `image_acquired_at_utc`; the replay copies the whole object. Maps from Copernicus add the fields of their catalogue entry, and each later step (heights, ignitions, fleet, water, rotated copies) adds a note with the hash of the scenario it started from.

| Field | Type | Unit | Default | Meaning | D |
|---|---|---|---|---|---|
| `provenance.image_acquired_at_utc` | text | UTC | null | Time of the satellite image. It becomes `time_origin_utc` in the replay | D-38 |
| `provenance.source_zip_sha256` | text | — | not read | Hash of the Copernicus file | D-38 |
| `provenance.family` | text | — | not read | Recipe that made the scenario | D-34 |
| `provenance.source_activation` | text | — | not read | Same as `activation_id` | D-34 |
| `provenance.source_kind` | text | — | not read | Same as the top-level field | D-38 |
| `provenance.parent_scenario_hash` | text | — | not read | Hash of the full map it was cut from | D-38 |
| `provenance.base_grid` | object | — | not read | Grid of the full map | D-39 |
| `provenance.crop` | object | — | not read | Position of the cut: `r0`, `c0`, `rows`, `cols`, origin and projection | D-39 |
| `provenance.coordinate_contract` | object | — | not read | The conventions above, in words: `grid_origin`, `array_axes`, `source_sampling`, `drop_targets`, `terrain_coverage` | D-39 |
| `provenance.water_source` | object | — | not read | Water body chosen for refilling: `name`, `origin`, position, `area_ha`, `extent_m`, `shore_clearance_m`, `distance_km`, `reference` | D-70 |
| `provenance.assumptions` | object | — | not read | What is invented or inferred: `fuel_crosswalk`, `wind`, `moisture`, `survey_schedule`, `topography` | D-38 |
| `provenance.ignition_candidate_count` | integer | cells | not read | Cells where the fire could have started. Only in families made with `--min-candidates` | D-129 |
| `provenance.fleet_variant` | object | — | not read | `name` of the variant and `original_scenario_hash` | D-132 |
| `provenance.stress_variant` | object | — | not read | The same for a stress test | D-130 |

## What a controller sees

In `realtime` mode, the one used for every result in the README. "Seen" means that it is in the [observation](#observation).

| Information | Seen? | Where, or why not |
|---|---|---|
| Which cells the fire has reached, and when | Seen | `fire.cells` |
| Which cells look alight now | Seen | `visible_state` |
| How hot a burning cell looks | Seen | `thermal_byte`: one brightness per cell, computed from the simulator's intensity (D-94, D-96) |
| Vegetation and heights of the whole grid | Seen | `fuel_model`, `elevation_m` |
| Wind and moisture now | Seen | One value for the whole grid, exact |
| Drops already made, by any aircraft | Seen | `known_treated_cells`, `known_burning_drops` |
| Position, tank and target of every aircraft | Seen | `aircraft`, `fleet` |
| That an aircraft has been lost | Seen from that moment | Its phase becomes `holding` until the end |
| Whether water already holds a front | **Hidden** from networks and the fair rule | `fire_state` gives it away, because a held cell turns `burned`. Read `visible_state` instead (D-95). A burning cell put out by direct drops does look out afterwards, to everybody (D-116) |
| How strong a front water can stop | **Hidden** | It is not in the observation. The hold-aware rule has it by design and is reported as a privileged reference (D-95) |
| Speed and direction of spread | **Hidden** | Not in the observation. The hold-aware rule computes intensity from it. The main networks receive maps learned from watching simulated fires (D-107) |
| Weather to come, and when the current one ends | **Hidden** | The simulator holds the full series. Until D-136 `environment_weather.end_s` gave away the moment of the next change; no rule or network read it. With `station_intervals` the start of the interval is still given and a station reports every half hour, so the moment of the next report can be worked out, as in reality; what it will say cannot |
| Cells that will burn | **Hidden** | `arrival_time_s` is null until the fire arrives |
| That an aircraft will be lost | **Hidden** | `fleet_available_until_s` never reaches the observation (D-132) |
| That a drop has failed | **Hidden** | It is missing from `known_treated_cells` and `known_burning_drops`, but nothing says why |
| Length of the episode | Not in the observation | The networks do know it: one input is the fraction of the hour that has passed |
| Name, seed and origin of the scenario | **Hidden** | Only in the scenario and the replay |

`geographic_episode` also gives the calling program the burned area and the list of drops. They are for the reward and the results, not for the controller.

## Observation

What `geographic_episode` hands over at each decision. The replay keeps a copy in `decisions[].observation`.

| Field | Type | Unit | Present | Meaning | D |
|---|---|---|---|---|---|
| `time_s` | number | s | always | Time of the decision | D-35 |
| `observation_mode` | text | — | always | As in the scenario | D-49 |
| `cell_size_m` | number | m | always | Side of a cell | D-35 |
| `fuel_model` | grid of text | code | always | `fire.fuel_grid`, as text | D-35 |
| `elevation_m` | grid of numbers | m | always | Heights; 0 everywhere if the scenario has none | D-45 |
| `midflame_wind_to_m_s` | two numbers | m/s | always | Wind now. In `scheduled` mode, the last delivered one, and `[0, 0]` before the first | D-49 |
| `fuel_moisture` | object or null | fraction | always | The six moisture values now | D-49 |
| `environment_weather` | object or null | — | always | The current item of `environment.forcing` without its end; null with constant weather | D-49, D-136 |
| `weather_status` | text | — | always | Where the weather comes from: `modeled_constant`, `realtime_station_interval`, `realtime_synthetic_interval`, `delivered_station_interval` or `not_yet_delivered` | D-49 |
| `fire.time_s` | number | s | always | Time of the view | D-49 |
| `fire.cells` | grid of objects | — | always | One record per cell, below. In `scheduled` mode a cell without a report is null | D-49 |
| `fire.cells[].fire_detected` | boolean | — | always | The fire has reached the cell | D-49 |
| `fire.cells[].observed_at_s` | number | s | always | When it was seen | D-49 |
| `fire.cells[].age_s` | number | s | always | Age of the information; 0 in real time | D-49 |
| `fire.cells[].source_id` | text | — | always | `realtime`, or the name of the report | D-49 |
| `fire.cells[].fire_state` | text | — | real time | `unburned`, `burning` or `burned` in the simulator. It shows whether water holds the front | D-67 |
| `fire.cells[].visible_state` | text | — | real time | The same as a camera would see it: water ahead of a burning cell does not make it look out | D-95 |
| `fire.cells[].thermal_byte` | integer or null | 0–255 | real time | Brightness of a cell that looks alight: 76 is no heat, 255 is 20,000 kW/m or more | D-96 |
| `fire.cells[].arrival_time_s` | number or null | s | real time | When the fire arrived; null if it has not | D-49 |
| `aircraft.position_m` | two numbers | m | always | Aircraft that must decide, local position | D-35 |
| `aircraft.water_l` | integer | L | always | Water on board | D-35 |
| `aircraft.capacity_l` | integer | L | always | Size of the tank. A drop needs it full | D-35 |
| `aircraft.phase` | text | — | always | `idle`: only free aircraft are asked | D-62 |
| `aircraft.target_m` | null | — | always | Always null here | — |
| `aircraft.refill_remaining_s` | number | s | always | Always 0 here | — |
| `water_source_m` | two numbers | m | always | Refill point, local position | D-35 |
| `water_sources` | list of positions | m | always | The same point in a list | — |
| `known_treated_cells` | list of `[row, col]` | — | always | Drops on cells the fire had not reached, one entry per drop | D-76 |
| `max_stacked_drops` | integer or null | drops | always | As in `water_model` | D-76 |
| `water_on_burning` | boolean | — | with `burning_cells` | Drops on burning cells are allowed | D-105 |
| `known_burning_drops` | list of `[row, col]` | — | with `burning_cells` | Drops on burning cells, one entry per drop | D-105 |
| `water_on_burning_candidates` | text | — | with `burning_only` | `burning_only` | D-105 |
| `aircraft_index` | integer | — | several aircraft | Number of the aircraft that must decide | D-62 |
| `fleet` | list | — | several aircraft | Every aircraft, below | D-62 |
| `fleet[].index` | integer | — | several aircraft | Number of the aircraft, from 0 | D-62 |
| `fleet[].position_m` | two numbers | m | several aircraft | Position now | D-62 |
| `fleet[].water_l` | integer | L | several aircraft | Water on board | D-62 |
| `fleet[].capacity_l` | integer | L | several aircraft | Size of the tank | D-62 |
| `fleet[].phase` | text | — | several aircraft | `idle`, `holding`, `transit_to_drop` or `refill` | D-62 |
| `fleet[].target_m` | two numbers or null | m | several aircraft | Where it is going | D-62 |
| `fleet[].busy_remaining_s` | number | s | several aircraft | Time until it is free | D-62 |

## Orders

| Field | Type | Unit | Meaning | D |
|---|---|---|---|---|
| `type` | text | — | `DROP`, `RETURN_TO_REFILL` or `HOLD` (wait 60 s) | D-35 |
| `target_m` | two numbers | m | Only for `DROP`: local position of the cell | D-39 |

The simulator refuses a `DROP` without a full tank. It does not check that the cell is a useful target: a drop where no cell can take it is spent for nothing. `pandion.policies.candidate_cells` lists the allowed ones.

## Replay

Version `nightjar-geographic-replay-0.4`. Every field is always written unless the table says otherwise.

### Result and maps

| Field | Type | Unit | Meaning | D |
|---|---|---|---|---|
| `schema_version` | text | — | Version of the format | D-49 |
| `scenario_id` | text | — | From the scenario | D-34 |
| `scenario_hash` | text or null | — | From the scenario | D-38 |
| `seed` | integer or null | — | From the scenario | D-34 |
| `policy` | text | — | Name of the rule or network | D-35 |
| `policy_seed` | integer or null | — | Seed of the random rule | D-35 |
| `observation_mode` | text | — | Mode that was flown | D-49 |
| `horizon_s` | number | s | Length of the episode | D-35 |
| `time_origin_utc` | text or null | UTC | Time of the satellite image | D-38 |
| `crs` | object or text | — | From the scenario | D-34 |
| `origin_utm` | two numbers | m | South-west corner of the grid | D-39 |
| `provenance` | object | — | From the scenario | D-38 |
| `environment` | object or null | — | From the scenario. A constant wind is not copied: it is only in each observation | D-45 |
| `units` | object | — | Units of the file: `time`, `distance`, `water`, `area`, `elevation` | D-35 |
| `grid.rows` | integer | cells | South to north | D-35 |
| `grid.cols` | integer | cells | West to east | D-35 |
| `grid.cell_size_m` | number | m | Side of a cell | D-35 |
| `grid.extent_ha` | number | ha | Area of the grid | D-35 |
| `outcomes.initial_burned_ha` | number | ha | Burned at time 0 | D-35 |
| `outcomes.final_burned_ha` | number | ha | **The result:** burned at the end, including the start | D-35 |
| `outcomes.net_expansion_ha` | number | ha | The difference between the two | D-35 |
| `outcomes.burned_cells_count` | integer | cells | Cells reached at the end | D-35 |
| `affected_area_ha` | number | ha | Same as `outcomes.final_burned_ha` | D-35 |
| `arrival_time_s` | grid | s | When the fire reached each cell; null if it did not | D-49 |
| `burnout_time_s` | grid | s | When each cell stopped burning | D-67 |
| `burning_model` | text | — | How "burning" is defined | D-67 |
| `spread_distance` | text | — | Only if the scenario asks for it: `along_slope` | D-129 |
| `fuel_grid` | grid of integers | code | From the scenario | D-35 |
| `water_mask` | grid of booleans | — | From the scenario | D-35 |
| `elevation_m` | grid of numbers | m | Heights used; 350 everywhere if the scenario has none | D-45 |
| `pending_observation` | object or null | — | Only in episodes stopped early: the decision left unanswered | D-54 |

### Aircraft, decisions and drops

| Field | Type | Unit | Meaning | D |
|---|---|---|---|---|
| `aircraft_metrics.drops_count` | integer | drops | Drops made | D-35 |
| `aircraft_metrics.refills_count` | integer | — | Refills finished | D-35 |
| `aircraft_metrics.total_water_dropped_l` | integer | L | Water dropped | D-35 |
| `aircraft_metrics.total_flight_distance_km` | number | km | Distance flown by all aircraft | D-116 |
| `aircraft_metrics.rejected_orders_count` | integer | — | Always 0: a wrong order stops the simulator | — |
| `aircraft_metrics.rejected_orders` | integer | — | The same | — |
| `aircraft_initial_state[].index` | integer | — | Number of the aircraft, from 0 | D-62 |
| `aircraft_initial_state[].position_m` | two numbers | m | Start, local position | D-62 |
| `aircraft_initial_state[].water_l` | integer | L | Water at the start | D-62 |
| `aircraft_initial_state[].capacity_l` | integer | L | Size of the tank | D-62 |
| `aircraft_initial_state[].lost_at_s` | number or null | s | When it stopped taking orders. Only if the scenario has `fleet_available_until_s` | D-132 |
| `aircraft_track[].time_s` | number | s | Time of a point of the flight | D-35 |
| `aircraft_track[].position_m` | two numbers | m | Local position. Straight lines join the points | D-35 |
| `aircraft_track[].aircraft_index` | integer | — | Only with several aircraft | D-62 |
| `decisions[].decision_time_s` | number | s | When the order was given | D-62 |
| `decisions[].completed_at_s` | number | s | When the order ends. It can be after the horizon | D-62 |
| `decisions[].time_s` | number | s | Same as `completed_at_s`, from the first version. **It is not the time of the decision** | D-35 |
| `decisions[].order` | object | — | The [order](#orders) | D-35 |
| `decisions[].aircraft_water_l` | integer | L | Water on board once the order ends. A drop that would arrive after the horizon is not made | D-35 |
| `decisions[].refill_transit_s` | number | s | Only for refills: time flying to the water | D-35 |
| `decisions[].aircraft_index` | integer | — | Only with several aircraft | D-62 |
| `decisions[].observation` | object | — | The [observation](#observation). Left out in training to save memory | D-54 |
| `drops[].time_s` | number | s | When the water fell | D-35 |
| `drops[].aircraft_index` | integer | — | Aircraft that dropped | D-62 |
| `drops[].water_l` | integer | L | Water dropped | D-35 |
| `drops[].target_local_m` | two numbers | m | Local position | D-39 |
| `drops[].target_utm_m` | two numbers | m | Position on the map | D-39 |
| `drops[].treated_cells` | list of `[row, col]` | — | The cell that took the water; empty if none did | D-74 |
| `drops[].treated_cells_count` | integer | cells | 1, or 0 if the drop had no effect | D-74 |
| `drops[].burning_drop` | boolean | — | Only with `burning_cells`: it fell on a burning cell | D-105 |
| `drops[].failed` | boolean | — | Only on a drop that failed (`water_model.drop_failure`) | D-130 |

The viewer accepts more fields, such as names and images, which `pandion.workspace` adds. They are for display and are not part of the simulator.
