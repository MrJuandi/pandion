# Commands

All the commands, by task. Reviewed on 2026-12-26. For a first contact, start with [GETTING_STARTED.md](GETTING_STARTED.md).

- [Before you start](#before-you-start)
- [Fly a rule](#fly-a-rule)
- [Build scenarios](#build-scenarios)
- [Train](#train)
- [Evaluate](#evaluate)
- [Compare rules and networks](#compare-rules-and-networks)
- [Workspace](#workspace)
- [Real surroundings](#real-surroundings)
- [Project page](#project-page)
- [Tests](#tests)
- [Diagnostics and older commands](#diagnostics-and-older-commands)

## Before you start

- Run everything from the root of the repository, with the Python of the [installation](GETTING_STARTED.md#2-install-the-simulator). The `rl` extra adds PyTorch, and `terrain` adds Rasterio for heights and imagery.
- `runs/` and `data/` are ignored by Git. The scenarios, imagery and weights behind the results are there and are not published: [REPRODUCING.md](REPRODUCING.md) lists them.
- Folders written by a command must be new or empty. A command either finishes or leaves nothing behind, and refuses an `--output` that is one of the files it reads, also through a link.
- `python -m pandion.<name> --help` lists every option. The short names below stand for:

| Name | Folder of the main configuration |
|---|---|
| `FAMILY` | `runs/geographic-multi-ignition-family-d73-20261006` |
| `IMAGERY` | `runs/geographic-imagery-s2-d73-px4-20261006` |
| `MAPS` | `runs/geographic-free-water-20261126`, which also holds the weights `v1.pt`, `v2.pt`, `v3.pt` and the report `v1.json` |

## Fly a rule

```sh
python -m pandion.geographic_integrated SCENARIO.json --policy finish_limited_heuristic --output runs/replay.json
python -m pandion.geographic_benchmark SCENARIO.json --output runs/benchmark.json
python -m pandion.viewer runs/replay.json --output runs/viewer.html
```

| `--policy` | Rule |
|---|---|
| `no_intervention`, `random_valid` | Nobody flies; any allowed order at random |
| `heuristic` | Where the wind pushes the fire most |
| `containment_heuristic` | Also counts the fuel ahead and the trip to the water |
| `hold_aware_heuristic` | The downwind one, and knows what water can hold (D-83) |
| `blind_hold_aware_heuristic` | The fair rule: untreated cells first, then the weakest flames (D-95, D-96) |
| `finish_urgent_heuristic`, `finish_dimmest_heuristic` | Burning cells only, and a started cell before a new one (D-131) |
| `finish_limited_heuristic` | The first of those two, leaving for last a cell still alight after three drops (D-146) |

The three `finish_*` rules need `water_model.burning_cells` in the scenario; without it they fly the fair rule. `--observation-mode scheduled` delivers reports late. The benchmark flies the simple controllers on one scenario.

## Build scenarios

The chain goes from Copernicus maps to scenarios with several small fires and changing wind. Each step reads the folder of the one before:

```sh
python -m pandion.cems_catalog list
python -m pandion.cems_catalog fetch --activation EMSR578              # one for each fire
python -m pandion.cems_catalog fetch-landcover --activation EMSR921    # fires from 2023 on: fuel from CORINE 2018
python -m pandion.geographic_family --raw-dir data/raw/cems --output-dir runs/base --extra-development all
python -m pandion.terrain_acquire --scenarios-dir runs/base --output-dir data/raw/terrain
python -m pandion.environment_family --scenarios-dir runs/base --terrain-dir data/raw/terrain --output-dir runs/environment
python -m pandion.multi_ignition_family --scenarios-dir runs/environment --output-dir runs/family --seed 0
python -m pandion.imagery_acquire runs/family data/raw/imagery-px8
python -m pandion.imagery_acquire data/raw/imagery-px8 data/raw/imagery-px4 --downsample 2
```

- **Downloads.** Only `fetch`, `fetch-landcover`, `terrain_acquire` and `imagery_acquire` use the network. Every package is checked against its recorded SHA-256. The CORINE service has answered 403 since 2026-12-24: [read it from a local file](NEW_FIRES.md#corine-from-a-local-file).
- **Which fires.** `--extra-development all` takes every development fire of the catalogue, today with the areas of D-153 and D-155. To repeat an older family, name its fires instead. The four base fires EMSR578, EMSR590, EMSR592 and EMSR600 are always required. `--activations` limits terrain and imagery to some fires.
- **Processes.** `geographic_family` builds the fires in several processes: one per 4 GiB of memory, at most 4, because a build can take 1.4 GiB. `--workers 1` builds them one at a time. The files are the same.
- **Corrected physics.** `multi_ignition_family --corrected --min-candidates 100` writes the corrections of D-129 and refuses an area with fewer than 100 cells where a fire can start.
- **Recorded families.** Today's generator draws other foci and wind than the one of October, so this chain does not give the published files. The corrected copy of those same cases is made by [experiments/corrected-family](../experiments/corrected-family/README.md), and the new areas by [experiments/new-fires](NEW_FIRES.md#cases-of-the-corrected-family-2026-12-25). How each older family was built is in [history](history/FIRST_REAL_FAMILIES.md).
- **Weather.** Without `--weather-audit` and `--pilot-scenario` every fire has invented weather. With them, EMSR578 uses its [measured station](ENVIRONMENT_INTEGRATION.md#weather).
- **Imagery** searches from 89 to 14 days before the activation; `--margin-days` and `--window-days` change it.
- **Invented maps** for trying things without data: `python -m pandion.geographic_family --synthetic --output-dir runs/synthetic-family`. The other builders and the training accept them with `--synthetic`.
- **Limits.** `--num-dev` is at most 1,000 per fire, and each scenario of the environment family gives at most 50 children per split.

## Train

One seed of the main configuration:

```sh
experiments/headline-d107/train.sh 42
STATE=runs/my-training/seed42.state OUT=runs/my-training experiments/headline-d107/train.sh 42   # can go on after a stop
```

The script sets every option of `pandion.geographic_ppo` and explains its variables at the top (`UPDATES`, `HOLDOUT`, `EXCLUDE`, `MAPS`, `EXTRA`). A quick check that training works, on invented maps:

```sh
python -m pandion.geographic_ppo --smoke --synthetic --scenarios-dir runs/synthetic-family
```

The [corrected training launcher](../experiments/corrected-family/README.md#inputs-for-training) sets the state file and requires an explicit update count. `EXTRA` adds options to it: the [command of the latest training](NEXT_TRAINING.md#step-8-in-detail) is an example.

### Options, by what they change

| Options | Effect |
|---|---|
| `--select --candidates N --eval-every N` | Fly the selection fires every N updates and keep the best weights (D-66). `--train` only trains |
| `--keep-last-evaluations K` | With `--select`, `--eval-every` and `--checkpoint`, also keep the weights of the last K evaluations, the final one included, in `<checkpoint>.update<N>` (`<checkpoint>.seed<S>.update<N>` with several candidates). The selection report lists their names and hashes. A `--state` file holds them too, so they are written again after an interruption. [The corrected launcher](../experiments/corrected-family/train.sh) keeps three |
| `--selection-activations`, `--holdout-activation`, `--exclude-activations` | Fires that choose the weights (D-84), fire left out and flown at the end (D-68), fires left out and not flown (D-126) |
| `--selection-reference` | With `--select` and explicit `--selection-activations`, report `finish_limited_heuristic` on those same cases |
| `--input-mode image --imagery-dir DIR --thermal --measured-intensity` | Image, thermal band and brightness (D-52, D-58, D-97). `--input-mode cells` is the version without the image |
| `--learned-speed`, `--learned-hold`, `--learned-burn` | The three learned maps (D-92, D-98, D-100) |
| `--action-mode frontier --action-features --action-skip` | One drop action per candidate cell, with what is known of it (D-82, D-101, D-104). `parametric`, `spatial` and `tactical` are older |
| `--target-state` | With `--action-features`, add to each drop four values of the cell that gets the water: how hot it looks, how long it has burned, its distance to the aircraft and the drops on it ([inputs](ARCHITECTURE.md#the-network)). Off unless asked for; [the corrected launcher](../experiments/corrected-family/train.sh) asks for it |
| `--drop-distances`, `--slot-features` | Only for `parametric` actions: drops ahead of the front (D-79) and averages of each front (D-65) |
| `--fleet-size 2 --water-on-burning --drop-cap none` | Fleet and water of the main configuration (D-62, D-105, D-107) |
| `--team separate`, `--blind-team` | [One network per aircraft, or inputs that hide the other one](#teams) (D-137) |
| `--vine-states 4 --vine-actions 4` | Branched advantages (D-85). They need `--gamma 1.0` and `--rollout-envs 1`. `--vine-states 999` tries out every decision, as the next trainings do (D-171). `--vine-weighting remaining` (D-88) and `--vine-allocation growth` (D-89) were tried and did not help |
| `--reward-reference heuristic` | Reward as hectares saved over a rule in the same scenario (D-81) |
| `--vary-weather`, `--new-fires` | Another synthetic wind and other moisture (D-169), and fires that start elsewhere on the map (D-170), in each training episode. Selection and test fires do not change |
| `--vine-even-actions N`, `--vine-lucks N`, `--value-coef` | Also try orders drawn evenly, follow each order several times, and the weight of the value error (D-170). They [did not help](../experiments/practice/README.md#orders-that-the-networks-would-not-take-2026-12-28) |
| `--augment`, `--scenario-weights FILE.json` | Turned and mirrored copies (D-65); fires drawn with other weights (D-103) |
| `--ppo-epochs`, `--minibatches`, `--gae-lambda`, `--target-kl`, `--entropy-coef`, `--entropy-coef-final`, `--reward-scaling`, `--lr` | The learning itself. The defaults are an older single-step update; the script sets the ones used |
| `--device mps` | `cpu`, `mps`, `cuda` or `auto` |
| `--rollout-workers N`, `--skip-forced` | Processes that fly episodes, and no query when only one order is possible (D-64) |

`--rollout-envs N` above 1 is a second way of collecting, with decisions in batches (D-71). It does not work with branches. [TRAINING_PERFORMANCE.md](TRAINING_PERFORMANCE.md) has the measurements. On macOS, `caffeinate -i` before a long command keeps the computer awake.

### Going on after a stop

For an interruptible training run, add `--state PATH --continue-state` to the training command. It starts fresh if the state file is missing and otherwise resumes after the last saved update, using the original total `--updates`. The trainer saves atomically before the first update, after each update by default, and at the end of each candidate. Set `--state-every N` to save less often between those points.

Reuse the same training options, input files, code and numeric runtime. The state includes the optimizer, random generators and selection history. Reports record the candidate index (starting at 0) and update of each recorded continuation. Bit-for-bit continuation is tested on CPU. Accelerator execution can be nondeterministic; one short check on Apple's GPU (three updates with the D-107 options, stopped after the first) gave the same weights as the run in one go. `experiments/headline-d107/train.sh` accepts the file in `STATE`.

A mismatch is refused with a list of what differs. An existing state is never overwritten without `--continue-state`. With `--state`, a non-finite loss or gradient, a full disk, a dead rollout worker or exhausted memory stops the run with a message and leaves the last complete state in place. For the D-107 network the state takes 4.3 MB and about 10 ms per save on CPU.

`--resume FILE` is another thing: it loads weights and starts with a new optimizer.

### Teams

With a fleet, `--team separate` gives each aircraft a network of its own instead of one that flies them all, and `--blind-team` takes the other aircraft out of the inputs: every input has the value of a flight without others. Both need `--fleet-size` of two or more, image or cells inputs and parametric or frontier actions. In a recurrent team each network has its own memory, which advances only when its aircraft decides. `--blind-team` with a single network also needs `--feedforward`, because one shared memory would still know what the other aircraft did. The simulator goes on refusing a drop that overlaps the one another aircraft is flying to, for every controller: that is a rule of the airspace, and a blind network meets it as orders it cannot choose. Water already dropped stays on the map. Reports record both options, and a policy loaded from its report flies with them. [experiments/teams](../experiments/teams/README.md) compares the three configurations with one recipe.

### Learned maps

`experiments/generalisation/run_maps.sh` collects flights and fits the three maps, leaving out the fires of a fold. How they were checked is in [GENERALISATION_PLAN.md](GENERALISATION_PLAN.md#rehearsal-2026-12-24).

## Evaluate

The main configuration, from the recorded weights ([what it needs](REPRODUCING.md#main-configuration-d-107)):

```sh
RUNS=runs WORKERS=9 experiments/headline-d107/evaluate.sh
```

`experiments/headline-d85/evaluate.sh` does the same for the earlier D-85 table. Both use this command, which works with any weights:

`python -m pandion.headline_eval evaluate --report REPORT.json --scenarios-dir FAMILY --imagery-dir IMAGERY --checkpoint LABEL=PATH [...] --output EVAL.json` scores checkpoints deterministically against `heuristic`, `hold_aware_heuristic` and `no_intervention` on the report's held-out activation and on a seeded development sample (`--sample 120 --sample-seed 0`), with paired 95 % bootstrap intervals. `python -m pandion.headline_eval summarize --evaluation EVAL.json --policy NAME=L1,L2,L3 [--pair A B] --output SUMMARY.json` averages seeds per scenario before the bootstrap.

Options for `evaluate`: `--reference NAME=POLICY[:burning_only]` flies one more rule (repeatable), `--validation-activation ACTIVATION ...` adds validation incidents to the held-out set, and `--learned-dir DIR` looks for the learned maps named in the report in another folder. Options for `summarize`: `--reference NAME` chooses the rules to compare with (repeatable), `--blocks` adds intervals that resample whole mapped areas, and `--seed-intervals`, with `--blocks`, adds others that resample the training seeds as well. `--few-blocks`, also with `--blocks`, adds a t interval and an exact sign-flip test, which suit about ten areas better than the bootstrap.

Importing Pandion defaults OpenBLAS to one thread when both `OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS` are unset. Set `OPENBLAS_NUM_THREADS` explicitly for a different limit, before starting Python if NumPy is imported first.

One set of weights on one split, without comparisons:

```sh
python -m pandion.geographic_ppo --eval --split development --scenarios-dir FAMILY --imagery-dir IMAGERY --checkpoint MODEL.pt --training-report MODEL.json --output runs/evaluation.json
```

**Tests that open once.** `python -m pandion.reserved_test` rehearses, opens (once) and scores the reserved test: see [RESERVED_TEST.md](RESERVED_TEST.md#commands). `python -m pandion.final_test` does the same for the [final test](../experiments/final-test/README.md) on 22 areas. Its recipe is committed and rehearsed; the test is not open (2026-12-29).

**Folds.** `python -m pandion.fold_report RUN_DIR [RUN_DIR ...] --output report.json` joins trainings that each left fires out, and refuses reports that are not comparable ([rules](RESEARCH_WORKFLOWS.md#comparable-reports)).

### Fleet and conditions

`python -m pandion.fleet_metrics --report REPORT.json --learned-dir DIR --scenarios-dir FAMILY --imagery-dir IMAGERY [--checkpoint LABEL=PATH ...] [--reference NAME=POLICY[:burning_only] ...] --output FLEET.json` flies the development scenarios and measures what each aircraft does ([definitions](EVALUATION.md#per-aircraft-activity)). It only accepts the development split. `--exclude-activations ID ...` leaves whole incidents out, `--limit N` takes an evenly spaced sample, and `--workers N` flies in parallel. `--variant NAME` changes the fleet for networks and rules alike (`pandion.fleet_variants`): both aircraft start at the base (`both_from_base`) or at the water (`both_from_water`), fly at 75 % or 125 % of the speed (`slow`, `fast`), take twice as long to refill (`slow_refill`), or the second one is lost at the start, after 10 or after 30 minutes (`lose_second_at_start`, `lose_second_10min`, `lose_second_30min`). It also accepts the stress tests of `pandion.stress_variants` (D-130): drops that fail (`drops_fail_10`, `drops_fail_20`, `drops_fail_30`), stronger wind (`wind_x1.25`, `wind_x1.5`) and drier dead fuel (`dry_x0.75`, `dry_x0.5`).

An aircraft that is lost during a mission finishes it first. The fleet metrics count its time as mission time up to the end of that mission and as lost time from then on.

## Compare rules and networks

These read recorded flights that are not published. The page of each experiment has its protocol and the rest of its commands.

Compare the frozen rules with recorded network flights using this command. It flies the unseen fires and prints the tables. For the other fires it reads `direct`, `finish_urgent_heuristic` and `finish_dimmest_heuristic`, flown before into the same `FOLDER` with `experiments.rules.fly` for `design`, `confirmation` and `selection`. `RUNS` holds the recorded flights of the networks, which are not published yet.

```sh
python -m experiments.rules.against_networks --runs RUNS --out FOLDER
```

The next command flies `finish_limited_heuristic` (D-146) once on the selection and unseen fires; it needs `CRITERION.md` in `FOLDER`. With `training` in place of `test` it checks the rule against the variant it comes from, and with `report` it prints the tables again.

```sh
python -m experiments.rules.limited test --runs RUNS --out FOLDER
```

Each rule file must contain the expected scenarios once each, with matching order across rules. The unseen cache must match the recorded unseen scenario IDs. Fresh unseen flights are checked before writing the cache atomically. The intervals use 10,000 bootstrap draws, resampling mapped areas for the unseen set and activations for the development sets.

`python -m experiments.joint-decision.summarize FLIGHTS.json [--reference NAME=ROWS.json:FIELD ...]` compares teams flown on the same scenarios. It reports the mean of the three solo networks when all three flew, compares a turned network with its solo flight when both are available, and uses any supplied references. A file with no available comparison produces an error. The experiment behind it, the three networks deciding together, stopped after 38 of its 312 scenarios and has no result.

| Question | Command |
|---|---|
| Which kinds of fire are difficult, and who does better? | `python experiments/fire-types/analyse.py --runs runs --table runs/fire-types/scenarios.csv` |
| What do the networks do at each drop? | `python -m experiments.what-networks-do.describe` |
| Do they lose area by waiting? | `python -m experiments.what-networks-do.waits` |
| Do two different networks work together? | `python -m experiments.teams.crossplay` |
| How much less could burn? | [experiments/ceiling](../experiments/ceiling/README.md#run-the-experiment) |

## Workspace

One offline page with the scenarios of a family, their replays and their maps:

```sh
python -m pandion.workspace --scenarios-dir FAMILY --output-dir runs/workspace
python -m pandion.workspace --scenarios-dir FAMILY --output-dir runs/workspace-policy --checkpoint MAPS/v1.pt --training-report MAPS/v1.json --imagery-dir IMAGERY --scenario geographic-dev-emsr837_aoi07-06-mf00
```

By default it flies three simple rules on the first two development cases and shows the rest as maps. `--episodes N` changes how many, and 0 draws only maps. Validation and reserved cases never fly here.

- `--scenario ID` (repeatable) flies exactly those held-out cases. With `--checkpoint`, a case that the network trained on or was selected with is refused.
- `--folds-dir` replaces `--checkpoint` when each fold has its own weights: every held-out case flies with the network that did not see it, and `--episodes` counts per fold.
- Keep weights with their report. Old reports that do not say `skip_forced` need it by hand ([how](RESEARCH_WORKFLOWS.md#weights-and-their-report)).
- Rules fly with the fleet and the water of the network they are compared with.
- An invented family (`runs/synthetic-family`) needs `--synthetic`.

Open `index.html` in the folder, or serve it with `python3 -m http.server 8000 --bind 127.0.0.1 --directory runs/workspace`. `pandion.viewer` makes the same page from one or more replay JSON files. Open the generated HTML in your browser.

### What the page shows

The page has a Three.js map, a header with the scenario and policy selectors, a timeline, and a side panel with three figures for the selected time (burned area, active fire, water dropped). **Details** opens the rest: burned area over time for every policy, the current decision, the fleet, the decision list, a terrain profile and the episode totals. **3D map**, **Comparison**, **Conditions** and **Data and models** are separate views that keep the selected scenario and time.

The scene draws the DEM as a lit mesh on a base with side walls and a reference floor that extends beyond the modelled grid, so refill positions outside the crop remain visible; [Real surroundings](#real-surroundings) replaces that base with the actual landscape where it has been downloaded. **Map key**, closed on load, holds the display options. **Color** offers fuel, elevation, slope and, when the bundle includes D-50 imagery, **Sentinel-2 imagery** (the default): the pre-fire true-colour image of that grid with a light hillshade, for display only. Add it with `python3 -m pandion.viewer REPLAY.json --imagery runs/geographic-imagery-s2-20261002`, or with `--imagery-dir` in `pandion.workspace`. `--display-imagery-dir` (repeatable) supplies images used only for drawing and takes precedence, so the viewer can show 12.5 m pixels while the policy reads the 25 m array it was trained on. A replay receives an image only when a manifest records exactly its grid size, cell size, origin and CRS, and the array hash must match; the map shows the Copernicus attribution and **Data and models** the acquisition date, scene count and hash.

At the selected time the map shows burned cells as a scar tinted over the terrain (warm for cells reached in the last 10 minutes, ash afterwards), the active fire as a glowing line where cells still burning touch burnable cells the fire has not reached, delivered detections as dashed outlines, and drop-treated cells. The active fire is the reached cells whose recorded end of burning has not come. A replay without those times shows an estimated front instead: reached cells with at least one burnable 4-neighbour not yet reached. The halo around that line is blurred once for the whole line, not once for each cell edge: on a development fire with 135 edges on the fire line (EMSR597), one repaint took 2.1 s with a blur for each edge and 22 ms with one blur (headless Chrome, Intel Iris 655 graphics, 27 December 2026). **State** switches between everything combined, simulator truth, only what the controller saw, or historical mapping. Learned-policy replays record the observation delivered at each decision, as the baselines do; replays built before 2026-12-22 lack it and must be rebuilt. The smoke is a visual effect and is not simulated.

The aircraft is a stylised amphibious tanker (CL-415 reference, 6,137 L tank), labelled `PN-01`, `PN-02`, that follows the recorded horizontal track, interpolated linearly between samples. A short water curtain plays after each recorded drop. Altitude and symbol size are display choices, not replay data. The camera buttons are **3D**, **Top** (orthographic, north up), **Aircraft** (follows the unit selected in the fleet panel; while it is outside the mapped area the view stays on the terrain and says so) and **Front** (centres the active front). Drag to orbit, right-drag or Shift-drag to pan, wheel to zoom, double-click to centre a point; with the map focused, arrow keys or WASD pan, +/− zoom, Home resets and Space plays. **Terrain** sets vertical exaggeration (1×, 1.5×, 2×, 3×; default 1.5×); the active factor is always shown on the map, at every window width, and the physics uses unexaggerated heights. The displayed surface interpolates cell-corner heights (Catmull-Rom) without adding physical resolution. Without WebGL, a message appears and a 2D map with pan and zoom remains available.

Every controller keeps one colour in all charts and labels. The current decision and its highlight in the list follow the selected aircraft. The cell tooltip reports coordinates, fuel, elevation and slope; the observation state does not expose simulator arrival times. Initial burned area is a cumulative footprint, not active flames.

**Conditions** follows the selected time: elevation range, UTC time, wind, temperature, relative humidity, interval rain and estimated dead-fuel moisture, plus weather already delivered to the controller. **Comparison** shows two policies of the same scenario with a shared clock and camera. The maps are side by side on desktop and stacked on phones. A table shows their burned area now and at the end. Shorter episodes keep their final state. **Policy** selects the primary episode and **Compare with** the reference; clicking a panel title swaps them. Scenarios with a single episode say so. **Data and models** records source, assumptions, training provenance and the display conventions above. The page is an offline replay inspector; it adds no simulation or policy capabilities. [Three.js r128, its OrbitControls and the MIT license](../pandion/viewer_assets/vendor/README.md) are embedded in it, with no runtime CDN dependency.

In the replay, **Map key** explains the colors and switches layers. **Jump to drop** pauses at a recorded release for the selected policy and selects the aircraft that dropped the water. The aircraft panel shows the latest issued order, the flight phase, and the last drop. The target and the reported fire cells give context for the order. Replays do not give a reason for choosing a particular target.

**First spread** is the first recorded arrival in a new cell after time zero. **Comparison** states the final area difference when both runs end at the same time and both totals are available. With the 3D map focused, use the arrows to pan and Shift + arrows to orbit. System reduced motion turns off animated effects and camera easing.

Replays from before geographic replay 0.2 have to be made again: they lack the size of the cells and the arrival times.

## Real surroundings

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

Repeat `--landscape` to put several places in one page. Replays on exactly that grid are then drawn inside the real landscape, at true scale, with daylight, haze, trees, flames and smoke. This adds about 11 MB to the page per place. The figures and controls appear while the map says “Loading the landscape…”. After about 1.2 seconds, or as soon as you play or move the map, the viewer can show a labelled terrain preview. The full landscape appears once its textures and trees are ready. The viewer keeps your choices and playback. The view may rise a little where the real ground is higher. If the file is cut off or the photos fail to load, the terrain model stays available with a message. Check the flight dates printed by the command. A photograph taken after the fire already shows the burn.

The landscape is for display only. The simulator keeps its 100 m cells and its own elevations, and the fire cannot leave the dashed **Simulated area**. The recorded cells decide where the fire is; the smooth outline, flames, smoke and trees are illustrative. For the five published Plasencia episodes, sampled every five minutes, the drawn outline covers within 4 % of the recorded area from 16 ha upwards, and about 1 ha more than recorded when the fire is 5 to 10 ha. **Exact cells** in **Map key** draws the simulated cells, and every figure on the page comes from them.

## Project page

`site/` shows one held-out scenario of the main configuration (D-107), first seed (42):

```sh
python3 -m pandion.workspace --scenarios-dir runs/geographic-multi-ignition-family-d73-20261006 --checkpoint runs/geographic-free-water-20261126/v1.pt --training-report runs/geographic-free-water-20261126/v1.json --output-dir runs/workspace-site --imagery-dir runs/geographic-imagery-s2-d73-px4-20261006 --display-imagery-dir runs/geographic-imagery-s2-d73-new-20261006 --scenario geographic-dev-emsr837_aoi07-06-mf00
python3 site/extract_episode.py runs/workspace-site/index.html data/raw/ign-context-plasencia-20261222
node site/render_media.cjs
node site/render_readme.cjs
```

The extractor requires an HTML file with an embedded replay bundle.

The run is inference only. It must give 141 ha for the policy, 152 ha for the fair rule (`blind_hold_aware_heuristic`, same observation without the learned maps) and 336 ha without aircraft. On this fire seed 44 also gives 141 ha and seed 43 gives 152 ha, a tie with the rule; the page says so.

`render_media.cjs` records the page's videos and posters (`site/media/`, about 7 MB) from `site/viewer.html`. It needs Playwright, ffmpeg and a computer with a graphics card; `--still SECONDS` writes one picture to check a camera. Each video position stands for one episode time, so the hectares on the page are counted from the recorded cells at the frame shown. If a clip's times change, change them in `site/landing.js` too; `tests/site_browser.cjs` compares both. `render_readme.cjs` then records the README animation from the finished page, and its viewer picture (`docs/assets/viewer-3d.jpg`). The page's replay is copied from the viewer, not recomputed. To see the page, run `python3 -m http.server 8000 --bind 127.0.0.1 --directory site` and open `http://127.0.0.1:8000/`.

The page streams the hero clip and then fetches the three comparison clips whole, which makes them seekable on servers without byte ranges. The three do not wait for a hero that fails, receives no new video for 5 s or is off the screen, nor when the reader has reached them. `tests/site_browser.cjs` checks this.

## Tests

```sh
python tests/run.py                   # every check: lint (ruff 0.6.9, as in GitHub), then every test
python tests/run.py --without-torch   # as the unit job in GitHub, where PyTorch cannot be imported
python tests/run.py --jobs 2 -v       # fewer processes, one line per test

# The tests are those of `python -m unittest discover -s tests`, run in separate processes with one
# numerical thread each. A test that reports no result, or a process that dies, fails the run.
```

GitHub Actions runs on pull requests and on pushes to `main`. A new commit on a pull request stops its older run. For changes limited to Markdown, the `unit` job checks documentation, published folds and the model card command. For other changes, deletions, or an unknown comparison, all three jobs run their usual checks. The `unit` job checks the standard-fuel path. The `unit-rl` job also installs CPU PyTorch and requires its import before running the suite. Tests that need a downloaded external source skip when the audited file is absent.

The legacy synthetic PPO selection tests fly two validation cases and check the checkpoint and paired scores. A separate test checks the full validation size. The synthetic challenge and discrimination tests check policy quality using the flights already written by their reports.

The standalone browser checks use temporary deterministic fixtures and the bundled project page. They require Node, Playwright and Chromium. Install Playwright in a scratch directory and add its `node_modules` to `NODE_PATH` when running the commands below from the repository root. The project-page check defaults to Google Chrome for H.264 playback. Set `PANDION_CHROMIUM_EXECUTABLE` to use another compatible browser build.

```sh
PANDION_PYTHON=.venv/bin/python node tests/viewer_browser.cjs
PANDION_PYTHON=.venv/bin/python node tests/scene_browser.cjs
PANDION_PYTHON=.venv/bin/python node tests/landscape_browser.cjs
node tests/site_browser.cjs
```

The viewer checks cover live fire and fleet state, water release timing, aircraft loss, very short and no-drop replays, comparison across different horizons, the camera and layer controls, and a forced WebGL-disabled fallback. The page check covers video timing, keyboard and touch controls, reduced motion, missing videos and offline playback at widths from 390 to 1920 px. The 3D checks use headless SwiftShader and step the frames themselves (`tests/browser_helpers.cjs`) and wait up to two minutes for each action; on a computer with no free processor they can still run out of time. Rendering times and pixels vary across platforms. These checks establish interface behavior only.

The viewer keeps two things between frames: the fire raster of a real-surroundings scene, where only the pixels beside a cell that changed are computed again, and one number formatter for each number of decimals. `node tests/viewer_drawing.cjs` (Node only, also run by the unit tests when Node is installed) checks that both give the same bytes and text as computing everything anew. On the three EMSR913 development replays of 40 × 40 cells, on a 4-core Intel i5 laptop, updating the raster while playing took a median of 6 ms instead of 21 ms. A page built before this change, including the published one, gets it when rebuilt.

## Diagnostics and older commands

| Command | What it does |
|---|---|
| `python -m pandion.water_sensitivity FAMILY/development --output runs/water.json --scenarios 64 --seed 7 --workers 6` | Repeats the rules with other water limits (D-74, D-76, D-78) |
| `python -m pandion.experiment_catalog RUN_DIR --output runs/catalog.json --html runs/catalog.html` | [Index of reports, weights and replays](RESEARCH_WORKFLOWS.md#catalogue-of-experiments) |
| `python -m pandion.cems_catalog build --activation EMSR578 --output runs/base.json` | The full map of one fire |
| `python -m pandion.emsr578 fetch`, then `python -m pandion.emsr578 report --output runs/emsr578-aoi01.json` | Observed perimeters of one fire, [which do not validate the model](history/VALIDATION_EMSR578.md) |
| `python -m pandion.annaburroo --output runs/annaburroo.json`, then `python -m pandion.annaburroo_compare --output runs/annaburroo-fm1.json` | The first spread formula [against grass fires](history/VALIDATION_ANNABURROO.md) |

The commands of the simulators on invented maps (`pandion.integrated`, `pandion.ppo` and others) are in [history](history/SYNTHETIC_SIMULATORS.md#commands), and those of the first fire studied in [PILOT_ENVIRONMENT.md](history/PILOT_ENVIRONMENT.md).
