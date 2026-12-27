# The corrected training fires

Does the order between the rules change with the corrected physics?

Compare the same training cases under both sets of physics, with the frozen rules, two aircraft and free water. Resample whole Copernicus activations for paired 95% intervals. Nothing is tuned.

## The paired cases

The October family is `geographic-multi-ignition-family-d73-20261006`, made from `geographic-environment-family-d73-20261006`. The current generator seeds the draw from the content of the parent. It draws different foci and wind for these same parents, so its documented command cannot reproduce this family. `build.py` checks the October manifest, the original case hashes and their parent hashes, then applies the corrections to the recorded cases. [Generator usage](../../docs/USAGE.md#build-scenarios)

The changed fields are `fire.spread_distance` (now `along_slope`), `water_model.record_held_burning_drops` (now true), `provenance.corrected_family`, `provenance.original_scenario_hash`, `provenance.ignition_candidate_count` and `scenario_hash`. When the original case has no water model, the added field is stored in a new `water_model` object. The alteration is paired by scenario ID and preserves the original seeds, foci, wind, grids and splits.

| Split | October mapped areas retained | Cases |
|---|---:|---:|
| Development | 40 | 1,280 |
| Validation | 1 | 24 |
| Reserved | 2 | 24 |

EMSR837 AOI17 and EMSR881 each lose 32 cases because they have 21 and 73 eligible starting cells per parent, respectively. Whether they enter is not decided (2026-12-26). The minimum over retained October areas is 148. There are 32 cases per development area, 24 in validation and 12 per reserved area.

Commit `acd6186` changed which land cover is eligible for ignition. Of the 4,173 October foci in 1,392 cases across 45 areas, including the two excluded areas, zero failed today's eligibility rule. The list of affected cases is empty, so the eligible-foci-only comparison gives the same numbers.

The separate EMSR678 AOI01 and EMSR812 AOI01 training folder adds 64 cases and has the same family (`nightjar-geographic-multi-ignition-family-0.2`) and scenario (`nightjar-geographic-scenario-0.2`) schemas. Their experimental seed is 0. The two areas have 415 and 300 eligible starting cells per parent, respectively. Both sets have compatible split entries and disjoint IDs and seeds. The October images still match the 43 retained area grids, and the 64 new cases match their own images. The [joined inputs](#inputs-for-training) add both sets of new training areas before the learned maps are fitted again.

## Flights

The paired sample has 896 October cases in 28 mapped areas after excluding EMSR837 and the four selection activations (EMSR719, EMSR632, EMSR892 and EMSR457). It also has all 64 cases from the two new training areas. Validation, reserved and final-test fires were not flown. Each flight used two aircraft and free water on burning cells without a stacking cap. Direct attack used burning targets only. Both finishing rules and the fair rule used their recorded target settings.

October old-physics areas came from `water-free-20261126/results.json` (no aircraft), `rules-20261225/{design,confirmation}` (direct, fair and urgent) and `rules-limited-20261225/training.json` (limited). The recorded no-aircraft run used the water-off configuration and made zero drops. For the new areas, the old-physics counterpart was flown with the two corrected simulator options removed.

The 95% intervals resample whole Copernicus activations while keeping paired cases together (10,000 draws, seed 0). The simulator uses the recorded grids and forcing. Cases from the same activation share a bootstrap draw.

## Results

The order by mean burned area stayed the same. Finish limited burned the least, followed by finish urgent, direct attack and the fair rule. The 960 paired cases cover 30 mapped areas and 25 activations.

| Controller | Old (ha) | Corrected (ha) | Change (ha) |
|---|---:|---:|---:|
| No aircraft | 63.82 | 61.87 | −1.95 |
| Finish limited | 46.58 | 45.12 | −1.46 |
| Finish urgent | 46.84 | 45.39 | −1.45 |
| Direct attack | 49.06 | 47.42 | −1.63 |
| Fair rule | 52.76 | 51.20 | −1.57 |

| Paired difference | Old (ha) | Corrected (ha) | Change in difference (ha) |
|---|---:|---:|---:|
| Finish limited − finish urgent | −0.26 [−0.46, −0.09] | −0.27 [−0.47, −0.11] | −0.01 [−0.04, +0.02] |
| Finish limited − direct attack | −2.48 [−3.65, −1.55] | −2.31 [−3.43, −1.42] | +0.17 [+0.06, +0.33] |
| Finish limited − fair rule | −6.18 [−7.96, −4.60] | −6.08 [−7.82, −4.54] | +0.10 [−0.01, +0.21] |
| Finish urgent − direct attack | −2.22 [−3.36, −1.33] | −2.03 [−3.13, −1.19] | +0.18 [+0.06, +0.34] |
| Finish urgent − fair rule | −5.92 [−7.66, −4.41] | −5.81 [−7.50, −4.34] | +0.12 [+0.00, +0.22] |
| Fair rule − direct attack | +3.71 [+2.80, +4.71] | +3.77 [+2.85, +4.82] | +0.07 [−0.08, +0.30] |

Without aircraft, 537 old-physics cases and 531 corrected cases grew by more than 10 ha. In the 64 new training cases, 47 crossed that threshold under each physics setting, and the rule order also stayed the same.

EMSR458 had the largest change for each controller, a reduction of 10.09 to 12.66 ha in mean area. EMSR704 and EMSR375 had the next largest changes for every controller. Without aircraft, their mean areas fell by 7.00 and 5.44 ha, respectively. The per-controller area changes and the full two-area comparison are in `flights/summary.md`.

## Reproduction

Set `RUNS` to the input runs directory and `PYTHON` to the repository environment's Python. Run from the repository root. Start with a new output directory.

```sh
export PYTHONPATH=. OMP_NUM_THREADS=1
OUT="$RUNS/corrected-family-20261226"
SRC="$RUNS/geographic-multi-ignition-family-d73-20261006"
PARENTS="$RUNS/geographic-environment-family-d73-20261006"
IMAGES="$RUNS/geographic-imagery-s2-d73-px4-20261006"
NEW_IMAGES="$RUNS/new-fires-20261224/images-20261225/px4"

taskpolicy -b nice -n 19 "$PYTHON" experiments/corrected-family/build.py \
  --source "$SRC" --parents "$PARENTS" --out "$OUT/family-staged" \
  --exclude-areas EMSR837_AOI17 EMSR881
taskpolicy -b nice -n 19 "$PYTHON" experiments/corrected-family/check.py \
  --runs "$RUNS" --family "$OUT/family-staged" --images "$IMAGES" \
  --new-images "$NEW_IMAGES" --out "$OUT/check.json"
mv "$OUT/family-staged" "$OUT/family"

taskpolicy -b nice -n 19 "$PYTHON" -u experiments/corrected-family/fly.py \
  --runs "$RUNS" --family "$OUT/family" --out "$OUT/flights" --probe
taskpolicy -b nice -n 19 "$PYTHON" -u experiments/corrected-family/fly.py \
  --runs "$RUNS" --family "$OUT/family" --out "$OUT/flights" --shards 2 --shard 0 &
taskpolicy -b nice -n 19 "$PYTHON" -u experiments/corrected-family/fly.py \
  --runs "$RUNS" --family "$OUT/family" --out "$OUT/flights" --shards 2 --shard 1 &
wait
taskpolicy -b nice -n 19 "$PYTHON" experiments/corrected-family/summarize.py \
  --flights "$OUT/flights" --check "$OUT/check.json"
taskpolicy -b nice -n 19 "$PYTHON" -m unittest discover -s tests
taskpolicy -b nice -n 19 "$PYTHON" -m unittest discover -s tests -p test_corrected_family.py
taskpolicy -b nice -n 19 "$PYTHON" -m unittest discover -s tests -p test_documentation.py
```

The check records manifest digests, counts by split and area, eligible start cells and the October foci audit in `check.json`. The output under `flights` records per-case hectares, original and corrected hashes, the source of each old result, initial hectares, and the paired summary.

The simulator and controllers are from `a2c7ad0`. The run used Python 3.12.8, NumPy 1.26.4 and Pyretechnics 2026.8.10 on arm64 macOS 26.6.2. The family build took 37.91 s and used 154 MiB of disk space. The 60-case timing probe took 153.28 s and projected 36.2 minutes of flight time on one low-priority process.

The staged family check took 34.96 s. Repeating the check with `--family "$OUT/family"` took 41.78 s. The first 480-case shard ran for 34 min 29 s including a 10 min 14 s pause while the full suite used subprocesses. The second shard took 1,431.16 s and the summary took 8.65 s. The full suite ran 962 tests with four skipped in 964.20 s wall time. The focused runs passed five experiment tests in 5.89 s and seven documentation tests in 6.70 s.

## Do the networks keep their place?

The networks trained with the old physics flew 537 training cases of 25 activations under both sets of physics: those that grow by more than 10 ha without aircraft in either. The criterion was written first: a change within ±0.5 ha does not matter for the comparison. Mean hectares minus `finish_limited_heuristic`, three seeds, 95% intervals by activation:

| Networks | Old physics | Corrected | Change |
|---|---:|---:|---:|
| D-107 | +0.22 [−0.59, +0.98] | +0.04 [−0.78, +0.81] | −0.18 [−0.42, +0.02] |
| Step 1, 250 updates | +0.76 [+0.03, +1.50] | +0.65 [−0.15, +1.41] | −0.11 [−0.32, +0.05] |
| Step 1, 500 updates | −1.36 [−2.13, −0.64] | −1.49 [−2.28, −0.72] | −0.13 [−0.44, +0.13] |

The correction does not change the comparison. The networks learned on almost all of these fires, so the table does not say how good they are on others. Records: `runs/networks-corrected-20261226`.

## Do networks trained on these fires beat the rule?

Not shown. Three seeds of 500 updates average 0.07 ha more than `finish_limited_heuristic` on the 128 corrected selection cases, and the criterion asked for at least 1 ha less. The table and its reading are in [NEXT_TRAINING](../../docs/NEXT_TRAINING.md#step-3-in-detail).

### Why is the lead of step 1 not there?

The networks of [step 1](../../docs/NEXT_TRAINING.md#step-1-in-detail) (500 updates, old physics) burned less than the rule on the selection fires. Both groups flew the 128 selection cases under both sets of physics, with a criterion written first. Weights of update 500, which nobody chose; mean hectares minus `finish_limited_heuristic`, seeds 42, 43 and 44:

| Networks | Old physics | Corrected | Corrected, with the maps of the other group |
|---|---:|---:|---:|
| Step 1 | −1.28 (−1.36, −1.41, −1.06) | **−1.09** (−1.06, −1.28, −0.91) | −1.05 |
| Step 3 | −0.63 (−1.46, +0.10, −0.53) | **−0.37** (−1.10, +0.15, −0.16) | −0.38 |

- **It is not the physics.** Correcting it takes 0.19 ha from the lead of step 1, inside the ±0.5 ha that the criterion ignores.
- **It is not the maps.** Exchanging them changes the means by 0.04 ha or less.
- **What is left is not resolved:** the training cases and areas, or luck between trainings. Step 3 burns 0.72 ha more than step 1, but it is worse in 7 of the 9 pairs of seeds and the criterion asked for 8.
- **On 537 training cases that both groups learned from,** step 1 burns 1.31 ha less than the rule [−1.93, −0.70] and step 3 burns 1.03 less [−1.70, −0.43], by activation.
- **It confirms no lead.** There are only four selection fires, they chose the weights, and the lead of step 1 comes mostly from one of them: −3.40 ha on EMSR719, and +1.28 on EMSR632. By activation its interval is [−2.80, +0.66].

Step 3 is −0.37 here and +0.07 in its own criterion because that one averages the last three checkpoints and this uses only the last. Each network repeated exactly the mean that its training recorded. Records: `runs/cross-recipes-20261226` (`CRITERION.md`, `fly.py`, `rows.json`, `summary.txt`).

## Inputs for training

Join the October family and both sets of new training areas. The assembler verifies case hashes, registered source identity, corrected fields, unique IDs and unique seeds. It checks each case's grid and CRS against the imagery manifest, validates each referenced 4-pixel-per-cell raster once, and checks its checksum after copying. It preserves the development, validation and reserved splits and refuses final-test cases. Set `RUNS` and `PYTHON` as above and use new output directories.

```sh
OUT="$RUNS/corrected-family-20261226"
NEW="$RUNS/new-fires-20261224"
MORE="$RUNS/more-training-20261226"
PYTHONPATH=. "$PYTHON" experiments/corrected-family/assemble.py \
  --family "$OUT/family" --images "$RUNS/geographic-imagery-s2-d73-px4-20261006" \
  --extra "$NEW/corrected-20261225/training" "$NEW/images-20261225/px4" \
  --extra "$MORE/training" "$MORE/images/px4" \
  --out-family "$OUT/training-family" --out-images "$OUT/training-images"
```

The corrected map collection excludes EMSR837, EMSR590, EMSR592, EMSR600, the four selection fires and every final-test activation. It uses two aircraft and water only ahead of the fire, at most three drops per cell, as in the collection of the published maps (D-126). With water on burning cells the water map would also be fitted on cells that already burn, whose outcome is known, and the arrival map would not see those drops. The speed fit holds out a seeded subset of the eligible activations for stopping. One set of maps goes in `maps-all`, using the standard fit without turns (D-140). The probe command uses one process and takes every 257th eligible case. Fitting refuses collections made with this subsampling.

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 "$PYTHON" experiments/generalisation/fit_maps.py collect \
  --corrected --scenarios-dir "$OUT/training-family" --data "$OUT/map-probe-original-water" --workers 1 --every 257
```

The joined family has 2,016 development cases, 24 validation cases and 24 reserved cases. The loaders verified all 2,064 cases against 66 images. The one-process probe collected 7 of the 1,632 eligible cases in 69 s after loading and setup, while a training was running, and wrote about 10 MiB. A linear estimate is **about 4.5 hours and 2.3 GiB** for all eligible cases on one low-priority process. The D-126 collection flew 1,056 cases in 346 s with nine workers on a free machine. Growth and the number of recorded water effects vary by case. The estimate covers collection alone. Records are in `assembly-check.json`, `map-probe-original-water/collected.json` under `OUT`.

The D-158 maps and the 500-update training of this family are in [NEXT_TRAINING](../../docs/NEXT_TRAINING.md#step-3-in-detail), with the decision and reporting criterion. A review of 2026-12-26 found displaced heights in 32 of its areas and a water map fitted with a different slope and wind from the ones the policy reads. The next training uses the baseline below instead. The maps of that family are reproduced only by the code of commit `282cf3f`.

## The corrected baseline

`corrected-baseline-20261226` is the joined family above with the same cases, starts, wind, weather, fuel, water points and seeds.

- **Heights.** The 28 training areas and 4 selection fires whose IGN heights were requested at one value per 100 m cell are read again from the native 25 m grid, bilinearly at the cell centres, as in D-113. The areas come from the terrain source recorded in each case. Only `fire.elevation_m`, `environment.terrain.source`, `provenance.terrain_correction` and the hashes change. The other 23 areas are unchanged, including all the GLO-30 ones. Nothing else stored in a case is derived from heights: slopes and the policy inputs are computed from them in flight.
- **Left out.** EMSR837, the validation and reserved fires are not in the family, and their cases are not opened.
- **Comparison areas.** EMSR674, EMSR678, EMSR690, EMSR747, EMSR749, EMSR831, EMSR895, EMSR923, EMSR925 and EMSR931 (all AOI01), listed in `pandion.cems_catalog.COMPARISON_AREAS`, stay in the family to compare networks with the rule. Neither the maps nor the training use them. That leaves 41 training areas and 1,312 cases.
- **Maps.** The collection excludes the areas above, the selection fires and every final-test activation. The water map reads slope and wind as `pandion.action_features` does, and the three fits test and stop on whole activations. A collection, maps or cached speed samples are reused only if their sources match.

Set `RUNS` and `PYTHON` as above. `heights.py build` downloads 32 crops from the IGN service and needs a new or empty output folder; `verify` compares every case with the previous family and prints the height changes per area.

```sh
export PYTHONPATH=.
OLD="$RUNS/corrected-family-20261226"
OUT="$RUNS/corrected-baseline-20261226"
for step in build verify; do
  "$PYTHON" experiments/corrected-family/heights.py "$step" \
    --old "$OLD/training-family" --images "$OLD/training-images" --out "$OUT"
done
FAMILY="$OUT/training-family" OUT="$OUT" DATA="$OUT/map-data" PYTHON="$PYTHON" \
  experiments/generalisation/run_maps.sh --corrected
```

## Training

```sh
UPDATES=700 RUNS="$RUNS" PYTHON="$PYTHON" experiments/corrected-family/train.sh SEED
```

The launcher reads `training-family`, `training-images` and `maps-all` in `$RUNS/corrected-baseline-20261226`, writes to its `policy` folder and saves a state per seed. `preflight.py` runs first and refuses to start when a case lacks the corrected spread or the record of held drops, the family, images and maps do not carry each other's hashes, a comparison, selection or protected fire is in the training cases or the map data, the training set is not 41 areas of 32 cases, or `UPDATES` is not given.
