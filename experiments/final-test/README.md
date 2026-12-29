# Pandion final test

The [final test](../../docs/NEW_FIRES.md#rules-for-choosing-and-using-them-2026-12-25)
uses 704 corrected cases across 22 mapped areas (32 per area). It has been rehearsed and not opened (2026-12-29).

## The frozen recipe (2026-12-29)

[`recipe.json`](recipe.json) fixes the three networks of [step 8](../../docs/NEXT_TRAINING.md#step-8-in-detail), seeds 42, 43 and 44, with their weights of **update 700**: the ones compared with the rule on the ten areas set apart, as written before that training (D-172). The weights each training selected are others (updates 625, 675 and 500). They were chosen on the four selection fires, and the written criterion did not use them.

**Rehearsal.** 64 cases of EMSR678 and EMSR812, in 21 s with 8 processes, without failures. The 32 cases of EMSR678 had been flown in the comparison of step 8: the rule and the three networks repeat the 128 burned areas. The networks burn less than the rule in both areas (−2.28 and −4.50 ha), which says nothing about the test: they trained on EMSR812, and EMSR678 is one of the ten areas already compared.

The rehearsal stays valid while the code of `pandion/`, Python, the packages and the recipe do not change. If any of them changes, rehearse again.

## Cases, criterion and commands

The case family is in `runs/final-test-22-20261226`, with the 64 rehearsal cases in its `training` folder. The 704 final-test cases share one manifest in `final-test`. The imagery for a recipe that uses images is in `runs/final-test-22-images-20261226/px4`. Its manifest covers the 22 final areas and the two rehearsal areas.

A case counts if its fire grows by more than 10 ha in the no-aircraft flight.
Subtract the finishing rule's final burned area from the mean final burned area
of the frozen networks in each case. Average the differences within each mapped
area, then give each area equal weight in a two-sided 95% Student t interval.
The test passes if the mean is at most −1 ha and the upper endpoint is below
zero. A controller failure rules out success, and an area with no deciding cases is
an error. The report also includes intervals over fires, comparisons with the fair
rule and direct attack, individual seeds, all cases and counts by area.

Commit `experiments/final-test/recipe.json` before rehearsing or opening.
All input paths in the recipe are relative to `--runs`, which defaults to
`runs`. The JSON fields are:

| Field | Contents |
|---|---|
| `checkpoints` | At least one seed label, each with a checkpoint `path` and `sha256` (the selected weights, or one of the last evaluations that the report lists, at the same update in every seed), and a `training_report` with the `path` and `sha256` of the report of that training |
| `learned_maps` | The reports' `learned_speed`, `learned_hold` and `learned_burn` entries when used, each with a `path` and `sha256`. Use an empty object if there are none. |
| `images` | Directory `path` and a `files` object mapping `sources.json` and every listed array filename to its SHA-256 |
| `family` | Path to the corrected family root and a `manifests` object mapping `training` and `final-test` to the SHA-256 of their respective `manifest.json`. These manifests pin the individual case hashes. |

Before any flight, rehearsal and opening refuse a set-up that is not the one
under test. Each training report must name its checkpoint and the recipe's maps,
and the seeds must share their inference settings. Every case, as it is flown,
must have two aircraft, water on burning cells with no cap on stacked drops, a
3600 s horizon, `fire.spread_distance` set to `along_slope` and
`water_model.record_held_burning_drops` set to true. The simulator must accept it,
and its image must exist and have its grid.

A mean of exactly −1 ha meets the margin. If a flight fails, the result says that
the test compares nothing. A machine fault, such as an image that cannot be read,
stops the opening instead of counting as a failed flight. The flights repeat
exactly, so a restart gives the same areas as an opening without interruption.

```sh
python -m pandion.final_test rehearse
python -m pandion.final_test open --once
python -m pandion.final_test score --rows runs/final-test-opening/result.json
```

Rehearsal flies the 64 training cases from EMSR678 AOI01 and EMSR812 AOI01
and saves `final-test-rehearsal.json` under `--runs`. Opening requires a
successful rehearsal with the same recipe, code, Python and packages, and a
clean checkout merged into `origin/main`. Opening writes `OPENED.json` before
the first flight and publishes the rows and verdict together in `result.json`.
Keep both files. After an interrupted opening, give the technical fault with
`--restart-reason` and use the same recipe and execution environment. A
completed test can only be scored again from its saved rows.
