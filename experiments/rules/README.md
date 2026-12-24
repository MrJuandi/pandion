# Stronger written rules

A learned policy is only worth something against the best simple rule. The audit of 2026-12-24 (D-128, [EVALUATION](../../docs/EVALUATION.md#audit-of-the-simulator-and-the-training-d-128-2026-12-24)) showed that the published fair rule is weak. This folder looks for the strongest rules that read only what the controllers observe.

## Protocol

Written on 2026-12-24, before any flight of a new rule.

**What a rule may read.** The observation of `geographic_episode` and nothing else. No spread formula, no simulation of the future, and no use of how much water holds a front. In particular, no constant may be taken from the hold limits: "up to three drops" is not allowed, "until it goes out" is.

**Scenarios.** Family D-73, two aircraft, water model `{"burning_cells": true, "max_stacked_drops": null}`, with any target and with `"candidates": "burning_only"`.

1. *Training*: the 24 activations that are neither EMSR837 nor the four selection fires (928 scenarios). Their mean growth without aircraft, already recorded in `water-free-20261126/results.json`, orders them from largest to smallest; positions 1, 4, 5, 8, 9, 12... form the **design half** and 2, 3, 6, 7, 10, 11... the **confirmation half**. All the areas of an activation stay together.
2. *Selection*: EMSR719, EMSR892, EMSR632 and EMSR457 (128 scenarios).
3. EMSR837, EMSR590, EMSR592 and EMSR600 are never flown here.

**Order of work.**

1. Repeat the two references on the training scenarios and compare every area with `water-free-20261126/results.json` (policy `blind_hold_aware_heuristic`): the *fair rule* (any target, configuration B) and *direct attack* (burning cells only, configuration C). They must be equal.
2. Try variants on the design half only, as many as useful, and record all of them. They are compared by mean burned area against direct attack.
3. Take at most six variants to the confirmation half and fly them once. Nothing is adjusted after seeing it.
4. Final rules: at most three, those with the lowest mean on the confirmation half among the ones that burn less than direct attack on both halves. If none does, no rule is added. Of two near copies (less than 0.1 ha apart on that half), the one that is simpler to explain is kept.
5. Freeze them in `pandion/policies.py` in a commit, and only then fly the selection scenarios, once, with the frozen code. The result is reported whatever it is and changes no rule.

**Report.** Mean hectares, difference against direct attack and against the fair rule, by growth without aircraft (up to 2, 2 to 10, 10 to 50 and over 50 ha), 95 % intervals that resample activations (10,000 draws, seed 0), and better/equal/worse counts. Also the variants that did not work.

**What was known before.** The audit had tried 11 variants of direct attack on training scenarios and had flown two of them ("finish a started cell", up to three drops and until it goes out) on the selection and unseen scenarios. Those results were read before writing this protocol: finishing gained on selection and nothing on the unseen fires. The selection result of any rule that finishes started cells is therefore not a blind test.

## Variants taken to the confirmation half

Fixed on 2026-12-24 after the design flights and before any flight of them on the confirmation half. All attack burning cells only. The names are the ranking terms of `variants.py`, in order.

| Variant | What it does |
|---|---|
| `most+dim+near` | The cell with most drops still burning, then the dimmest, then the nearest |
| `small+most+dim+near` | The focus with the shortest front first, then the same |
| `most+score0_1_0` | The cell with most drops, then brightness minus one level per minute it has burned |
| `most+score5_1_0` | The same, plus five levels per minute of flight to the cell |
| `wait` | The same, and an aircraft waits instead of starting a new cell while the other is about to water a started one |
| `learnquit2+leftover+most+score5_1_0` | The same as `most+score5_1_0`, leaving for last a cell that has taken two more drops than any cell that went out, and cells with at most two neighbours left to burn |

## Final rules

Frozen on 2026-12-25, after the confirmation half and before any selection flight, in `pandion/policies.py`:

- **`finish_urgent_heuristic`** (`most+score0_1_0`). Attack only burning cells. First the cell that has taken most drops and is still alight; among equals, the lowest value of brightness (0 to 255) minus the minutes it has burned. A weak fire is likelier to go out, and one that has burned longer is closer to lighting its neighbours.
- **`finish_dimmest_heuristic`** (`most+dim+near`). The same without the clock: among equals, the dimmest cell and then the nearest.

If no burning cell is available, the aircraft waits instead of watering unburned ground, so both give the same flight with any target and with burning cells only.

How the protocol decided: `learnquit2+leftover+most+score5_1_0` (46.57 ha), `most+score0_1_0` (46.66) and `wait` (46.67) had the lowest means on the confirmation half. The first two are 0.09 ha apart and the last two 0.01, so they count as near copies and the simplest stays. `most+score5_1_0` (46.87) came next. It would also have qualified, but it is the first final rule with one more term and burns more, so it was left out; this is the only choice the protocol did not make by itself. `most+dim+near` (47.36) follows.

## Results

### Selection, flown once with the frozen rules (128 scenarios, 4 activations)

| Rule | Mean ha | − direct attack | 95 % | Better / equal / worse | − fair rule | 95 % |
|---|---|---|---|---|---|---|
| `finish_urgent_heuristic` | 71.54 | −2.36 | [−6.38, 0.32] | 48 / 67 / 13 | −8.38 | [−10.53, −6.23] |
| `finish_dimmest_heuristic` | 72.66 | −1.24 | [−4.12, 0.88] | 43 / 62 / 23 | −7.27 | [−8.84, −5.69] |
| Direct attack | 73.90 | |  | 0 / 128 / 0 | −6.02 | [−9.05, −3.67] |
| Fair rule | 79.92 | +6.02 | [3.67, 9.05] | 6 / 42 / 80 | |  |

By growth without aircraft:

| Growth without aircraft | Scenarios | Rule | Against | Difference | 95 % | Better / equal / worse |
|---|---|---|---|---|---|---|
| up to 2 ha | 16 | `finish_urgent_heuristic` | direct attack | +0.00 | [0.0, 0.0] | 0 / 16 / 0 |
| up to 2 ha | 16 | `finish_urgent_heuristic` | fair rule | −0.06 | [−0.5, 0.0] | 1 / 15 / 0 |
| up to 2 ha | 16 | `finish_dimmest_heuristic` | direct attack | +0.00 | [0.0, 0.0] | 0 / 16 / 0 |
| up to 2 ha | 16 | `finish_dimmest_heuristic` | fair rule | −0.06 | [−0.5, 0.0] | 1 / 15 / 0 |
| 2 to 10 ha | 27 | `finish_urgent_heuristic` | direct attack | +0.00 | [0.0, 0.0] | 0 / 27 / 0 |
| 2 to 10 ha | 27 | `finish_urgent_heuristic` | fair rule | −1.67 | [−1.95, −1.0] | 16 / 11 / 0 |
| 2 to 10 ha | 27 | `finish_dimmest_heuristic` | direct attack | +0.00 | [0.0, 0.0] | 0 / 27 / 0 |
| 2 to 10 ha | 27 | `finish_dimmest_heuristic` | fair rule | −1.67 | [−1.95, −1.0] | 16 / 11 / 0 |
| 10 to 50 ha | 16 | `finish_urgent_heuristic` | direct attack | −2.19 | [−6.0, −0.25] | 5 / 10 / 1 |
| 10 to 50 ha | 16 | `finish_urgent_heuristic` | fair rule | −5.69 | [−9.67, −4.75] | 14 / 2 / 0 |
| 10 to 50 ha | 16 | `finish_dimmest_heuristic` | direct attack | −1.62 | [−7.0, 0.5] | 6 / 7 / 3 |
| 10 to 50 ha | 16 | `finish_dimmest_heuristic` | fair rule | −5.12 | [−10.67, −3.78] | 14 / 2 / 0 |
| over 50 ha | 69 | `finish_urgent_heuristic` | direct attack | −3.87 | [−8.76, 0.72] | 43 / 14 / 12 |
| over 50 ha | 69 | `finish_urgent_heuristic` | fair rule | −13.57 | [−16.89, −10.14] | 60 / 7 / 2 |
| over 50 ha | 69 | `finish_dimmest_heuristic` | direct attack | −1.93 | [−5.94, 1.86] | 37 / 12 / 20 |
| over 50 ha | 69 | `finish_dimmest_heuristic` | fair rule | −11.62 | [−15.85, −8.51] | 60 / 5 / 4 |

Mean area by activation (direct attack, `finish_urgent`, `finish_dimmest`): EMSR457 24.31, 22.97, 23.16; EMSR632 118.47, 110.19, 112.91; EMSR719 76.19, 75.50, 76.41; EMSR892 76.62, 77.50, 78.16.

**Reading.** Both rules burn less than direct attack on average and much less than the fair rule. With only four activations the interval against direct attack includes zero for both, and most of the gain comes from one activation, EMSR632; on EMSR892 they burn 0.9 and 1.5 ha more. The gain is all in fires that grow over 10 ha.

### Training (928 scenarios, 24 activations)

The rules were designed on half of these scenarios, so this table is not a test. The confirmation half below is the fairer one.

| Rule | Mean ha | − direct attack | 95 % | Better / equal / worse | − fair rule | 95 % |
|---|---|---|---|---|---|---|
| `finish_urgent_heuristic` | 43.38 | −2.06 | [−3.26, −1.19] | 294 / 583 / 51 | −5.45 | [−7.06, −4.05] |
| `finish_dimmest_heuristic` | 44.21 | −1.23 | [−2.21, −0.55] | 255 / 585 / 88 | −4.63 | [−5.97, −3.46] |
| Direct attack | 45.44 | |  | 0 / 928 / 0 | −3.40 | [−4.23, −2.58] |
| Fair rule | 48.84 | +3.40 | [2.58, 4.23] | 40 / 390 / 498 | |  |

By growth without aircraft:

| Growth without aircraft | Scenarios | Rule | Against | Difference | 95 % | Better / equal / worse |
|---|---|---|---|---|---|---|
| up to 2 ha | 244 | `finish_urgent_heuristic` | direct attack | +0.00 | [0.0, 0.0] | 0 / 244 / 0 |
| up to 2 ha | 244 | `finish_urgent_heuristic` | fair rule | −0.12 | [−0.23, −0.04] | 24 / 220 / 0 |
| up to 2 ha | 244 | `finish_dimmest_heuristic` | direct attack | +0.00 | [0.0, 0.0] | 0 / 244 / 0 |
| up to 2 ha | 244 | `finish_dimmest_heuristic` | fair rule | −0.12 | [−0.23, −0.04] | 24 / 220 / 0 |
| 2 to 10 ha | 194 | `finish_urgent_heuristic` | direct attack | −0.06 | [−0.11, −0.02] | 8 / 185 / 1 |
| 2 to 10 ha | 194 | `finish_urgent_heuristic` | fair rule | −1.61 | [−1.94, −1.25] | 118 / 76 / 0 |
| 2 to 10 ha | 194 | `finish_dimmest_heuristic` | direct attack | −0.05 | [−0.1, −0.02] | 8 / 185 / 1 |
| 2 to 10 ha | 194 | `finish_dimmest_heuristic` | fair rule | −1.61 | [−1.93, −1.25] | 118 / 76 / 0 |
| 10 to 50 ha | 213 | `finish_urgent_heuristic` | direct attack | −1.30 | [−1.96, −0.66] | 79 / 112 / 22 |
| 10 to 50 ha | 213 | `finish_urgent_heuristic` | fair rule | −7.52 | [−8.62, −6.5] | 191 / 20 / 2 |
| 10 to 50 ha | 213 | `finish_dimmest_heuristic` | direct attack | −0.81 | [−1.31, −0.33] | 69 / 111 / 33 |
| 10 to 50 ha | 213 | `finish_dimmest_heuristic` | fair rule | −7.03 | [−8.17, −5.97] | 190 / 20 / 3 |
| over 50 ha | 277 | `finish_urgent_heuristic` | direct attack | −5.86 | [−8.19, −3.86] | 207 / 42 / 28 |
| over 50 ha | 277 | `finish_urgent_heuristic` | fair rule | −11.26 | [−13.36, −9.1] | 248 / 19 / 10 |
| over 50 ha | 277 | `finish_dimmest_heuristic` | direct attack | −3.48 | [−5.72, −1.53] | 178 / 45 / 54 |
| over 50 ha | 277 | `finish_dimmest_heuristic` | fair rule | −8.88 | [−10.91, −6.91] | 236 / 20 / 21 |

### Confirmation half, flown once (448 scenarios, 12 activations)

| Rule | Mean ha | − direct attack | 95 % | Better / equal / worse |
|---|---|---|---|---|
| `learnquit2+leftover+most+score5_1_0` | 46.57 | −2.21 | [−3.99, −1.04] | 149 / 283 / 16 |
| `most+score0_1_0` | 46.66 | −2.12 | [−3.84, −0.99] | 144 / 287 / 17 |
| `wait` | 46.67 | −2.11 | [−4.12, −0.64] | 150 / 281 / 17 |
| `most+score5_1_0` | 46.87 | −1.92 | [−3.81, −0.62] | 145 / 285 / 18 |
| `most+dim+near` | 47.36 | −1.42 | [−2.96, −0.47] | 120 / 287 / 41 |
| `small+most+dim+near` | 47.40 | −1.38 | [−2.79, −0.49] | 118 / 288 / 42 |
| Direct attack | 48.78 | |  | 0 / 448 / 0 |
| Fair rule | 51.92 | +3.13 | [1.86, 4.31] | 24 / 212 / 212 |

`finish_urgent_heuristic` is `most+score0_1_0` and `finish_dimmest_heuristic` is `most+dim+near`. The frozen code repeats those flights row by row on the 928 training scenarios, although it was given any target and the variants only burning cells.

### Design half: every variant tried (480 scenarios, 12 activations)

72 variants: 71 different rules, one of them flown in both target modes. Without a note, the variant attacks burning cells only. `fresh+dim` is a control that rebuilds direct attack from the terms and repeats its 480 areas; it is not counted.

| Rule | Mean ha | − direct attack | 95 % | Better / equal / worse |
|---|---|---|---|---|
| `learnquit2+leftover+most+score5_1_0` | 40.06 | −2.26 | [−4.25, −0.91] | 159 / 294 / 27 |
| `quit4+most+score5_1_0` | 40.09 | −2.23 | [−4.16, −0.92] | 158 / 295 / 27 |
| `wait` | 40.13 | −2.19 | [−4.1, −0.85] | 147 / 298 / 35 |
| `quit5+most+score5_1_0` | 40.15 | −2.17 | [−4.05, −0.9] | 156 / 295 / 29 |
| `learnquit2+most+score5_1_0` | 40.16 | −2.16 | [−4.04, −0.89] | 156 / 296 / 28 |
| `leftover+most+score5_1_0` | 40.19 | −2.14 | [−4.02, −0.86] | 152 / 296 / 32 |
| `learnquit2+most+score0_1_0` | 40.20 | −2.12 | [−3.91, −0.88] | 155 / 295 / 30 |
| `most+ahead2` | 40.20 | −2.12 | [−3.98, −0.85] | 151 / 295 / 34 |
| `plus40` | 40.21 | −2.11 | [−3.89, −0.87] | 151 / 299 / 30 |
| `leftover+most+score0_1_0` | 40.26 | −2.06 | [−3.83, −0.84] | 152 / 295 / 33 |
| `most+score5_1_0` | 40.27 | −2.05 | [−3.82, −0.84] | 150 / 297 / 33 |
| `plus10` | 40.31 | −2.01 | [−3.89, −0.78] | 147 / 299 / 34 |
| `plus20` | 40.31 | −2.01 | [−3.88, −0.79] | 148 / 298 / 34 |
| `most+score5_1.5_0` | 40.31 | −2.01 | [−3.78, −0.81] | 150 / 294 / 36 |
| `most+score10_1_0` | 40.32 | −2.00 | [−3.76, −0.81] | 149 / 298 / 33 |
| `most+score0_1_0` | 40.33 | −2.00 | [−3.68, −0.83] | 150 / 296 / 34 |
| `most+score5_2_0` | 40.35 | −1.97 | [−3.74, −0.78] | 150 / 294 / 36 |
| `most+score10_2_0` | 40.37 | −1.95 | [−3.72, −0.77] | 149 / 295 / 36 |
| `most+score20_1_0` | 40.38 | −1.95 | [−3.85, −0.73] | 148 / 294 / 38 |
| `most+score0_2_0` | 40.38 | −1.94 | [−3.6, −0.8] | 150 / 295 / 35 |
| `most+score0_3_0` | 40.39 | −1.93 | [−3.57, −0.8] | 151 / 294 / 35 |
| `most+left1` | 40.47 | −1.85 | [−3.49, −0.75] | 147 / 295 / 38 |
| `most+score5_0.5_0` | 40.50 | −1.82 | [−3.58, −0.66] | 147 / 299 / 34 |
| `most+small+score5_1_0` | 40.58 | −1.75 | [−3.5, −0.57] | 143 / 297 / 40 |
| `most+score5_1_20` | 40.60 | −1.72 | [−3.27, −0.68] | 145 / 293 / 42 |
| `most+heatband+old` | 40.61 | −1.71 | [−3.41, −0.61] | 150 / 293 / 37 |
| `burning+most+score5_1_0`, any target | 40.66 | −1.66 | [−3.39, −0.58] | 139 / 280 / 61 |
| `pocket5+most+score5_1_0`, any target | 40.66 | −1.66 | [−3.39, −0.58] | 139 / 280 / 61 |
| `pocket4+most+score5_1_0`, any target | 40.66 | −1.66 | [−3.38, −0.57] | 139 / 280 / 61 |
| `small+most+score5_1_0` | 40.68 | −1.64 | [−3.39, −0.48] | 143 / 293 / 44 |
| `pocket3+most+score5_1_0`, any target | 40.74 | −1.58 | [−3.3, −0.5] | 140 / 279 / 61 |
| `learnquit1+most+score5_1_0` | 40.83 | −1.49 | [−3.01, −0.51] | 132 / 310 / 38 |
| `most+score5_1_40` | 40.86 | −1.46 | [−2.88, −0.5] | 139 / 298 / 43 |
| `most+heatband+near` | 41.09 | −1.24 | [−2.6, −0.32] | 134 / 298 / 48 |
| `most+calm40+near` | 41.13 | −1.19 | [−2.52, −0.23] | 134 / 297 / 49 |
| `most+score20_0_0` | 41.14 | −1.18 | [−2.54, −0.23] | 135 / 296 / 49 |
| `most+score10_0_0` | 41.18 | −1.14 | [−2.44, −0.23] | 133 / 298 / 49 |
| `most+small+dim+near` | 41.21 | −1.11 | [−2.38, −0.2] | 137 / 294 / 49 |
| `most+tooDim+dim+near` | 41.21 | −1.11 | [−2.36, −0.22] | 140 / 294 / 46 |
| `small+most+dim+near` | 41.21 | −1.11 | [−2.35, −0.21] | 133 / 296 / 51 |
| `most+calm20+near` | 41.23 | −1.09 | [−2.31, −0.19] | 133 / 295 / 52 |
| `most+dim+near` | 41.26 | −1.06 | [−2.3, −0.2] | 135 / 298 / 47 |
| `most+need+dim+near` | 41.26 | −1.06 | [−2.3, −0.2] | 135 / 298 / 47 |
| `focusneed+most+dim+near` | 41.27 | −1.05 | [−2.31, −0.16] | 132 / 300 / 48 |
| `started+dim+near` | 41.30 | −1.02 | [−2.26, −0.17] | 135 / 298 / 47 |
| `small+started+dim` | 41.31 | −1.01 | [−2.24, −0.09] | 129 / 299 / 52 |
| `most+dim` | 41.34 | −0.98 | [−2.25, −0.08] | 130 / 301 / 49 |
| `started+heatperopen` | 41.35 | −0.97 | [−2.06, −0.18] | 129 / 293 / 58 |
| `elsewhere+started+dim` | 41.38 | −0.94 | [−2.2, −0.06] | 131 / 300 / 49 |
| `started+elsewhere+dim` | 41.38 | −0.94 | [−2.2, −0.06] | 131 / 300 / 49 |
| `started+dim` | 41.38 | −0.94 | [−2.19, −0.05] | 130 / 301 / 49 |
| `unproven+started+dim` | 41.40 | −0.93 | [−2.16, −0.05] | 129 / 302 / 49 |
| `started+open+dim` | 41.50 | −0.82 | [−1.9, −0.05] | 125 / 293 / 62 |
| `together+started+dim` | 41.56 | −0.76 | [−1.91, 0.09] | 125 / 301 / 54 |
| `focusneed+need+dim+near` | 41.57 | −0.75 | [−1.94, 0.04] | 111 / 314 / 55 |
| `burning+most+dim+near`, any target | 41.60 | −0.72 | [−1.94, 0.07] | 124 / 283 / 73 |
| `need+dim+near` | 41.61 | −0.71 | [−1.86, 0.02] | 103 / 327 / 50 |
| `most+intime+dim+near` | 41.63 | −0.69 | [−1.91, 0.16] | 123 / 297 / 60 |
| `burning+started+dim`, any target | 41.69 | −0.63 | [−1.87, 0.19] | 120 / 285 / 75 |
| `started+leastheat` | 41.85 | −0.47 | [−1.5, 0.29] | 125 / 294 / 61 |
| `small+dim` | 41.94 | −0.38 | [−1.02, 0.17] | 94 / 321 / 65 |
| `edges+started+dim`, any target | 42.06 | −0.26 | [−1.13, 0.33] | 103 / 287 / 90 |
| `dim` | 42.10 | −0.22 | [−0.73, 0.21] | 73 / 349 / 58 |
| `large+started+dim` | 42.16 | −0.16 | [−1.12, 0.61] | 114 / 297 / 69 |
| `started+old` | 42.25 | −0.07 | [−1.49, 1.53] | 150 / 273 / 57 |
| `started+potential+dim` | 42.30 | −0.03 | [−1.23, 1.05] | 125 / 280 / 75 |
| Direct attack | 42.32 | |  | 0 / 480 / 0 |
| `fresh+dim` | 42.32 | |  | 0 / 480 / 0 |
| `intime+most+dim+near` | 42.42 | +0.10 | [−0.56, 0.64] | 90 / 301 / 89 |
| `started+push+dim` | 42.82 | +0.50 | [−0.41, 1.62] | 126 / 275 / 79 |
| `started+near` | 42.91 | +0.59 | [−0.88, 2.36] | 135 / 279 / 66 |
| `started+young` | 43.72 | +1.40 | [−0.0, 3.19] | 123 / 282 / 75 |
| `started+bright` | 44.64 | +2.31 | [0.19, 5.26] | 134 / 263 / 83 |
| Fair rule | 45.96 | +3.64 | [2.52, 4.81] | 16 / 178 / 286 |
| `started+dim`, any target | 49.07 | +6.75 | [4.68, 9.04] | 26 / 134 / 320 |

**Terms**, in the order in which they rank (lower first):

- Drops: `most` (most drops first), `started` (any drop first), `fresh` (no drops first), `quitN` (cells with N drops last), `learnquitN` (cells with N drops more than any cell that went out last), `unproven` (last, a cell when one no brighter has taken more drops and still burns), `need` (fewest drops still needed, taking one more than any cell no brighter has resisted), `focusneed` (the same added over the focus).
- Brightness: `dim`, `bright`, `heatband` (dimmest in steps of 10 levels), `tooDim` (cells under 100 last), `heatperopen` and `leastheat` (brightness divided or multiplied by the open neighbours).
- Time and distance: `near`, `old` and `young` (minutes burned), `intime` (last, cells that would light a neighbour before the aircraft arrives, judging by the cells already seen), `leftN` (brightness plus N per minute left, estimated in the same way).
- Shape: `small` and `large` (length of the front of the focus), `open` (most neighbours left to burn), `leftover` (cells with at most two last), `potential` (unburned fuel downwind within 1 km), `edges` (paths of the fire that a drop would close), `push` (strongest wind and slope towards an open neighbour).
- Aircraft: `elsewhere` and `together` (a focus the other aircraft is not, or is, flying to), `wait` (as described above).
- Any target: `burning` (unburned cells last), `pocketN` (the same, except those that close at least N paths).
- Weighted: `scoreA_B_C` is brightness plus A per minute of flight, minus B per minute burned, plus C times how directly wind and slope push towards fuel. `plusN` is `score5_1_0` minus N per drop taken, `aheadN` minus N per open neighbour, and `calmN` is brightness plus N times that push.

### What helped and what did not

- **Finishing a started cell** is worth about 1 ha. Direct attack shares its water among equal fires, each gets one drop, and those that need more stay alight.
- **Counting the minutes a cell has burned** is worth about another. The weight does not matter much: from 1 to 3 levels per minute the mean moves by 0.07 ha on the design half.
- **Going for the danger does not work.** Brightest, most downwind and uphill, newest or nearest cells first are all worse than direct attack; most fuel ahead is no better.
- **Unburned cells are worse than waiting.** Using them only when nothing burning is available costs about 0.4 ha, and closing pockets of the front does not help.
- **Choosing by focus, or sharing foci between the aircraft, adds almost nothing** once started cells are finished.
- **Skipping cells that the aircraft cannot reach in time** makes the rule worse, with the time estimated from what has been observed.
- **Giving up on a cell that does not go out** gives 0.1 ha, too little to justify another condition.

### Limits

- The water model favours direct attack: a cell that is put out never lights again (D-108).
- EMSR837 and EMSR590 have not been flown with these rules. "Finish a started cell" with up to three drops gained nothing there in the audit (+0.23 ha), so the gain measured here may not hold on them.
- The means recorded for D-107 are 43.19 ha on training and 70.90 on selection (three seeds, D-107 in [DECISIONS](../../docs/DECISIONS.md)). They are next to 43.38 and 71.54 for `finish_urgent_heuristic`, without a paired comparison here.
- Where water does not act on burning cells, both rules follow the blind hold-aware rule. That case has a test but was not flown.

## Commands

From the root of the repository, with `RUNS` the folder that holds the scenario family and `water-free-20261126`, and `OUT` a folder outside Git:

```sh
python -m experiments.rules.fly design fair direct most+dim+near:burning_only --runs $RUNS --out $OUT
python -m experiments.rules.check_references design --runs $RUNS --out $OUT
python -m experiments.rules.summarize design --out $OUT --short
python -m experiments.rules.summarize training --out $OUT --rules finish_urgent_heuristic finish_dimmest_heuristic --by-growth
```

The stages are `design`, `confirmation` and `selection`; `summarize` also accepts `training`, which joins the first two. The references are checked on the three stages: 1,056 of 1,056 areas equal for each. The rows of every flight are in `runs/rules-20261225/`, outside Git.
