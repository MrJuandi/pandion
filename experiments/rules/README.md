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

## With the three-drop limit

Added on 2026-12-25, after an external review. The protocol forbids constants taken from the hold limits, so "up to three drops" was never flown. The networks have no such ban: they see how many drops each cell has taken and can learn the limit from the reward. One variant was fixed before flying, `quit3+most+score0_1_0`: the finishing rule, but a cell that has taken three drops and is still alight goes last.

Training fires only, in hectares, with intervals by activation:

| Scenarios | Finishing rule | With the limit | Networks − finishing rule | Networks − rule with the limit |
|---|---|---|---|---|
| All (928) | 43.38 | 43.12 | −0.19 [−0.58, +0.20] | +0.07 [−0.36, +0.48] |
| Confirmation half (448) | 46.66 | 46.36 | −0.17 [−0.79, +0.51] | +0.13 [−0.62, +0.81] |
| Growth over 50 ha (277) | 132.32 | 131.58 | +0.30 [−0.90, +1.63] | +1.04 [−0.22, +2.31] |

It burns 0.27 ha less than the finishing rule [−0.46, −0.09]: better in 41 scenarios, equal in 885, worse in 2. Script and output: `runs/rules-three-drops-20261225`.

### Flown once on the selection and unseen fires

Frozen as `finish_limited_heuristic` in `pandion/policies.py`, which repeats the 928 areas of the variant. The criterion was written before these flights, and the finishing rule flew beside it and repeated its recorded areas. Hectares, with intervals by activation (selection) or mapped area (unseen):

| Scenarios | With the limit | Finishing rule | Networks | With the limit − finishing rule | Better / equal / worse | Networks − rule with the limit |
|---|---|---|---|---|---|---|
| Selection (128) | 71.19 | 71.54 | 70.90 | −0.35 [−0.81, −0.03], t [−1.13, +0.43] | 9 / 118 / 1 | −0.29 [−1.31, +0.79] |
| Unseen (312) | 35.29 | 35.31 | 35.02 | −0.02 [−0.03, −0.01], t [−0.03, 0.00] | 5 / 307 / 0 | −0.27 [−0.76, +0.08] |

- **By the criterion it burns less on both sets, but the gain is tiny.** On the unseen fires it changes 5 flights of 312. On selection most of it comes from one fire, EMSR632 (−1.06 ha), and the t interval over the four activations includes zero.
- **No difference is established between the networks and this rule** on either set.
- **It becomes the reference of the next training** (D-146), because its mean is lower on both sets, as the criterion asked.
- It is not a blind test: other rules and all the networks had flown these fires, and a similar rule of the audit the unseen ones.

`python -m experiments.rules.limited {training,test,report} --runs RUNS --out FOLDER` repeats it; `test` refuses to fly twice into the same folder. Criterion, rows and tables: `runs/rules-limited-20261225`.

## Second round

Protocol recorded on 2026-12-25 before flying the second round. The ceiling search uses the future to measure room for improvement. On most selection fires its plans burn 8 to 10 % less. Compared with random alternatives, the useful changed drops tended to go to older cells (mean rank 0.69), towards the rear or flanks (rank along the wind 0.33), and to cells with fewer burning neighbours within two cells (rank 0.37). The first three or four drops mattered most. The search needed to change 1 to 15 drops over the hour. These clues come from selection fires, so selection is no longer a blind test for the second round. The rules themselves will use observed information only.

*Correction of 2026-12-25, after the flights:* those ranks come from decisions 5 to 12 of 21 plans on two fires. In the first four decisions they were weaker (0.59, 0.45 and 0.49). The complete search on the selection fires, finished later, burns 12 % less on average ([ceiling](../ceiling/README.md#results)).

1. Repeat `finish_urgent_heuristic` with the current simulator on the same 480 design scenarios and check every final area against the first-round record. Use two aircraft and the same water settings as in the first round. All new variants attack burning cells only.
2. Try variants only on the design half and record every flight. Sort the 480 scenarios by growth without aircraft, breaking ties by scenario ID. Screen the third scenario of each successive block of four (120 scenarios). Fly the six variants with the lowest paired means among those that beat the reference on the screen. If fewer than three beat the reference, fly the three with the lowest means anyway. Break ties by variant name.
3. Compare mean area in hectares with `finish_urgent_heuristic` on the same scenarios. Report the paired mean difference and the 95 % interval from resampling whole activations (10,000 draws, seed 0). To show how the design winner varies within the design half, sort each activation by growth and scenario ID and alternate its scenarios between two groups of 240. This split is fixed before the flights; both groups still contribute to choosing that winner.
   These two groups share the same fires, so they agree more than new fires would. A second split, added after a single variant had flown the screen, therefore keeps each activation whole: ordered by mean growth, positions 1, 4, 5, 8, 9 and 12 against the rest (224 and 256 scenarios). On it, the best variant of one side is also measured on the other, which it did not help to choose.
4. Take at most three rules to the 448-scenario confirmation half and fly each once. Propose a rule only if it burns at least 0.5 ha less than `finish_urgent_heuristic` on both halves and the upper end of its confirmation interval is below zero. Six first-round variants already flew the confirmation half once. This investigation stops after the design half, before any confirmation, selection, unseen or reserved flight.

The second-round terms use the current burning cells. Each focus is a group of touching front cells, as in the first round.

- `isolated` counts other burning cells within a Euclidean radius of two cells. `sparseN` adds N brightness levels per such neighbour to `score0_1_0`.
- `focusrear` and `firerear` start at the upstream end of the focus or the whole burning fire. Both place a cell between 0 and 1 along the observed wind, with 0.5 for a group without an along-wind extent. `rearN` adds N levels times `firerear` to `score0_1_0`. `farhead` prefers cells farthest from the nearest foremost burning cell, with every cell tied in calm winds.
- `earlyN_TERM` applies `TERM` only until N direct drops have been observed across the fleet. Terms after it then determine the finishing order.
- `focusgain` chooses the focus with the most open spread edges per estimated remaining drop, counting edges from different source cells separately. It sums the first-round `need` estimates over the focus. `most+score0_1_0` then sets the finishing order within that focus. `elsewhere` tries a focus the other aircraft is not already flying to, and `together` tries that same focus first.

In a name, terms before `most` can interrupt a started cell, and terms after it only choose among cells with the same number of drops, mainly which new cell to start.

### Second round: results on the design half

**No variant comes near the 0.5 ha that the protocol asks for.** 44 variants were screened, 42 of them with different flights, and six flew the 480 scenarios. The best burns 0.20 ha less than `finish_urgent_heuristic`, and it uses none of the new ideas. The confirmation half was not flown.

With the present code `finish_urgent_heuristic` repeats its 480 recorded rows, and so do `most+score0_1_0` and `small+most+dim+near` flown as variants.

The first 34 variants were listed before seeing any result but that of `most+isolated+score0_1_0`. The last ten (`rear10`, `rear30`, `rear40`, the two `early4_rearN` and the five that join `elsewhere`, `leftover` or `learnquit2` to others) were chosen after seeing most of the first screen, around the only variant that was then ahead.

All 480 scenarios, against `finish_urgent_heuristic` (40.33 ha). The first two groups alternate the scenarios of each activation; the last two keep activations whole.

| Rule | Mean ha | Difference | 95 % | Better / equal / worse | Group 1 | Group 2 | Activations A | Activations B |
|---|---|---|---|---|---|---|---|---|
| `learnquit2+leftover+most+score0_1_0` | 40.12 | −0.20 | [−0.43, −0.04] | 41 / 422 / 17 | −0.18 | −0.22 | −0.25 | −0.16 |
| `learnquit2+leftover+most+rear20` | 40.18 | −0.14 | [−0.56, 0.2] | 85 / 324 / 71 | −0.11 | −0.17 | 0.00 | −0.26 |
| `learnquit2+most+rear20` | 40.22 | −0.11 | [−0.55, 0.3] | 77 / 335 / 68 | −0.08 | −0.13 | +0.05 | −0.25 |
| `leftover+most+rear20` | 40.30 | −0.03 | [−0.34, 0.27] | 78 / 328 / 74 | −0.01 | −0.04 | +0.13 | −0.17 |
| `most+elsewhere+rear20` | 40.31 | −0.02 | [−0.38, 0.34] | 71 / 337 / 72 | −0.03 | −0.01 | +0.16 | −0.17 |
| `most+rear20` | 40.34 | +0.01 | [−0.33, 0.38] | 70 / 339 / 71 | +0.01 | +0.01 | +0.19 | −0.14 |

**How much of this is chance.** The best of the 480 gains 0.18 and 0.22 ha on the two alternating groups, and 0.25 and 0.16 on the two sets of whole activations. The screen shows the danger: the best variant on activations B, `learnquit2+most+rear20`, gains 1.14 ha there and loses 0.51 on activations A. Its gain of 0.36 ha on the 120 screened scenarios fell to 0.11 on the 480, and to 0.03 on the 360 that were not in the screen. The intervals do not correct for having tried 44 variants, so the one below zero is weaker evidence than it looks.

**If three had to fly the confirmation half** they would be the first three of the table: they have the lowest means, and they separate giving up on resistant cells from preferring the rear. The advice is to fly none. The rule must gain 0.5 ha on both halves and all of them already fail on this one, and a close relative of the first, `learnquit2+leftover+most+score5_1_0`, gained only 0.09 ha over `most+score0_1_0` on the confirmation half in the first round.

**What was learned**

- *Isolated cells first* does not help. Used for every new cell it costs 0.62 ha on the screen, and during the first four drops 0.17. As a small weight (`sparse1`, `sparse2`) it changes almost no flight.
- *Rear of the fire first* costs 1.05 ha as a strict order. As a weight of 20 levels it changes 141 of the 480 areas, 70 for the better and 71 for the worse, and the mean stays the same.
- *Only during the first drops*, a strict order costs less than during the whole hour, but it is never better than the reference. Oldest cells first during four drops costs 0.71 ha.
- *Most open edges per expected drop* costs 0.57 ha when it chooses the focus and 1.07 when it only chooses the new cell.
- *Sharing foci*: going to another focus changes 2 of 120 areas after finishing started cells.
- *Giving up on cells that resist* is the only gain, and the first round had already found it.

The hints of the search describe the drops that helped once the future was known. Turned into a fixed order they do not say which isolated or rear cell is worth the water, at least with the terms tried here.

Screen, 120 scenarios, against `finish_urgent_heuristic` (40.13 ha):

| Rule | Mean ha | Difference | 95 % | Better / equal / worse |
|---|---|---|---|---|
| `learnquit2+most+rear20` | 39.77 | −0.36 | [−1.51, 0.73] | 22 / 81 / 17 |
| `learnquit2+leftover+most+rear20` | 39.81 | −0.33 | [−1.48, 0.79] | 21 / 80 / 19 |
| `learnquit2+leftover+most+score0_1_0` | 39.81 | −0.33 | [−0.92, 0.07] | 10 / 104 / 6 |
| `most+elsewhere+rear20` | 40.06 | −0.07 | [−1.13, 0.96] | 19 / 82 / 19 |
| `leftover+most+rear20` | 40.08 | −0.06 | [−1.12, 1.02] | 19 / 80 / 21 |
| `most+rear20` | 40.08 | −0.06 | [−1.11, 1.0] | 19 / 82 / 19 |
| `most+sparse1` | 40.08 | −0.05 | [−0.11, −0.01] | 4 / 115 / 1 |
| `most+sparse2` | 40.13 | +0.00 | [−0.08, 0.09] | 4 / 113 / 3 |
| `elsewhere+most+score0_1_0` | 40.15 | +0.02 | [0.0, 0.04] | 0 / 118 / 2 |
| `most+elsewhere+score0_1_0` | 40.15 | +0.02 | [0.0, 0.04] | 0 / 118 / 2 |
| `most+rear30` | 40.19 | +0.06 | [−0.75, 0.98] | 20 / 80 / 20 |
| `most+sparse6` | 40.25 | +0.12 | [−0.16, 0.52] | 10 / 99 / 11 |
| `most+rear60` | 40.26 | +0.12 | [−0.67, 0.94] | 19 / 80 / 21 |
| `most+rear40` | 40.29 | +0.16 | [−0.58, 0.95] | 16 / 83 / 21 |
| `early4_isolated+most+score0_1_0` | 40.31 | +0.17 | [0.0, 0.52] | 0 / 116 / 4 |
| `most+early4_isolated+score0_1_0` | 40.31 | +0.17 | [0.0, 0.52] | 0 / 116 / 4 |
| `early4_focusgain+most+score0_1_0` | 40.33 | +0.20 | [−0.46, 0.89] | 18 / 84 / 18 |
| `most+early4_rear60+score0_1_0` | 40.33 | +0.20 | [−0.46, 1.12] | 15 / 90 / 15 |
| `most+early4_rear20+score0_1_0` | 40.35 | +0.22 | [−0.37, 1.09] | 14 / 92 / 14 |
| `most+rear5` | 40.35 | +0.22 | [−0.46, 1.13] | 13 / 96 / 11 |
| `most+rear10` | 40.38 | +0.24 | [−0.68, 1.34] | 18 / 86 / 16 |
| `most+early4_focusgain+score0_1_0` | 40.49 | +0.36 | [−0.3, 1.21] | 18 / 83 / 19 |
| `most+focusrear+score0_1_0` | 40.53 | +0.40 | [−0.18, 1.28] | 12 / 94 / 14 |
| `elsewhere+focusgain+most+score0_1_0` | 40.58 | +0.44 | [−0.07, 1.03] | 18 / 80 / 22 |
| `most+early4_isolated+early4_firerear+score0_1_0` | 40.59 | +0.46 | [−0.25, 1.43] | 17 / 87 / 16 |
| `early4_firerear+most+score0_1_0` | 40.61 | +0.47 | [−0.34, 1.55] | 17 / 86 / 17 |
| `most+early4_firerear+score0_1_0` | 40.62 | +0.48 | [−0.33, 1.56] | 17 / 86 / 17 |
| `early4_isolated+early4_firerear+most+score0_1_0` | 40.65 | +0.52 | [−0.31, 1.68] | 17 / 87 / 16 |
| `most+early8_isolated+score0_1_0` | 40.69 | +0.56 | [0.15, 1.25] | 6 / 97 / 17 |
| `focusgain+most+score0_1_0` | 40.70 | +0.57 | [−0.03, 1.24] | 17 / 80 / 23 |
| `most+isolated+score0_1_0` | 40.75 | +0.62 | [0.17, 1.28] | 6 / 91 / 23 |
| `together+focusgain+most+score0_1_0` | 40.77 | +0.63 | [−0.01, 1.34] | 17 / 79 / 24 |
| `early4_old+most+score0_1_0` | 40.84 | +0.71 | [0.0, 1.81] | 0 / 113 / 7 |
| `most+early4_old+score0_1_0` | 40.84 | +0.71 | [0.0, 1.81] | 0 / 113 / 7 |
| `most+early4_farhead+score0_1_0` | 40.88 | +0.75 | [−0.82, 3.02] | 18 / 84 / 18 |
| `early4_farhead+most+score0_1_0` | 40.97 | +0.83 | [−0.81, 3.23] | 18 / 83 / 19 |
| `most+elsewhere+focusgain+score0_1_0` | 41.17 | +1.03 | [0.37, 1.89] | 16 / 79 / 25 |
| `most+firerear+score0_1_0` | 41.18 | +1.05 | [−0.33, 2.66] | 17 / 76 / 27 |
| `most+focusgain+score0_1_0` | 41.20 | +1.07 | [0.4, 1.87] | 16 / 78 / 26 |
| `most+small+firerear+score0_1_0` | 41.23 | +1.10 | [0.27, 2.22] | 15 / 75 / 30 |
| `early8_isolated+early8_firerear+most+score0_1_0` | 41.38 | +1.24 | [0.09, 2.8] | 16 / 76 / 28 |
| `most+farhead+score0_1_0` | 41.54 | +1.41 | [−0.82, 4.2] | 18 / 76 / 26 |
| `most+isolated+firerear+score0_1_0` | 41.58 | +1.45 | [0.44, 2.81] | 13 / 75 / 32 |
| `most+isolated+old` | 42.94 | +2.81 | [0.61, 5.59] | 17 / 75 / 28 |

The rows, the lists of variants, the splits and the script that flew them are in `runs/rules-round2-20261225/`, outside Git; `flight-commands.sh` there has the commands in order.

## First round: variants taken to the confirmation half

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
- **Giving up on a cell that does not go out** gives 0.1 to 0.2 ha, too little to justify another condition.

### Limits

- The water model favours direct attack: a cell that is put out never lights again (D-108).
- On EMSR837 and EMSR590, flown once afterwards, `finish_urgent_heuristic` gains nothing over direct attack: −0.03 ha [−0.50, +0.38] ([EVALUATION](../../docs/EVALUATION.md#the-networks-against-the-best-written-rule-d-131-2026-12-25)).
- The means recorded for D-107 are 43.19 ha on training and 70.90 on selection (three seeds, D-107 in [DECISIONS](../../docs/DECISIONS.md)). They are next to 43.38 and 71.54 for `finish_urgent_heuristic`; the paired comparison is in EVALUATION.
- Where water does not act on burning cells, both rules follow the blind hold-aware rule. That case has a test but was not flown.

## Commands

From the root of the repository, with `RUNS` the folder that holds the scenario family and `water-free-20261126`, and `OUT` a folder outside Git:

```sh
python -m experiments.rules.fly design fair direct most+dim+near:burning_only --runs $RUNS --out $OUT
python -m experiments.rules.check_references design --runs $RUNS --out $OUT
python -m experiments.rules.summarize design --out $OUT --short
python -m experiments.rules.summarize training --out $OUT --rules finish_urgent_heuristic finish_dimmest_heuristic --by-growth
```

The stages are `design`, `confirmation`, `training` (the first two together) and `selection`. The scenarios and the recorded flights are not published yet, and the invented family does not work here. The references are checked on the three stages: 1,056 of 1,056 areas equal for each. The rows of every flight are in `runs/rules-20261225/`, outside Git.

The summary checks that every rule and both references list the same unique
scenario IDs in the same order before calculating paired differences.
