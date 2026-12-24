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
