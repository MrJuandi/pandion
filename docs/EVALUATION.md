# Evaluation

How policies are compared, and the results of the main configuration (D-107). Everything measured on the way to it, including what did not work, is in [EVALUATION_HISTORY.md](EVALUATION_HISTORY.md).

- [Where the evidence stands](#where-the-evidence-stands)
- [Results of the main configuration](#results-of-the-main-configuration)
- [Protocol](#protocol)
- [Runs that no longer exist](#runs-that-no-longer-exist)

## Where the evidence stands

Written on 2026-12-24, last changed on 2026-12-29. Differences are hectares burned by the policy (mean of three networks) minus the rule; negative means the policy burns less. All of it is inside this simulator, and before its slope error was corrected unless the row says otherwise.

| Question | Answer | Evidence |
|---|---|---|
| Does the policy beat the rule with the same observation, without the learned maps? | **Yes**, on unseen fires and on the reserved ones | −3.66 [−5.39, −2.20] on 312 scenarios, −1.69 on 24 |
| Is that because it chooses better? | **Mostly not.** The rule wastes drops on unburned cells. With its order corrected, the margin is small | −0.42 [−0.72, −0.15] |
| Does it beat dropping only on burning cells (direct attack)? | **Not established** | −0.33 [−0.71, +0.03] unseen; +0.06 reserved |
| Does it beat the finishing rule, the best of a search that was not allowed to use the three-drop limit? | **Not established on average on any set**, not even on its training fires | −0.29 [−0.82, +0.10] unseen; −0.19 [−0.77, +0.36] training. Against the rule that knows the limit: −0.27 [−0.81, +0.12] unseen |
| Does it beat direct attack on difficult fires? | Yes where it trained; **not established** elsewhere. The finishing rule does the same | −5.55 [−7.24, −3.83] against −0.93 [−2.33, +0.71] |
| Has it memorised its fires? | **Not clear.** Networks that did not train on a fire kept 80 % of the advantage over direct attack, with a very wide interval | +0.83 [−1.01, +3.35] outside minus inside ([result](GENERALISATION_PLAN.md#result-2026-12-25-not-clear)) |
| Do the rules keep their order when the slope error is corrected? | **Yes.** On 960 training cases every rule burns about 1.5 ha less, in the same order. The D-107 networks [keep their place too](../experiments/corrected-family/README.md#do-the-networks-keep-their-place) | Finishing rule with the limit: 46.58 before, 45.12 after ([detail](../experiments/corrected-family/README.md#results)) |
| Do networks trained with the corrected physics, more areas and 500 updates beat the finishing rule with the limit? | **Not shown.** They tie on the selection fires, and the criterion written before was not met | −0.08, +0.50 and −0.22 for the three seeds, mean +0.07 ([detail](NEXT_TRAINING.md#step-3-in-detail)) |
| Do networks trained on the corrected baseline, with 700 updates, beat that rule on ten areas set apart? | **Not established, but promising.** The criterion written before was met; the interval includes zero | −0.79 [−3.19, +1.61] on 185 cases that grow; −1.00, +0.03 and −1.40 for the three seeds ([detail](NEXT_TRAINING.md#result-of-step-5-2026-12-27)) |
| Does it help to try out every decision in training, also with other weather and new fires? | **Yes, by the criterion written before**, with three seeds. The two recipes tie with each other | Minus the previous networks: −0.88 [−1.31, −0.44] and −0.91 [−1.81, −0.00] ([detail](NEXT_TRAINING.md#step-7-in-detail)) |
| Do those networks beat the finishing rule on the ten areas? | **Not established.** The mean lead doubles, but the interval includes zero | −1.67 [−4.09, +0.76] and −1.70 [−4.00, +0.60] ([detail](NEXT_TRAINING.md#step-8-in-detail)) |
| Is one network for each aircraft better than one for both? | **No difference shown** on the same ten areas, so the single network stays | +0.21 [−2.24, +2.67] for separate networks; +2.04 and −1.61 for the two seeds ([detail](../experiments/teams/README.md#results)) |
| Do the networks of the corrected baseline keep their place against the rule with stronger wind, drier fuel, failed drops or one aircraft less? | **No change shown** in any of 15 conditions, with wide intervals | From −1.05 to +1.75 ha; the worst is wind × 1.5, +1.75 [−1.50, +5.00] ([detail](#do-the-networks-hold-in-other-conditions-2026-12-27)) |
| Do the networks beat the finishing rule on the new difficult areas? | **Untested.** The one-time final test is closed; its networks are fixed (D-172) | [22 areas, 704 cases](NEW_FIRES.md#larger-final-test-2026-12-26) (D-163) |
| Would any of this hold on a real fire? | **Unknown.** The fire and water models were never validated for it | [DATA_AND_VALIDATION.md](DATA_AND_VALIDATION.md) |

The intervals of the first, third and fourth rows resample mapped areas and training seeds; the second, mapped areas; the fifth, starting configurations. Those of the ten areas set apart are t intervals over areas.

## Results of the main configuration

### Free-water networks (D-107, 2026-11-26)

The measurement of the rules on the same physics comes just before this one, in [the history](EVALUATION_HISTORY.md#burn-map-policy-against-the-fair-rule-2026-11-26).

Free-water network (D-107, `runs/geographic-free-water-20261126`, criterion written first): the D-104 recipe from scratch (seed 42, 250 updates) on water on burning cells, no drop cap, no rekindling, with full freedom between pre-wetting and burning targets. Selection curve 75.54, 75.41, 73.66, 74.34, 72.63, 72.48, 72.70, 70.84, 71.92, 70.43 ha; weights of update 250 kept. No decision exceeded the 320-action ceiling. Flown deterministically on the same physics as the rules (`fly.py`, `compare.py`); policy minus rule, 95 % bootstrap over incident groups (better/equal/worse):

| Mean burned ha | Selection (128) | Training scenarios (928) |
|---|---|---|
| Free-water policy | 70.43 | 43.38 |
| Fair rule, mixed targets | 79.92 (−9.49 [−11.50, −7.48], 90/35/3) | 48.84 (−5.46 [−7.21, −3.93], 553/336/39) |
| Fair rule, burning cells only | 73.90 (−3.47 [−7.38, −0.77], 49/63/16) | 45.44 (−2.06 [−3.40, −1.04], 298/527/103) |
| `hold_aware_heuristic`, burning cells only (knows the hold limits) | 72.99 (−2.56 [−4.84, −0.86]) | 44.45 (−1.07 [−1.75, −0.45]) |
| No intervention | 98.02 | 59.27 |

The policy beats every rule that existed then on both sets (a later rule ties it: D-131), including the direct-attack rule that knows the hold limits, with intervals that exclude zero. Limits: one seed; selection also chose the weights and the policy trained on the other set, so this is "on development data"; the unseen activations were not flown; the physics is optimistic for direct attack (no rekindling), so the margin is for this simulator only.

Two more seeds of the same recipe (43, 44; run in parallel, `seeds.sh`): selection bests 71.18 and 71.08 ha (updates 225), flown on the same scenarios. Policy minus rule per seed, then for the mean of the three seeds per scenario:

| Seed | Selection − fair rule | Selection − burning-only rule | Training − fair rule | Training − burning-only rule | Training − hold-aware burning-only |
|---|---|---|---|---|---|
| 42 | −9.49 [−11.50, −7.48] | −3.47 [−7.38, −0.77] | −5.46 [−7.21, −3.93] | −2.06 [−3.40, −1.04] | −1.07 [−1.75, −0.45] |
| 43 | −8.74 [−10.29, −7.38] | −2.72 [−6.48, +0.86] | −6.09 [−7.99, −4.49] | −2.70 [−4.03, −1.64] | −1.71 [−2.47, −1.03] |
| 44 | −8.84 [−9.77, −7.58] | −2.82 [−5.63, −0.12] | −5.39 [−7.10, −3.90] | −1.99 [−3.20, −1.01] | −1.00 [−1.55, −0.35] |
| Mean of 3 (70.90 / 43.19 ha) | −9.03 [−10.33, −7.68] | −3.00 [−6.52, +0.01] | −5.65 [−7.40, −4.15] | −2.25 [−3.51, −1.27] | −1.26 [−1.82, −0.67] |

Reading: all three seeds beat the fair rule on both sets with wide margins, and beat both burning-only rules measured then on the 928 training scenarios. On the 128 selection scenarios (four incidents) every seed is about 3 ha better than the burning-only rule, but the interval of seed 43 and of the three-seed mean reaches zero, so against that rule the selection win is not established. Against `hold_aware_heuristic` burning-only all intervals exclude zero. Development data only; the unseen activations have not been flown.

Unseen incidents for the free-water seeds (`UNSEEN_CRITERION.md`, written before flying; `unseen.py`, `unseen_compare.py`): the three frozen seeds and the rules on EMSR837 (288 scenarios) and EMSR590 (24), same physics, two aircraft; intervals resample AOI blocks (EMSR590 is one block, so it has no interval). Both activations are unseen by these weights, but both were used in earlier comparisons, and EMSR590 also chose the weights of earlier policies.

| Mean burned ha (312) | Value | Three-seed policy minus it |
|---|---|---|
| Policy, mean of three seeds | 35.02 | — |
| Fair rule, mixed targets (primary) | 38.68 | −3.66 [−5.38, −2.21] (204/102/6) |
| Fair rule, burning cells only | 35.35 | −0.32 [−0.67, −0.01] (72/189/51) |
| `hold_aware_heuristic`, burning cells only | 35.51 | −0.49 [−0.78, −0.23] (72/186/54) |
| `heuristic`, mixed | 39.70 | |
| No intervention | 46.13 | |

Every seed beats the fair rule on its own (−3.56 to −3.81). Against the burning-only rule the margin is small: −0.28, −0.22, −0.47 for seeds 42, 43, 44, with only seed 44's interval below zero; on EMSR837 alone the three-seed interval reaches zero (−0.25 [−0.58, +0.05]); on EMSR590 the policy is 1.21 ha better (no interval). So on unseen incidents the learned policy clearly beats the fair rule and is about as good as the simplest direct-attack rule, a little better on average. Two activations only.

### Free-water networks after the D-116 fixes (2026-12-22)

Two of the D-116 fixes change what the D-107 networks see: a knocked-down cell no longer reappears as burning, and equally bright sources are resolved by wind and slope instead of map position. The three frozen networks and the four rules that fly the aircraft were flown again on the same 312 unseen scenarios, without retraining. The code before the fixes gave the stored results exactly on a sample of 16 scenarios (seed 42 and the burning-only rule).

| | Stored | After the fixes |
|---|---|---|
| Network flights that change | | 1 of 936 (`geographic-dev-emsr837_aoi07-02-mf02`, seed 42: 423 to 420 ha) |
| Rule flights that change | | 0 of 1,248 |
| Policy, mean of three seeds | 35.021 ha | 35.018 ha |
| Minus fair rule, mixed targets | −3.661 | −3.664 |
| Minus fair rule, burning cells only | −0.325 | −0.328 |
| Minus `hold_aware_heuristic`, burning cells only | −0.485 | −0.488 |

The one change comes from the brightness rule: flown with that fix alone, the networks give the same result. The tables above keep the stored values. The selection and training scenarios of D-107 and the policies of D-97 to D-104, which also use these target features, were not flown again.

### Packaged evaluation of the main configuration (D-121, 2026-12-24)

`experiments/headline-d107/evaluate.sh` flew the three frozen D-107 networks and the rules again with the current code: 312 unseen scenarios and 120 development scenarios. No training, and the reserved split was not opened.

- **Against the stored flights:** of 2,496 on the unseen scenarios one differs, the one already reported after D-116 (`geographic-dev-emsr837_aoi07-02-mf02`, seed 42: 423 to 420 ha). The 360 network flights on development scenarios are identical.
- **Two intervals:** resampling the ten mapped areas repeats the published ones. Resampling scenarios narrows the one against the fair rule (−3.66 [−4.46, −2.97]) but takes the one against direct attack alone across zero (−0.33 [−0.66, +0.06]; by area [−0.68, −0.01]). That advantage is therefore not established.
- **Limit of the interval by scenario:** it treats the ignition variants of one base configuration as independent. Drawing the 80 base configurations with all their variants instead (10,000 bootstrap resamples, seed 0, 95 % percentiles) gives [−4.73, −2.73] against the fair rule, [−0.67, +0.03] against direct attack and [−0.89, −0.08] against the hold-aware rule on burning cells. No conclusion changes.
- **Training seeds** (added after the audit of D-128): these intervals take the three networks as fixed. Resampling the seeds together with the mapped areas (`summarize --blocks --seed-intervals`) gives [−5.39, −2.20] against the fair rule, [−0.71, +0.03] against direct attack and [−0.83, −0.18] against the hold-aware rule on burning cells. The interval against direct attack by area now includes zero too. With three seeds this is still a little narrow.
- **Few areas** (same date, `--few-blocks`): with ten areas a bootstrap interval is too narrow ([RELATED_WORK](RELATED_WORK.md#4-generalisation-with-few-training-environments)). A t interval between areas gives [−5.61, −1.71] against the fair rule, [−0.72, +0.07] against direct attack and [−0.82, −0.15] against the hold-aware rule on burning cells; an exact sign-flip test gives p = 0.002, 0.09 and 0.008. Three ways of being careful agree: the advantage over direct attack is not established, and the one over the fair rule is.
- **D-85 by mapped area** (nine areas, stored flights): −3.09 [−6.24, −0.80] against the downwind heuristic and −0.03 [−0.32, +0.23] against the hold-aware rule. With nine or ten areas these intervals are approximate too.

### Reserved test (D-124)

The reserved fires EMSR592 (France) and EMSR600 (Italy), 24 scenarios, were flown once on 2026-12-24 with a criterion fixed before (D-124, D-125).

| Mean burned ha | Policy | Fair rule | Direct attack | Downwind | No aircraft |
|---|---|---|---|---|---|
| Reserved fires (24) | 3.56 | 5.25 | 3.50 | 5.21 | 10.58 |
| Unseen activations (312) | 35.02 | 38.68 | 35.35 | 39.70 | 46.13 |

- **Against the fair rule: met.** −1.69 ha, 99 % upper limit −0.50 with the 10,000 draws of the criterion (−0.46 counting every possible draw), lower in both fires; better in 12 scenarios, equal in 12, worse in none.
- **Against direct attack: not worse by 1 ha or more** (+0.06 ha, upper limit +0.15), **and not better:** equal in 21 scenarios, worse in 3.
- **Limit:** the fires were easy. They start at 3.21 ha and direct attack stopped 22 of 24 without growth, so the comparison with direct attack says little about difficult fires.

These fires are no longer unseen and cannot confirm a later policy. Full tables, reading and files: [RESERVED_TEST.md](RESERVED_TEST.md#result).

### D-107 against direct attack by difficulty (2026-12-24)

`runs/difficulty-d107-20261224` (`analyse.py`, `gap.py`, `power_holdout.py`; outputs `summary.txt`, `gap.txt`, `power_holdout.txt`). Stored flights only: nothing was flown or trained. The bands of growth without aircraft are those fixed on 2026-11-24, before D-107, and use no controller, so they favour neither side.

Policy (mean of three seeds) minus direct attack, in hectares; intervals are 95 % by starting configuration:

| Growth without aircraft | Unseen (312) | Selection (128) | Training (928) |
|---|---|---|---|
| Up to 2 ha | +0.01 [0.00, +0.03], n = 101 | 0.00, n = 16 | +0.01 [0.00, +0.02], n = 244 |
| 2 to 10 ha | −0.01 [−0.13, +0.13], n = 77 | 0.00, n = 27 | −0.06 [−0.13, −0.01], n = 194 |
| 10 to 50 ha | −0.65 [−1.35, +0.01], n = 78 | −2.71 [−6.15, −0.16], n = 16 | −2.54 [−3.20, −1.90], n = 213 |
| Over 50 ha | **−0.93 [−2.33, +0.71]**, n = 56 | −4.94 [−8.21, −1.52], n = 69 | **−5.55 [−7.24, −3.83]**, n = 277 |
| All | −0.33 [−0.67, +0.03] | −3.00 [−4.95, −1.07] | −2.25 [−2.87, −1.65] |

- **More than half of the unseen cases cannot tell the two apart.** In 178 of 312 the fire grows 10 ha or less, and direct attack stops nearly all of them at the start.
- **On difficult unseen fires there is a small advantage that is not established.** Better in 34 of 56, equal in 3, worse in 19. By mapped area the interval is [−1.37, −0.32], but only five areas have such cases, and an exact sign-flip test over them gives p = 0.125.
- **The advantage falls from 5.6 to 0.9 ha outside training, and size does not explain it:** training cases weighted to the sizes of the unseen ones still give −5.6 ha, and selection cases −5.0.
- **The seeds disagree:** in 39 % of the difficult unseen cases they differ by more than 5 ha. One case (`emsr837_aoi07-06-mf01`: 227, 345 and 225 ha against 227) moves the mean from −1.65 to −0.93.
- **Against the fair rule** the policy is better in every band of growth: −8.63 ha over 50 ha on the unseen scenarios.

Reading: either the network has memorised part of its fires or the unseen areas differ in some other way. A later comparison supports the second: a rule without weights loses its advantage there too ([FIRE_TYPES](FIRE_TYPES.md#networks-against-direct-attack)). EMSR837 has 51 of the 56 difficult unseen cases, in four separate burnt areas, where the mean difference goes from −2.3 to +0.3 ha. Among the training activations with five or more difficult cases it goes from −14 to +1 ha, so a single one says little. The selection fires, which were not trained on, point to the second explanation, but they chose the weights and are optimistic. The experiment made to separate both (D-126) ended "not clear": it shows no strong memorising and does not rule it out ([result](GENERALISATION_PLAN.md#result-2026-12-25-not-clear)).

Limits: `gap.py` was written after seeing the first table and is exploratory. The training and selection flights were made before the fixes of D-116. A split by map edge, chosen after seeing the data: 24 of the 56 difficult unseen fires reach the edge of the map without aircraft, and there the difference is +0.57 ha [−1.99, +3.35] (resampling starting configurations), against −2.06 [−3.60, −0.46] in the other 32; training does not support that the edge is the cause (−6.01 with edge, −5.47 without).

### Which fires are difficult, and who does better in each kind (2026-12-25)

Full tables: [FIRE_TYPES.md](FIRE_TYPES.md). Stored flights only (`runs/fire-types-20261225`). The difficult cases are intense fires in dry shrub: the intensity at the foci alone separates them from the easy ones with AUC 0.93, and the wind and the slope say little. Against direct attack the networks gain only there: −1.19 ha [−1.99, −0.71] in the 76 difficult unseen cases, −6.27 [−8.25, −4.50] in the 331 of training, and nothing in the easy ones. Against the finishing rule there is no established difference: −0.98 [−1.98, +0.26] and −1.11 [−2.02, −0.33] with this definition of difficult, and +0.33 [−0.43, +1.22] in training when the difficult cases are chosen by their intensity. Outside training the advantage over direct attack shrinks, but that of the finishing rule, which has no weights, shrinks as much (−5.16 to −0.21), so the shrinking alone is no sign of memorising.

These bands come from the share of the growth that the fair rule avoids, not from the growth as in the section above, so their figures are not the same.

### Audit of the simulator and the training (D-128, 2026-12-24)

Two independent audits read the code and measured what they suspected, one on the simulator and one on the training and the rules. Every figure below was flown again with separate code, unless it says otherwise. Neither found a leak of hidden or future state, nor an error in the learning. The reserved fires were not used. Scripts and flights: `runs/audit-20261224` (`check/` holds the second measurement).

**The fair rule is weak because of its order.** It ranks burning and unburned cells together by brightness. A strong enough drop closes every edge of a burning cell, but only the way into an unburned one, and 3,145 of its 4,495 orders on the unseen scenarios (70 %) go to unburned cells. The variant "burning first" keeps the same inputs and targets and takes an unburned cell only when no burning one is available. It was written after seeing the results, so it is a diagnosis and not a new reference.

| 312 unseen scenarios | Burned ha | Policy − rule | 95 % by mapped area | 95 % by scenario | Better / equal / worse |
|---|---|---|---|---|---|
| Fair rule, any target | 38.68 | −3.66 | [−5.33, −2.16] | [−4.47, −2.97] | 204 / 102 / 6 |
| Fair rule, burning first | 35.45 | −0.42 | [−0.72, −0.15] | [−0.75, −0.05] | 80 / 185 / 47 |
| Direct attack (burning only) | 35.35 | −0.32 | [−0.66, −0.01] | [−0.65, +0.06] | 72 / 189 / 51 |

About nine tenths of the margin over the fair rule disappear with that change. The margin in the reserved test (−1.69) may have the same cause, because direct attack burned 3.50 ha there and the fair rule 5.25; it was not flown. The two small margins are the ones that describe the policy. The mean against direct attack is −0.325, published as −0.33. The intervals are resampled again here, so they differ from the published ones by up to 0.05.

**Direct attack leaves cells half done.** A cell with one insufficient drop goes behind every untouched cell. If the rule finishes a started cell first, up to three drops, it burns 1.34 ha less on selection ([−4.38, +0.85] by fire, [−2.52, −0.18] by scenario) and 0.52 less on 155 training scenarios ([−1.31, +0.29] by fire). On the unseen scenarios it gains nothing (+0.23 [−0.21, +0.71] by area). The audit, with more flights and slightly different ties, measured −2.35 on the 490 training scenarios that grow over 10 ha. That rule has no weights and also gains less on the unseen fires, which suggests that those fires are unusual; it does not rule out that the network memorises.

This matters for the generalisation check (D-126). On its ten training fires, the published networks compare like this (mean of three seeds, 95 % by fire, `check/ten_fires.py`):

| Growth without aircraft | Cases | Network − direct attack | Network − the rule that finishes started cells |
|---|---|---|---|
| Over 50 ha | 230 | −5.86 [−8.96, −2.97] | −1.59 [−2.87, +0.11] |
| 10 to 50 ha | 64 | −2.55 [−4.28, −1.43] | −1.51 [−2.70, −0.47] |
| All | 384 | −3.93 [−6.62, −1.98] | −1.19 [−2.28, −0.22] |

About three quarters of the advantage on difficult fires, even where the networks trained, is a weakness of direct attack. The question of D-126 stayed as written, but what was at stake is smaller than 5.9 ha. In its [result](GENERALISATION_PLAN.md#result-2026-12-25-not-clear), the five new networks do not beat this rule on the difficult cases, nor on the fires they trained on.

**The fire runs too fast on slopes.** Pyretechnics gives the rate along the ground, and the grid divides the horizontal distance by it. The missing factor is 1/√(1 + s²), where s is the slope in the direction of travel. On an inclined plane without wind, Pandion is 4 % too fast at a slope of 0.3 and 16 % at 0.6 against Pyretechnics' own solver, which agrees with the formula. Flown again with the factor:

| 312 unseen scenarios | Published | Corrected | Policy − this, published | Corrected |
|---|---|---|---|---|
| Policy, mean of three seeds | 35.02 | 34.00 | | |
| Fair rule | 38.68 | 37.58 | −3.66 | −3.59 |
| Direct attack | 35.35 | 34.31 | −0.32 | −0.32 |
| Fair rule, burning first | 35.45 | 34.41 | −0.42 | −0.41 |
| No aircraft | 46.13 | 44.87 | −11.11 | −10.87 |

The areas are about 3 % too large and the differences hold. The rules flew all 312 scenarios. The networks flew the 99 where the untreated fire or a rule changed, and 27 of the other 213 as a control, where 1 of 81 flights changed; the rest are taken as unchanged. Nothing was trained with the corrected fire. New trainings use the corrected fire (D-129); the main configuration keeps the old one, so that its results can be repeated.

**One unseen area is almost one fire.** EMSR837 AOI17 has few cells where a fire may start: the 87 foci of its 32 scenarios use 18 different cells. It is also the area with the largest margin over the fair rule (−9.04 ha). Without it the margins are −3.05 against the fair rule, −0.42 against direct attack and −0.49 against burning first. The intervals by mapped area already treat it as one block.

**Found by the audits and not measured again:**

- The learned arrival map was fitted without the turned and mirrored copies used in training, where its log loss near the fire rises from 0.150 to 0.173 (10 minutes) and from 0.496 to 0.550 (by the end), on 22 selection scenarios. The networks therefore train with a slightly worse map than the one they fly with. The effect on the results is unknown. Both sides of the generalisation check share it.
- A drop on a cell that looks alight but whose edges are already held is not listed in `known_burning_drops`: 3 of 1,418 drops of the fair rule. Listing them changed none of 156 flights.
- The rule that keeps two aircraft two cells apart (D-63) does not handicap the rules: allowing closer targets makes the fair rule 0.94 ha worse and direct attack 0.04 worse on 78 scenarios.
- Changing the later wind, by reversing and tripling it, changed none of 775 earlier observations. A separate solver gives the same arrival times on six scenarios.

### The networks against the best written rule (D-131, 2026-12-25)

The audit showed that both reference rules were weak, so 72 variants were tried on half of the training activations, six flew once on the other half and two were frozen before flying the selection fires ([protocol and every variant](../experiments/rules/README.md)). A criterion was then written before flying them, once, on the unseen fires. The main one, `finish_urgent_heuristic`, attacks burning cells only: first the one with most drops that is still alight; among equals, the lowest brightness minus the minutes it has burned. It has no weights, reads the same observation as the networks and does not get their learned maps.

Mean of the three networks minus the rule, in hectares:

| Scenarios | Networks | Rule | Networks − rule | 95 % by mapped area | and seeds | Better / equal / worse |
|---|---|---|---|---|---|---|
| **Unseen (312)** | 35.02 | 35.31 | **−0.29** | [−0.77, +0.06] | [−0.82, +0.10] | 58 / 190 / 64 |
| Selection (128) | 70.90 | 71.54 | −0.64 | [−1.48, +0.20] | [−1.52, +0.47] | 34 / 61 / 33 |
| Training, confirmation half (448) | 46.49 | 46.66 | −0.17 | [−0.79, +0.51] | [−0.91, +0.62] | 99 / 248 / 101 |
| Training (928) | 43.19 | 43.38 | −0.19 | [−0.58, +0.20] | [−0.77, +0.36] | 217 / 509 / 202 |

On the fires that grow over 50 ha without aircraft: −1.22 [−2.25, +0.82] unseen (56), −1.07 [−2.72, +0.20] selection (69) and +0.30 [−0.90, +1.63] training (277). The intervals resample mapped areas on the unseen and selection fires and whole activations on the training ones, in the table too.

- **No set shows an advantage of the networks on average**, including the 928 scenarios they trained on, where they would have it if they had learned something the rule does not do. By the criterion, there is no established difference. That is not a proof that they are equal: the 90 % intervals leave room for the networks to be up to 0.7 ha better on the unseen fires and 1.4 on the selection ones.
- **Single cases decide the means.** The −0.29 ha on the unseen fires comes from one scenario (`emsr837_aoi07-06-mf01`, −83 ha); without it the mean is −0.03 [−0.21, +0.17]. On the selection fires, which chose the weights, the last checkpoint of each network instead of the chosen one leaves −0.10 of the −0.64 ha.
- **Easy cases hide the size of the differences.** In 178 of the 312 unseen cases the fire grows 10 ha or less and nothing separates the good controllers. In the other 134 the networks burn 7.01 ha less than the fair rule [−9.67, −4.78], 0.76 less than direct attack [−1.39, −0.05] (a t interval over areas includes zero) and 0.68 less than the finishing rule [−1.56, +0.19].
- **One subgroup does, in the training fires.** Where the fire grows 10 to 50 ha without aircraft, the networks burn 1.24 ha less than the rule [−1.97, −0.66] in the 213 training cases and 1.76 less [−2.64, −0.84] in the 78 of the confirmation half. In the 78 unseen cases of that size it is −0.29 [−0.99, +0.22], and above 50 ha of growth the training fires show nothing (+0.30 [−0.90, +1.63]). It is exploratory: one of several bands, without a correction for looking at many, in fires the networks trained on. An interval that includes zero does not prove that two controllers are equal either.
- **The rule does not beat direct attack on the unseen fires** either: −0.03 [−0.50, +0.38], against −2.36 on selection and −2.12 [−3.84, −0.99] on the confirmation half. On the unseen fires every good controller ends within 0.6 ha.
- **The rule is not the strongest one possible.** The search could not use any constant of the water model. An external review added one: a cell that has taken three drops and is still alight goes last. On the 928 training
  scenarios it burns 43.12 ha, 0.27 less than the finishing rule [−0.46, −0.09], and the networks are level with it (+0.07 [−0.36, +0.48]; +1.04 [−0.22, +2.31] above 50 ha of growth).
  Frozen as `finish_limited_heuristic` and flown once on the others, it burns 0.35 ha less on selection and 0.02 less on the unseen fires, where the networks are level with it too: −0.27 [−0.76, +0.08]. It is the reference of the next training (D-146, [detail](../experiments/rules/README.md#with-the-three-drop-limit)).
- **What it changes:** the advantage of the networks over direct attack on training and selection (−2.25 and −3.00) comes from something that a two-line rule also does. A later claim that a network decides better has to be made against this rule.
- **Limits:** the test on the unseen fires is not fully blind, because a similar rule of the audit had flown there; the selection fires chose the weights of the networks; the rule was designed on half of the training fires. The recorded network flights were used, before the fixes of D-116, which change one flight of 936 by 3 ha.

`python -m experiments.rules.against_networks` repeats the flights and the table ([what it needs](USAGE.md#compare-rules-and-networks)). The records are in `runs/rules-20261225` and the criterion in `runs/rules-unseen-20261225`.

### One network for both aircraft or one for each: what can be said without training (2026-12-25)

Today one network gives the orders of both aircraft. Before training separate ones, two questions were put to the three D-107 networks, which were trained apart, with a criterion written before flying (`runs/teams-20261225`; `python -m experiments.teams.crossplay`). The flights are the 219 unseen and selection scenarios that grow over 10 ha without aircraft. Each network keeps watching every turn, as in training, and gives only its own orders.

| Minus the same network in both aircraft, in hectares | Unseen (134) | Selection (85) | Together |
|---|---|---|---|
| A different network in each aircraft (mean of the 6 pairs) | −0.07 [−0.29, +0.12] | −0.16 [−0.80, +0.23] | **−0.10 [−0.37, +0.09]** |
| The same network, without anything in its inputs that tells about the other aircraft | +0.15 [−0.23, +0.47] | +1.02 [+0.29, +2.17] | **+0.49 [+0.06, +0.98]** |

- **Sharing the network gives no coordination that two strangers lack.** By the criterion it does not matter (interval inside ±0.5 ha) on the unseen fires and on both sets together; selection alone, with four activations, is not clear. A t interval over areas is a little wider and goes just past −0.5 ha.
- **Knowing what the other aircraft is doing is worth little, if anything.** By the criterion it does not matter on the unseen fires, it matters on the selection ones (four areas; a t interval includes zero), and on both together
  it is not clear: the interval is above zero but the mean stays just under the 0.5 ha that the criterion asks for. Network v2 loses most (+0.83 ha together, against +0.43 and +0.20). The figure mixes what the information is worth and the
  surprise of missing it, because the networks never flew without it. Their memory still received the turns of the other aircraft, so it is not an upper limit either.
- **Corrected on 2026-12-25.** The first version of this table said +0.63, +1.07 and +0.80 ha and concluded that it did matter. The script hid the other aircraft but still left out of the inputs the cells it was flying to. An
  independent review found it; 141 of the 657 flights change, 80 of them in burned area.
- **What it does not answer:** whether separate agents would learn better. That was trained on 2026-12-27, on the corrected baseline: [no difference shown](../experiments/teams/README.md#results).

Check: of the 657 flights with the same network in both aircraft, 656 repeat the recorded area. The other is the one that the fixes of D-116 change by 3 ha.

### What the networks have learned to do (2026-12-25)

No difference on average is established between the networks and the finishing rule, which leaves open whether they do the same thing. Each D-107 network was flown again as published, and at every drop the script wrote down which cell the other two networks and the two rules would have chosen in that situation (`python -m experiments.what-networks-do.describe`, records in `runs/what-networks-do-20261225`). The scenarios are those that grow over 10 ha without aircraft on the unseen and selection fires, and 160 of the training ones. 1,134 of the 1,137 flights repeat the recorded area; the other three differ by 1, 1 and 3 ha because they were recorded before the fixes of D-116. It describes these flights, without a criterion written before.

| When there are several burning cells to choose from | Unseen and selection (219) | Training (160) |
|---|---|---|
| Same cell as another network | 52 % [46, 61] | 54 % [50, 60] |
| Same cell as the finishing rule | 46 % [41, 54] | 49 % [45, 53] |
| Same cell as direct attack | 17 % [12, 26] | 9 % [7, 10] |
| Same cell as choosing at random | 17 % | 18 % |

- **They learned on their own to finish what they started.** 92 to 94 % of their drops fall on burning cells. When some of those cells already have drops, a network chooses the same one as the finishing rule 59 % of the times, against 13 % by chance. Nobody showed them that rule, which was written a month later. With direct attack they agree no more than by chance.
- **They do not start new cells as the rule does.** When no burning cell has drops yet, they agree 29 % of the times, against 22 % by chance, and in training 18 % against 24 %.
- The table leaves out waits. Counting them as a choice, a network does the same as another 41 % of the times and as the rule 29 %.
- **Where they differ, they choose isolated cells.** Among more than four burning cells, 0 being the one with fewest burning neighbours within two cells and 1 the one with most, the networks then choose at 0.22 and the rule at 0.48 (0.25 and 0.45 in training). They also insist less on the cell that has burned longest (0.41 against 0.83). Written as a rule, preferring isolated cells gains nothing ([second round of rules](../experiments/rules/README.md#second-round)).
- **They agree less as the fire grows:** with 2 to 4 burning cells two networks choose the same one 71 % of the times, and with more than 15, 35 %. The mean areas are almost the same, so many of those choices are worth the same.
- **Two of the three often wait** with water on board and a burning cell to attack, which the rule never does: 2,951 and 1,909 times in the 219 scenarios, against 73 for the third. The next section measures what it costs.

### Do the networks lose area by waiting? (2026-12-25)

A network can wait with water on board while cells burn. In one unseen scenario v1 drops once, waits the rest of the hour and 18 ha burn, against 3 with the other two. One cause is the way of choosing: waiting is one action and dropping is split among many cells, so the most likely single action can be waiting although dropping, all cells together, is more likely. Two other ways of choosing were flown with the same weights and a criterion written before (`runs/waits-20261225`; `python -m experiments.what-networks-do.waits`).

| Mean of the three networks, ha | Training, design (160) | Unseen (312) | Selection (128) |
|---|---|---|---|
| As published: the most likely action | 78.40 | 35.02 | 70.90 |
| Wait only if waiting is more likely than everything else together | 78.32 | 34.96 | 70.82 |
| Never wait with a burning cell to attack | 78.57 | not flown | not flown |
| **Second row minus the first** | −0.08 [−0.17, +0.01] | **−0.06 [−0.13, +0.004]** | −0.08 [−0.16, −0.01] |

- **Not confirmed.** The criterion asked for an upper limit below zero on the unseen fires, and it is just above. If there is a gain, it is under 0.2 ha, so the published way of choosing stays.
- **Waiting is mostly harmless.** The second way takes away half of the waits of v1 and four fifths of those of v2, and their means move by about 0.1 ha. Forbidding them makes v2 1.0 ha worse on the training fires [+0.3, +1.7], v3 0.1 worse and v1 0.6 better [−1.7, +0.5], so no network clearly gains from it. The rare bad ones cost a lot (15 and 19 ha in one unseen scenario each).
- **It does not explain the tie with the finishing rule:** −0.36 [−0.88, +0.02] on the unseen fires, instead of −0.30 as published with the same code.
- **For a next network:** decide first whether to drop and then where, so that the number of cells does not count against dropping.

### Does the finishing rule survive other conditions? (D-130 and D-132, 2026-12-25)

The simulator assumes that a drop never fails and gives one wind, one fuel moisture and two healthy aircraft. The [finishing rule](../experiments/rules/README.md) and direct attack flew the same 264 development scenarios again, one assumption changed at a time. Direct attack is the plain rule that only drops on burning cells. Nothing was tuned with the result, and EMSR837, EMSR590 and the reserved fires were not flown.

120 of the 264 scenarios belong to fires where the finishing rule was designed, so the last column leaves them out. Hectares burned; the difference is finishing rule minus direct attack, with the interval over incidents.

| Condition | Finishing rule | Direct attack | Difference, all 264 | Difference, 144 not used for the design |
|---|---|---|---|---|
| No change | 47.93 | 49.83 | −1.90 [−2.98, −1.02] | −1.62 [−2.99, −0.53] |
| 10 % of the drops fail | 48.78 | 50.51 | −1.73 [−2.66, −0.96] | −1.69 [−3.09, −0.60] |
| 20 % | 49.49 | 51.03 | −1.54 [−2.42, −0.83] | −1.75 [−3.15, −0.67] |
| 30 % | 50.73 | 52.55 | −1.82 [−2.84, −1.04] | −1.76 [−2.81, −0.91] |
| Wind × 1.25 | 59.09 | 61.18 | −2.08 [−3.07, −1.23] | −2.21 [−3.51, −1.00] |
| Wind × 1.5 | 65.45 | 67.08 | −1.62 [−2.80, −0.56] | −1.49 [−2.89, −0.09] |
| Moisture of the dead fuel × 0.75 | 56.66 | 59.04 | −2.38 [−3.42, −1.47] | −2.26 [−3.51, −1.12] |
| Moisture of the dead fuel × 0.5 | 68.10 | 71.47 | −3.38 [−4.74, −2.15] | −3.18 [−4.78, −1.62] |
| Aircraft at 75 % of the speed | 48.95 | 50.72 | −1.77 [−2.59, −1.09] | −1.67 [−2.70, −0.85] |
| Aircraft at 125 % of the speed | 47.18 | 48.92 | −1.74 [−2.87, −0.77] | −1.85 [−3.33, −0.62] |
| Refill takes twice as long | 49.94 | 51.38 | −1.44 [−2.07, −0.90] | −1.60 [−2.46, −0.89] |
| Both start at the base | 47.72 | 50.01 | −2.29 [−3.41, −1.36] | −2.24 [−3.54, −1.15] |
| Both start at the water | 48.04 | 50.28 | −2.24 [−3.22, −1.43] | −2.22 [−3.35, −1.28] |
| Second aircraft lost at the start | 52.48 | 54.06 | −1.59 [−2.35, −0.93] | −1.81 [−2.84, −0.90] |
| Second aircraft lost after 10 min | 49.50 | 50.81 | −1.31 [−2.17, −0.56] | −0.96 [−2.09, +0.11] |
| Second aircraft lost after 30 min | 48.27 | 50.07 | −1.80 [−2.82, −0.96] | −1.42 [−2.71, −0.40] |

- **The finishing rule stays ahead in every condition** on the 264 scenarios. Without the design fires it is ahead in all of them too, but losing an aircraft after 10 minutes leaves the difference unproven. A t interval over activations also leaves unproven, without the design fires, losing it after 30 minutes and wind × 1.5.
- **The weather matters far more than the rule.** Half the moisture adds about 20 ha and wind × 1.5 about 17; losing an aircraft from the start adds between 4 and 5; 30 % of failed drops, about 3.
- These are 16 comparisons of the same scenarios, not 16 independent confirmations.
- The D-107 networks never flew these conditions. Those of step 5 did, on other fires: [next section](#do-the-networks-hold-in-other-conditions-2026-12-27).

Records: `runs/stress-20261225` (`PLAN.md`, `rules-*.json`, `rules_table.py`).

### Do the networks hold in other conditions? (2026-12-27)

The three networks of [step 5](NEXT_TRAINING.md#result-of-step-5-2026-12-27) (update 700) and `finish_limited_heuristic` flew the 185 cases of the ten comparison areas that grow more than 10 ha, with the same 15 changes, one at a time. The reading was written before flying: a change weakens the networks if the difference with the rule moves up and its interval leaves out zero. Hectares; t intervals over the ten areas; negative means that the networks burn less.

| Condition | Rule | Networks | Networks minus rule | Move from no change |
|---|---:|---:|---:|---:|
| No change | 29.9 | 29.1 | −0.79 [−3.19, +1.61] | |
| 10 % of the drops fail | 32.0 | 31.5 | −0.46 [−2.34, +1.42] | +0.33 [−0.89, +1.55] |
| 20 % | 33.7 | 33.2 | −0.51 [−2.63, +1.62] | +0.29 [−0.81, +1.38] |
| 30 % | 36.7 | 36.2 | −0.54 [−3.01, +1.93] | +0.25 [−0.49, +0.99] |
| Wind × 1.25 | 49.8 | 49.9 | +0.13 [−2.36, +2.61] | +0.92 [−0.78, +2.62] |
| Wind × 1.5 | 63.2 | 65.0 | +1.75 [−1.50, +5.00] | +2.54 [−0.19, +5.28] |
| Moisture of the dead fuel × 0.75 | 42.9 | 43.7 | +0.82 [−2.21, +3.86] | +1.61 [−0.53, +3.76] |
| Moisture of the dead fuel × 0.5 | 59.6 | 58.5 | −1.05 [−6.05, +3.95] | −0.26 [−3.09, +2.58] |
| Aircraft at 75 % of the speed | 32.3 | 31.2 | −1.05 [−3.51, +1.42] | −0.26 [−1.40, +0.89] |
| Aircraft at 125 % of the speed | 27.4 | 27.8 | +0.32 [−1.75, +2.38] | +1.11 [−1.30, +3.52] |
| Refill takes twice as long | 36.4 | 36.3 | −0.08 [−1.56, +1.41] | +0.71 [−1.68, +3.11] |
| Both start at the base | 29.2 | 29.4 | +0.17 [−1.77, +2.12] | +0.97 [−0.77, +2.71] |
| Both start at the water | 30.0 | 30.0 | −0.07 [−1.98, +1.83] | +0.72 [−0.53, +1.96] |
| Second aircraft lost at the start | 43.5 | 43.6 | +0.05 [−3.09, +3.19] | +0.84 [−1.34, +3.02] |
| Second aircraft lost after 10 min | 33.7 | 32.6 | −1.04 [−3.57, +1.49] | −0.25 [−0.76, +0.26] |
| Second aircraft lost after 30 min | 30.7 | 29.9 | −0.79 [−3.28, +1.71] | 0.00 [−0.32, +0.33] |

- **No change is shown in any condition.** That is not a proof that the networks hold: with ten areas, moves of one or two hectares cannot be told from zero.
- **The sign to watch is strong wind.** With wind × 1.5 the three networks move up, and on average they burn more than the rule. The driest fuel does not go the same way.
- These are 15 comparisons of the same cases, not 15 independent tests.

Records: `runs/where-and-stress-20261227` (`PLAN.md`, `stress.json`, `stress.txt`).

### Where the networks lose to the rule (2026-12-27)

The same networks and rule flew 421 cases that grow more than 10 ha, up to 12 of each of the 41 **training** areas. The networks learned on these fires, so the size of their lead there, −1.81 ha [−2.72, −0.90], is optimistic. The areas were split at random in two halves: one to look for patterns and one to confirm them.

By the mean of the three networks, they burn over 1 ha less than the rule in 161 cases, over 1 ha more in 72, and about the same in 188.

- **The lead is born in the first ten minutes.** If the rule gives the orders of those minutes and the network the rest, the lead disappears: +0.14 ha against the rule [−0.39, +0.66]. With the network first and the rule after, most of it stays: −1.40 [−2.03, −0.76].
- **Waiting does not explain the losses.** Forbidding the networks to wait with water and a burning cell to attack makes them 1.05 ha worse [+0.55, +1.55].
- **In 33 of the 72 lost cases they reach the fire that grows most later than the rule, but that is not the cause.** Sending their first drop there changes nothing (+0.04 ha [−0.21, +0.29]) and 66 of the 72 stay lost. Sending the first two drops to the two fires that grow most makes them worse (+0.82 [+0.28, +1.37]). Which fire grows most was read from the flight without aircraft, so this was a test, not a way to fly.
- **No single fault to correct was found.** The first two points repeat in both halves. The tests of the third were added after seeing the lost cases, so they describe these fires.

Records: `runs/where-and-stress-20261227` (`where.txt`, `where2.txt`, `lost.txt`, `lost3.txt`, `steer.txt`).

### Displaced elevations (D-113, 2026-12-22)

The heights of the 43 areas with IGN terrain do not belong to the centres of their cells. Compared with the same IGN model on its native 25 m grid:

- **28 areas in UTM zone 30:** all 1,600 cells of each area equal the 25 m model at points of a fixed 100 m lattice. The displacement is constant within an area and runs from 8 to 95 m between areas (median 42 m).
- **15 areas in zones 29 and 31:** the displacement varies from cell to cell; its exact rule was not identified.
- **Size:** mean absolute height error of 7.7 m over the areas, 25 m at worst (EMSR837 AOI07, Plasencia); median turn of the slope direction of 8°. An independent model (Copernicus GLO-30) confirms at Plasencia that the scenario heights are the displaced ones: standard deviation of the difference 29.1 m as stored, 2.2 m once moved.

**Effect on the headline result.** The three D-85 checkpoints were scored again with `pandion.headline_eval` on a temporary copy of the development family whose only change is the corrected heights. The run on the original family reproduced the published summary exactly. No retraining.

| Final burned area, 3 seeds | Held out (288), published heights | Held out, corrected | Development sample (120), published | Development sample, corrected |
|---|---|---|---|---|
| Policy | 38.67 | 38.68 | 43.37 | 43.39 |
| − heuristic | −3.09 [−4.52, −1.88] | −3.05 [−4.36, −1.93] | −2.96 [−4.75, −1.49] | −2.83 [−4.68, −1.33] |
| − hold-aware | −0.03 [−0.44, +0.35] | 0.00 [−0.43, +0.42] | +0.16 [−0.78, +1.14] | +0.11 [−0.82, +1.06] |

On the held-out scenarios the advantage over the heuristic changes by +0.04 ha [−0.59, +0.72]. The three-seed mean area is unchanged in 75 % of them, but single scenarios can change a lot (77 ha at most), so individual replays of the published family should not be compared with replays on corrected heights.

On 672 development scenarios (16 per area) the corrected heights change the mean burned area by −0.05 ha without aircraft [−0.18, +0.06] and by 0.00 ha with the heuristic [−0.13, +0.13] (bootstrap over areas).

The corrected `terrain_acquire` was run against the live service for one area per UTM zone (EMSR837 AOI07, EMSR602 AOI02, EMSR578). At Plasencia it gives the heights used above; in the other two it differs from them by a standard deviation of 4.5 and 3.3 m, because it avoids the reprojection of the service.

Limits: later policies (D-91 to D-107) were not scored again; EMSR592 and EMSR600 use Copernicus terrain through another path and were not checked; for zones 29 and 31 the corrected heights come from the service's own reprojection of the 25 m grid; that 25 m grid itself lies about 9 m from the 5 m model and GLO-30 at Plasencia.

## Protocol

What every comparison since D-107 follows. The first version, written before there were real maps, is in the Git history.

**Measure.** Hectares burned after one hour, counted in the true state of the simulator, starting cells included. Reward is only for watching a training. Everything else (drops, flight time, damage) is secondary.

**References.** All fly the same scenario, with the same fleet and water:

| Reference | Why |
|---|---|
| No aircraft | How hard the scenario is |
| Fair rule (`blind_hold_aware_heuristic`) | Same observation as the network, without its learned maps |
| Direct attack | What dropping only on burning cells already gives |
| `finish_limited_heuristic` | The best rule known, told the three-drop limit. **A network has to beat this one** (D-146) |

A controller that simulates the future may be measured as a ceiling, never as a rival (D-91, D-139).

**Fires.** Training, selection and test are separated by Copernicus activation and not by scenario (D-73). Selection fires choose the weights, so a result on them is optimistic. A test fire is flown once, after everything else is fixed, with its criterion written before. [Which fires are which](DATA_AND_VALIDATION.md#fires).

**Seeds.** A claim about a recipe needs three networks from different seeds. Report their mean and each one, not the best.

**Figures.** Give the paired difference with its 95 % interval by mapped area, and the number of scenarios, areas and networks. Scenarios of one map are not independent. If the claim is about the recipe, resample the training seeds too. An interval that includes zero means "not established", not "equal". Say which comparisons were thought of after seeing the results.

**Criterion first.** Before flying, write what would count as success, on which fires and with how many hectares, and commit it or keep it with the run.

**Limits of any result.** It holds inside this simulator. Show also where the network loses.

[RESEARCH_WORKFLOWS.md](RESEARCH_WORKFLOWS.md#comparable-reports) explains when two reports can be compared.

### Per-aircraft activity

`pandion.fleet_metrics` measures finished flights. No controller reads these values.

- **Time:** seconds each aircraft spends flying to a drop, flying to water, refilling and waiting. They add up to the horizon; `unaccounted_s` keeps the rounding difference.
- **Response:** time of the first drop, per aircraft and for the fleet, and the median time between consecutive drops of the fleet.
- **Balance:** drops of the aircraft with fewest divided by those of the aircraft with most.
- **Repeated work:** each drop is `no_effect` (it treated no cell), `first` (no earlier effective drop aimed at that cell), `repeat_own` or `repeat_other` (the earlier ones came from the same aircraft, or at least one from another). A repeat is not waste by itself: strong fronts can need up to three drops. Drops aimed at neighbouring cells count as different targets. Work repeated at the same time cannot appear: the simulator refuses a target within two cells of one that another aircraft is flying to (D-63).
- **Late work:** `overtaken` counts drops whose target the fire reached between the order and the water.

The means of the summary use, for each value, only the scenarios where every controller has it (`n`); a flight without drops has no response time.

Check (2026-12-24): on 48 development scenarios, the three D-107 networks, the fair rule and direct attack burned exactly the recorded areas, and at most 0.26 s per aircraft stayed unaccounted for. The flights on all the development scenarios have not been done (2026-12-26).

## Runs that no longer exist

Checked on 2026-12-24. The run folders below are cited in this repository but are gone. Their figures stay as recorded when they were measured; they cannot be recomputed from weights or per-scenario records, only by training again.

| Runs (under `runs/`) | Decisions | What is lost |
|---|---|---|
| `geographic-measured-intensity-20261125`, `geographic-no-limit-20261125`, `geographic-thermal-only-20261125`, `geographic-target-features-20261125`, `geographic-learned-water-20261125`, `geographic-learned-water-b-20261125`, `geographic-learned-burn-20261125`, `geographic-continue-a-20261126`, `geographic-arrival-b-20261126`, `geographic-arrival-c-20261126`, `geographic-arrival-d-20261126`, `geographic-hard-fires-20261126`, `geographic-frontier-20261126` | D-91 to D-104 | Weights, training reports, written criteria and flights of every policy without the spread formula trained before D-107 |
| `ensemble.py`, `why_lose.py`, `reach.py`, `escape.py` in `fair-rule-comparison-20261126` | D-103, D-104 | The analysis scripts and their output; the folder and its other scripts remain |

**Cause:** the runs in the first row were written inside a secondary worktree, where `runs/` is ignored by Git, and were deleted with that worktree on 2026-11-27 after its branch had been merged. Only some folders had been copied to the main checkout. When the four scripts were lost is not known. The timing runs cited in [TRAINING_PERFORMANCE.md](TRAINING_PERFORMANCE.md) do exist, in the owner's archive of old worktrees.

**What this affects:** the D-104 figures (77.45 / 47.03 ha) and the policy rows of the sections on D-91 to D-104. **What it does not affect:** the D-84 and D-85 checkpoints; the three D-107 networks with their code copy, reports and flights; the learned speed, water and arrival maps; and the results of the rules, all of which remain on disk. The D-104 recipe is preserved: D-107 is the same recipe with the free-water options (`geographic-free-water-20261126/run.sh`), and the action mode is in the current code.
