# Success criterion for the reserved test

Written on 2026-12-24, before any flight on the reserved split. Decision D-124. **Status: opened once, on 2026-12-24. The criterion was met: see [Result](#result).** Everything above that section is as it was before the flight.

The reserved split can be opened once. This page fixes what will be flown, how it will be scored and which result allows which sentence. After the first flight nothing here changes; the result is added below it.

## Question

Does the main configuration (D-107) also burn less than the written rule that gets the same information on two fires, outside Spain, that took no part in any decision of the project?

## What is flown

| | |
|---|---|
| Scenarios | The 24 of the `reserved` split of `geographic-multi-ignition-family-d73-20261006`: 12 of EMSR592 (Landiras, France) and 12 of EMSR600 (Massarosa, Italy). Each fire has one 4 × 4 km grid, four base configurations and three ignition variants of each |
| Policy | D-107 as published: seeds 42, 43 and 44, frozen. Its value on a scenario is the mean burned area of the three networks. No retraining, no choice of seed or checkpoint |
| Rules | `fair_rule` (`blind_hold_aware_heuristic`) and `direct_attack` (the same rule, `burning_only`). Reported without a criterion: `hold_aware_heuristic` with `burning_only`, `heuristic` and `no_intervention` |
| Conditions | Those of the 312 unseen scenarios: two aircraft, one hour, water on burning cells, no drop cap, no rekindling, deterministic decisions |
| Files | Networks, learned maps, imagery and family manifest with the hashes in `experiments/headline-d107/SHA256SUMS` |

**State before opening (checked 2026-12-24).** In the stored runs, including the archived worktrees, the reserved scenarios of these two fires appear only as maps, with no decisions and no fire track. Their inputs (fuel, slope, wind, moisture, water distance) were read to write this page; no outcome was. The runs lost with a deleted worktree ([EVALUATION.md](EVALUATION.md#runs-that-no-longer-exist)) cannot be searched; no document records a reserved flight in them.

## Measure

The difference is policy minus rule in burned hectares, paired by scenario. Negative means that the policy burns less.

- **Mean:** the 24 scenarios, which gives both fires the same weight.
- **Upper limit:** the 99th percentile of 10,000 bootstrap means (`numpy.random.default_rng(0)`). Each resample draws, inside each fire, four of its four base configurations with replacement, and keeps the three ignition variants of a configuration together, because they are not independent.

99 % and not the usual 97.5 % because eight configurations make the interval too narrow: see [Expected behaviour](#expected-behaviour-of-the-criterion).

## Criterion

**Primary: better than the fair rule.** Both must hold:

1. the upper limit of policy minus `fair_rule` is below 0 ha;
2. the mean difference is below 0 ha in each of the two fires.

**Secondary: against direct attack.** Read only if the primary criterion is met, in this order:

1. **Not worse:** the upper limit of policy minus `direct_attack` is below +1 ha. One hectare is one cell, and about 3 % of what direct attack burned on the unseen scenarios (35.35 ha).
2. **Better:** that upper limit is below 0 ha, and the mean difference is below 0 ha in each fire. Read only if "not worse" is met.

## What may be said afterwards

| Result | Sentence allowed |
|---|---|
| Primary met | "On two reserved fires, opened once, the policy burned X ha less than the rule with the same information." If X is under 1 ha, the sentence adds that the difference is small |
| Primary and "not worse" met | The above, and "it is not worse than direct attack alone by more than 1 ha" |
| All three met | The above, and "it burned less than direct attack alone" |
| Primary met, "not worse" not met | The primary sentence, and "the test does not show that it matches direct attack alone" |
| Primary not met, mean below 0 | "The advantage over the fair rule was not confirmed on the reserved fires" |
| Primary not met, mean 0 or above | "The advantage over the fair rule did not hold on the reserved fires" |

Whatever the result, the README, the project page and `EVALUATION.md` report it next to the 312 unseen scenarios, with the same prominence, and give the means of every controller, each seed, each fire and the better/equal/worse counts. These are descriptive: none of them can turn a failed criterion into a success.

No result supports a claim about real fires, about other countries in general (these are two fires) or about operations. The absence of rekindling favours direct attack in this simulator.

## Rules for the single opening

1. This page is merged into `main` before the flight. The evaluation script is written, tested and merged before it too, with the scoring above. It is rehearsed on the unseen scenarios, never on the reserved ones, and must reproduce their published means.
2. The simulator, observation and policy code are those of that commit. If any of them changes before the opening, the packaged D-107 evaluation is repeated first and its result recorded.
3. All 24 scenarios and all controllers are flown in one run, and the raw rows are kept with their hashes. No partial result is looked at to decide whether to continue.
4. If the run stops because of a technical fault (memory, disk, a missing file), it is repeated from the start with the same code and the fault is recorded. A result that exists is never replaced because it looks wrong.
5. If a defect that affects the result is found afterwards, the original result stays published as the result of the test. A corrected run may be added, marked as made after opening.
6. No scenario is left out. If a controller fails on one, the criterion is not met, unless rule 4 applies.
7. Once opened, these fires are no longer unseen: they cannot confirm any later policy, and nothing is tuned on them and then reported as a test on them.

## Commands

`pandion.reserved_test` applies this page. Run it from a checkout, with the files of `experiments/headline-d107/SHA256SUMS` in the folder given by `--runs`:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m pandion.reserved_test rehearse --runs runs --workers 9 --output runs/reserved-rehearsal.json
python3 -m pandion.reserved_test open --runs runs --workers 9 --rehearsal runs/reserved-rehearsal.json --once
```

- `rehearse` flies the 312 unseen scenarios, never the reserved ones, and fails if a mean or a per-seed difference is not the published one.
- `open` refuses to start unless the checkout is clean, its commit is in `origin/main` and the rehearsal was made with the same code, Python and packages. It always writes to `reserved-test-d107` inside `--runs`: `OPENED.json` before flying, then `rows.json` and `result.json`.
- After the flight it refuses to fly again. If a technical fault stops it before `rows.json` exists, `--restart-reason "..."` starts it from the beginning and the reason is kept (rule 4).
- `score --rows runs/reserved-test-d107/rows.json` rebuilds the verdict without flying.

**Rehearsal of 2026-12-24:** with 9 workers, all 312 scenarios flew without a failed controller and every compared mean and per-seed difference equals the published one. It has to be repeated if any Python file of the package changes before the opening.

These checks prevent an accidental second opening. They cannot prevent a deliberate one, for example with a copied folder.

## Expected behaviour of the criterion

Simulated on 2026-12-24 with the stored flights of the 312 unseen scenarios: 5,000 draws of two of their ten mapped areas, four configurations of each and three variants of each configuration. For the false positives, the sign of the difference was drawn at random for each configuration, so there was no true advantage.

| Upper limit | False positives, primary | Primary met | Primary and "not worse" met | All three met |
|---|---|---|---|---|
| 97.5th percentile | 6.2 % | 99 % | 85 % | 19 % |
| **99th percentile (used)** | **4.4 %** | **98 %** | **82 %** | **14 %** |
| 99.5th percentile | 3.8 % | 98 % | 80 % | 13 % |

If the policy really were 1 ha worse than direct attack, "not worse" would be met by mistake in 5.4 % of draws.

- **The test is strong for the primary question**, so a failure there will mean something.
- **It is weak for beating direct attack.** The likely result is that "better" is not met. That is not evidence that both are equal.
- **These figures are optimistic.** Nine of the ten areas belong to one Spanish fire, EMSR837, and the reserved fires differ from the training ones: their heights come from Copernicus DEM instead of the Spanish IGN, and Landiras is almost flat (mean slope 1.2°, against 12.5° in training). All their fuel types appear in training, but in other proportions.

## Result

Opened on 2026-12-24 at 14:41 UTC from commit `da552f4`, in one run, with no failed controller and no restart.

> On two reserved fires, opened once, the policy burned 1.69 ha less than the rule with the same information; it is not worse than direct attack alone by more than 1 ha.

Read it with two conditions: "the same information" leaves out the learned maps, which the rule does not get, and the fair rule is weak because of its order ([audit](EVALUATION.md#audit-of-the-simulator-and-the-training-d-128-2026-12-24), written after this test).

| Criterion | Upper limit | Both fires below 0 | Met |
|---|---|---|---|
| Primary: better than the fair rule | −0.50 ha (needed < 0) | Yes | **Yes** |
| Not worse than direct attack | +0.15 ha (needed < +1) | Not required | **Yes** |
| Better than direct attack | +0.15 ha (needed < 0) | No | **No** |

Mean burned area in hectares, and policy minus each controller:

| Controller | All 24 | EMSR592 | EMSR600 | Policy minus it | Seeds 42 / 43 / 44 | Upper limit | Policy better / equal / worse |
|---|---|---|---|---|---|---|---|
| Policy (three networks) | 3.56 | 3.83 | 3.28 | | | | |
| Fair rule | 5.25 | 5.67 | 4.83 | −1.69 | −1.71 / −1.75 / −1.63 | −0.50 | 12 / 12 / 0 |
| Direct attack | 3.50 | 3.75 | 3.25 | +0.06 | +0.04 / 0.00 / +0.13 | +0.15 | 0 / 21 / 3 |
| Hold-aware rule, burning cells only | 3.54 | 3.83 | 3.25 | +0.01 | 0.00 / −0.04 / +0.08 | +0.04 | 1 / 21 / 2 |
| Downwind heuristic | 5.21 | 5.83 | 4.58 | −1.65 | −1.67 / −1.71 / −1.58 | −0.58 | 12 / 12 / 0 |
| No aircraft | 10.58 | 9.42 | 11.75 | −7.03 | −7.04 / −7.08 / −6.96 | −2.25 | 23 / 1 / 0 |

Networks alone: 3.54, 3.50 and 3.63 ha for seeds 42, 43 and 44.

### How to read it (written after the flight)

- **Note of 2026-12-24, after an audit:** "the same information" in the question, the criterion and the result means the same observation. The network also reads three learned maps that the rule does not have. The section on expected behaviour calls EMSR837 one fire; it is one activation with nine separate burnt areas. The text above the result stays as it was written.
- **The primary result repeats what was seen on the 312 unseen scenarios:** the policy never burned more than the fair rule in any of the 24 scenarios. The reduction is smaller in hectares because these fires are much smaller.
- **These fires were easy, so "not worse" says little.** They start with 3.21 ha burned on average, and direct attack stopped 22 of the 24 with no further growth. A controller could hardly do better, and few chances were left to do worse. The 1 ha margin was chosen from fires that burned 35 ha; here it is more than a quarter of the burned area. It was fixed before the flight and is not changed, but this test does not show that the two are equal on difficult fires.
- **The policy was never better than direct attack here,** and was slightly worse in three scenarios.
- Two fires, one simulator, no rekindling. Nothing here is evidence about real fires. The upper limits resample configurations inside these two fires, so they do not cover how much another fire could differ (added on 2026-12-25). With eight configurations there are only 65,536 possible resamples; counting them all, the limit against the fair rule is −0.46 and not −0.50. The verdict is the same.

### Files

[`experiments/reserved-d107/`](../experiments/reserved-d107) keeps the record of the opening, the 24 rows and the verdict. The verdict can be rebuilt without flying:

```sh
python3 -m pandion.reserved_test score --rows experiments/reserved-d107/rows.json
```
