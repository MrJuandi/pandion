# One network for both aircraft or one for each

What works better: one agent that flies both aircraft, or separate agents? Three configurations that differ in nothing else.

| Arm | Networks | Sees the other aircraft | Options |
|---|---|---|---|
| `one` | one, gives every order (the main configuration) | yes | none |
| `separate` | one per aircraft, each with its own weights | yes | `--team separate` |
| `blind` | one per aircraft, each with its own weights | no | `--team separate --blind-team` |

The reward is the same for all: the area burned by the team.

## What changes in each arm

- **Separate.** Each network is built like the one of today and decides only for its aircraft. It learns only from those decisions, about half of the samples, and its gradient has its own limit. One optimiser and one stop by KL serve both.
- **Memory.** The main configuration is recurrent. The memory of `one` advances with every decision, whichever aircraft takes it. In `separate` and `blind` each network has its own memory, which advances only with the decisions of its aircraft. This belongs to having separate agents, so the comparison of `one` with `separate` measures weights and memory together.
- **Blind.** Where the other aircraft is, its water, when it will be free and the cell it is flying to disappear from every input: they take the values of a flight without others.
- **What a blind network can still tell.** The simulator refuses a drop that overlaps the one the other aircraft is flying to. That is a rule of the airspace and stays for the three arms, as orders that cannot be chosen, not as an input. The cells already watered stay on the map, whoever watered them.

The two networks have twice the parameters of one. A better `separate` could come from its size, and a worse one from having half the samples for each network.

## Protocol

Written on 2026-12-27, before training `separate`. An [earlier plan](#the-earlier-plan-not-run) used older code and was never run.

- **Arms:** `one` and `separate`, seeds 42 and 43. `blind` was left out.
- **The arm `one` is not trained again.** Its networks are those of the [corrected baseline](../../docs/NEXT_TRAINING.md#step-5-in-detail).
- **The arm `separate`** has the same commit (`342a61f`), cases, images, learned maps and 700 updates. It adds only `--team separate`. Each seed used 4 workers instead of 3, which only changes the time.
- **Weights:** those of update 700. The selection fires do not choose them.
- **Cases:** the 185 of the [ten comparison areas](../../docs/NEXT_TRAINING.md#step-5-in-detail) that grow more than 10 ha without aircraft.
- **Measure:** burned hectares of `separate` minus `one` with the same seed. First the mean of each area, then of the ten, then of the two seeds.

| Verdict | When |
|---|---|
| One network for each is better | The mean is −0.5 ha or less and both seeds are below 0 |
| One network for both is better | The same in the other direction |
| No difference shown | Anything else. The simpler one, a single network, stays |

Seed 44 is trained only if the two seeds differ in sign and the mean is beyond 0.5 ha in either direction. The t interval over areas, the rule, all 320 cases, the four selection fires and updates 650 and 675 are reported without deciding.

## Results

**No difference shown (2026-12-27): the two separate networks burn 0.21 ha more on average, and the seeds disagree in sign (+2.04 and −1.61). One network for both aircraft stays (D-166).** The mean is within 0.5 ha, so seed 44 was not needed.

Mean burned hectares on the growing cases of each area. The rule is `finish_limited_heuristic`:

| Area | Cases | Rule | `one` 42 | `one` 43 | `separate` 42 | `separate` 43 | Difference 42 | Difference 43 | Mean difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EMSR674 | 21 | 22.24 | 21.95 | 20.48 | 19.29 | 20.71 | −2.67 | +0.24 | −1.21 |
| EMSR678 | 23 | 64.00 | 62.52 | 64.00 | 64.61 | 63.48 | +2.09 | −0.52 | +0.78 |
| EMSR690 | 27 | 29.89 | 28.07 | 24.96 | 27.33 | 26.19 | −0.74 | +1.22 | +0.24 |
| EMSR747 | 25 | 56.12 | 55.52 | 56.52 | 55.24 | 55.24 | −0.28 | −1.28 | −0.78 |
| EMSR749 | 8 | 3.25 | 3.25 | 3.25 | 3.25 | 3.25 | 0.00 | 0.00 | 0.00 |
| EMSR831 | 12 | 7.17 | 7.17 | 7.42 | 7.67 | 7.33 | +0.50 | −0.08 | +0.21 |
| EMSR895 | 21 | 15.86 | 17.00 | 19.05 | 16.24 | 17.14 | −0.76 | −1.90 | −1.33 |
| EMSR923 | 16 | 33.56 | 30.69 | 34.19 | 36.44 | 27.50 | +5.75 | −6.69 | −0.47 |
| EMSR925 | 12 | 55.58 | 44.92 | 51.67 | 66.42 | 48.33 | +21.50 | −3.33 | +9.08 |
| EMSR931 | 20 | 11.40 | 17.95 | 17.80 | 12.95 | 14.05 | −5.00 | −3.75 | −4.38 |
| **Mean** | **185** | **29.91** | **28.90** | **29.93** | **30.94** | **28.32** | **+2.04** | **−1.61** | **+0.21** |

Reported without deciding, in hectares:

| Difference | Mean | Seeds 42 and 43 | t interval over areas |
|---|---:|---:|---:|
| `separate` minus `one`, update 700 (the criterion) | +0.21 | +2.04, −1.61 | [−2.24, +2.67] |
| — update 675 | +0.96 | +2.16, −0.24 | [−0.01, +1.93] |
| — update 650 | +1.78 | +3.85, −0.28 | [+0.01, +3.56] |
| — all 320 cases | −0.10 | +0.65, −0.84 | [−1.19, +1.00] |
| — 128 cases of the selection fires | +0.32 | +0.91, −0.27 | [−1.18, +1.82] |
| `separate` minus the rule | −0.27 | +1.04, −1.58 | [−1.48, +0.94] |
| `one` minus the rule, the same two seeds | −0.49 | −1.00, +0.03 | [−3.01, +2.03] |

- **It is not a proof that they are equal.** With ten areas and two seeds, differences much smaller than 1 ha cannot be seen, and the interval reaches more than 2 ha in both directions.
- **Two areas move the mean most.** The separate networks burn 9.08 ha more on EMSR925, all of it from seed 42, and 4.38 ha less on EMSR931, with both seeds. The cause has not been studied.
- **The areas are not new.** `one` had already been compared with the rule on them. Nothing was tuned on them.
- **What it does not say:** what seeing the other aircraft is worth to networks trained without it, because `blind` was not trained. It also says nothing about aircraft that do different work.

**Time.** The two seeds together took 5 h 23 min, without interruptions, on a MacBook Pro M3 Pro.

Checked: the flights of the rule are the same as in the earlier comparison, and each network, flown again on the selection fires, repeats the mean that its training recorded at updates 650, 675 and 700. Records: `runs/separate-baseline-20261227` (`CRITERION.md`, `recipe.sh`, `run.sh`, `comparison/`).

What the older networks said without training is in [EVALUATION](../../docs/EVALUATION.md#one-network-for-both-aircraft-or-one-for-each-what-can-be-said-without-training-2026-12-25).

## The earlier plan, not run

Written on 2026-12-25, before the corrected physics: the three arms with commit `9cf4adb`, the recipe of [headline-d107](../headline-d107/train.sh), 500 updates and the networks of [step 1](../../docs/NEXT_TRAINING.md#step-1-in-detail) as `one`. The corrected baseline replaced that code and those cases, so the comparison was made there. [train.sh](train.sh) still launches that older recipe and is the way to train `blind`; it does not repeat the result above.
