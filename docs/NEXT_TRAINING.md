# The next training: a proposal

**Status on 2026-12-29: step 1 succeeded with its three seeds, and trainings use 500 updates from now on ([result](#step-1-in-detail)). The three seeds of [step 3](#step-3-in-detail), with the corrected physics, tie with the finishing rule, so that step did not succeed. After a full review, [step 5](#step-5-in-detail) met its criterion on ten areas set apart: 0.79 ha less than the rule. The margin is small and changes a lot between areas, so it is a reason to go on, not a proof. [Step 2](../experiments/teams/README.md#results) showed no difference between one network for both aircraft and one for each, so one stays. An [experiment that started from the rule](../experiments/rule-start/README.md) is recorded but not followed: the networks have to learn by themselves (D-168). Two trainings from scratch burn less than step 5 on the same ten areas and met their criterion: [trying out every decision](#step-7-in-detail) (−0.88 ha) and [also with other weather and new fires](#step-8-in-detail) (−0.91 ha). They tie with each other. The second is the recipe of the next trainings (D-171). Neither is proved to beat the rule. No training is running (2026-12-29).** The [generalisation check](GENERALISATION_PLAN.md#result-2026-12-25-not-clear)
(D-126) ended "not clear" and does not change the order.

## What is known

- **The networks are not shown to beat a two-line rule.** Mean of the three D-107 networks minus `finish_urgent_heuristic`: −0.29 ha [−0.77, +0.06] on the
  unseen fires, −0.64 [−1.48, +0.20] on the selection ones and −0.19 [−0.58, +0.20] on their own training ones ([EVALUATION](EVALUATION.md#the-networks-against-the-best-written-rule-d-131-2026-12-25)).
- **Networks trained with this recipe can fall behind that rule.** The five of D-126, each with two fires less, burn 2.17 ha more than it on the difficult cases of the fires they trained on [+1.07, +3.30]. The published three are not shown to differ from it there: +0.48, t [−1.18, +2.13].
- **There is room.** With the same aircraft and water, the best plans found burn 10.7 ha less than that rule on the training fires that grow, 13.0 on the selection ones and 8.2 on the unseen ones.
  About half of that remains when the wind and the moisture are a little different from those of the search ([experiments/ceiling](../experiments/ceiling/README.md)).
- **Part of that room does not need the exact weather.** Plans that fix about five orders of the rule, found over several possible hours, burn 4.2 ha less than it [2.6, 6.2] in hours that were not used to find them, on 40 training cases
  ([result](../experiments/ceiling/README.md#can-fixed-orders-gain-without-the-exact-weather)). A network that looks at the fire could aim for that; whether it can learn it is not known.
- **The room is still there with the corrected physics:** 5.4 ha less than the same rule [3.2, 8.4] in hours the search did not see, on 82 training cases ([result](../experiments/ceiling/README.md#is-the-room-still-there-with-the-corrected-physics)).
- **The training may have stopped too soon,** although the last two networks finished say otherwise ([below](#had-the-training-finished)).
- **The networks do not agree with each other.** With several burning cells to choose from, two of them take the same one 52 % of the time.
- **More of the same tuning of rules does not help.** 116 written variants were tried in two rounds; the second found nothing worth flying.
- **The rule is a little better if it knows the three-drop limit:** 0.27 ha less on the training fires [−0.46, −0.09], 0.35 on selection and 0.02 on the unseen ones
  ([detail](../experiments/rules/README.md#with-the-three-drop-limit)). The networks can learn that limit, so it is the fairer reference.
- **Copying good plans does not work so far.** [Three readings](../experiments/ceiling/README.md#can-a-network-learn-from-the-plans), the last with plans that survive a change of weather, end no better than the rule. A fourth, which also [looks at the shape of the fire](../experiments/ceiling/README.md#can-the-network-learn-from-the-shape-of-the-fire), did not settle it.
- **A training is now much shorter.** An update takes 16 s instead of the 37 of the D-126 code, [with the same flights and, on the GPU, the same learning up to rounding](TRAINING_PERFORMANCE.md#second-round-the-same-day-d-148).

## Had the training finished?

Mean burned area on the selection fires, every 25 updates, of the eight networks with this recipe (three of D-107 and five of D-126):

| Update | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 |
|---|---|---|---|---|---|---|---|---|---|---|
| Hectares | 76.1 | 75.1 | 75.5 | 75.4 | 74.8 | 74.4 | 73.8 | 73.0 | 73.1 | 72.6 |

From update 150 to 250 the area falls 1.7 ha per 100 updates [−3.1, −0.4] (t interval over the eight). In the last fifty updates the direction is not clear: −0.7 [−2.9, +1.5].
The first six networks have their best checkpoint at update 225 or 250. Fold 4 has it at 200 and ends 1.9 ha worse; fold 5 has it at 175 and ends 0.5 ha worse.
The finishing rule burns 71.5 ha on those fires.

It does not show that a longer training would go on improving. The exploration bonus falls to its final value exactly at update 250, so the end of the curve may
come from exploring less and not from learning more. And the selection fires choose the checkpoint, so the best value of each run is a little optimistic; the means above are not chosen.
An earlier attempt to go on from finished weights, with older inputs, gained nothing (2026-11-26, [EVALUATION_HISTORY](EVALUATION_HISTORY.md)).

## What a next training has to show

- **Against whom:** `finish_limited_heuristic`, the finishing rule with the three-drop limit. It was frozen and [flown once](../experiments/rules/README.md#flown-once-on-the-selection-and-unseen-fires) on the selection and unseen fires, and its mean is lower than that of `finish_urgent_heuristic` on both (D-146). Same observation, fleet and water. The fair rule and direct attack are reported beside it.
- **Where:** first on the selection fires, then once on fires that no training and no rule has used. EMSR837 and EMSR590 have been flown many times and can no longer confirm anything.
- **How much:** at least 1 ha less on the cases that grow over 10 ha, with the t interval over mapped areas below 0.
- **With how many areas:** taking the spread between today's areas and 16 cases in each, the mean of three networks needs about 6 new areas to show a difference of 3 ha
  four times out of five, 10 for 2 ha and 31 for 1 ha. A single network needs 7 or 8, 12 to 14 and 42 to 50. There are [22 difficult areas for the final test](NEW_FIRES.md#larger-final-test-2026-12-26). Training has 23 new ones: 2 of that draw (D-153) and [21 more](NEW_FIRES.md#more-training-areas-2026-12-26) (D-155).

## Proposed order

One change at a time, with its criterion written before training.

| # | What | Cost | Continue if |
|---|---|---|---|
| 1 | **Twice as long** ([detail](#step-1-in-detail)): the same recipe for 500 updates, against the same one for 250, seed 42 | About 4 hours the two, estimated from the measured update | The two conditions of the detail. Then seeds 43 and 44, about 6.5 hours more. **Done: 500 updates burn 2.09 ha less, with the same sign in the three seeds** |
| 2 | **One network or two** ([experiments/teams](../experiments/teams/README.md)), trained after step 5 and on its baseline. **Done, no difference shown: separate networks burn 0.21 ha more on average, with opposite signs in the two seeds. One network stays** | 5 h 23 min for two seeds of 700 updates together | Its own criterion |
| 3 | **The corrected family** ([detail](#step-3-in-detail)). **Done, criterion not met: the three seeds average 0.07 ha more than the rule** | 6 h 48 min for three seeds of 500 updates, plus the maps | At least 1 ha less than the finishing rule on corrected selection cases, with the same sign in all three seeds |
| 4 | **New difficult fires** for the final test, with the [criterion already written](NEW_FIRES.md#rules-for-choosing-and-using-them-2026-12-25) | The 704 corrected cases and their images are [ready](NEW_FIRES.md#larger-final-test-2026-12-26). The [program that opens them once](../experiments/final-test/README.md) is written (D-154). The recipe is [frozen and rehearsed](../experiments/final-test/README.md#the-frozen-recipe-2026-12-29) (D-172). Missing: the owner's decision to open it | Needed for any claim, whatever the recipe |
| 5 | **The corrected baseline** ([detail](#step-5-in-detail)): everything the review of 2026-12-26 found, corrected, and 700 updates. **Done, criterion met: 0.79 ha less than the rule** | 9 h 31 min for three seeds together | Its own criterion, on ten areas set apart |
| 6 | **Another hour in each episode** ([detail](#step-6-in-detail)): step 5 with `--vary-weather`. **Not launched: step 8 includes it** | | |
| 7 | **Every decision tried out** ([detail](#step-7-in-detail)): step 5 with `--vine-states 999`. **Done, criterion met: 0.88 ha less than step 5** | About 10 h for three seeds together, with other tests running part of the time | Its own criterion, on the same ten areas |
| 8 | **New fires in each episode** ([detail](#step-8-in-detail)): step 7 with `--vary-weather` and `--new-fires`. **Done, criterion met: 0.91 ha less than step 5, level with step 7** | 8 h 22 min for three seeds together | Its own criterion, on the same ten areas |

### Step 1 in detail

**What.** Two networks from scratch, seed 42, same commit and learned maps: one of 250 updates (the control) and one of 500, with the exploration bonus falling over its whole length. Nothing else changes. The network of the chosen length also serves as `one-42` of step 2.

**Why this one first.** It is the cheapest question still open and it changes one thing. The curves fall when the exploration does, which may be all there is to it: this separates the two.

**How long.** About 1 hour 10 minutes to 1.5 hours for the control and 2 hours 20 minutes to 3 hours for the long one. It is an estimate: only single updates were measured, with the Mac doing nothing else.

**How to know if it worked,** on the selection fires, with the mean of the last three checkpoints of each network (450, 475 and 500 against 200, 225 and 250):

1. The long one burns at least 1 ha less than the control.
2. The long one burns less than the 71.19 ha of `finish_limited_heuristic`.

- **Both:** worth going on. Seeds 43 and 44 are trained the same way, and the step succeeds if the mean of the three pairs keeps the 1 ha with the same sign in all three.
- **Only one, or none:** more length alone is not the answer. It stops there and the next step is chosen again.

One pair cannot prove anything: the three D-107 networks differ by up to 0.6 ha in that mean, and five networks of D-126 by up to 3.2, though each trained on other fires. It only says whether to spend the other seven hours. And selection fires cannot confirm a claim, because they choose the weights: that needs [new difficult fires](NEW_FIRES.md), about 10 areas to see 2 ha.

**Result of seed 42 (2026-12-25): both conditions are met.** Trained from commit 9cf4adb without interruptions; 1 h 07 min and 2 h 09 min. Mean hectares on the selection fires:

| Network | Last three checkpoints | Their mean | Best checkpoint |
|---|---|---:|---:|
| 250 updates (control) | 73.05, 71.77, 73.02 | 72.61 | 71.77 |
| 500 updates | 71.06, 70.41, 69.83 | **70.43** | 69.83 |
| `finish_limited_heuristic` | | 71.19 | |

The long one burns 2.18 ha less than the control and 0.76 less than the rule. By the criterion, seeds 43 and 44 are worth training, about 6.5 hours more.
Part of the 2.18 may be a weak control: the three D-107 networks, also of 250 updates, have means of 71.07, 71.54 and 71.68, so against them the long one gains 0.6 to 1.3 ha. They were trained with older code and only one zone of EMSR837 left out, so that comparison is a guide and not part of the criterion. One pair proves nothing, and these fires choose the weights. Reports: `runs/length-20261225`.

**Result of the three seeds (2026-12-26): the step succeeds.** Seeds 43 and 44 were trained from the same commit, without interruptions. Mean hectares of the last three checkpoints:

| Seed | 250 updates | 500 updates | Difference | 500 minus the rule (71.19) |
|---|---:|---:|---:|---:|
| 42 | 72.61 | 70.43 | −2.18 | −0.76 |
| 43 | 72.28 | 69.99 | −2.29 | −1.20 |
| 44 | 71.81 | 70.02 | −1.79 | −1.17 |
| **Mean** | **72.24** | **70.15** | **−2.09** | **−1.05** |

The criterion asked for 1 ha on average and the same sign in the three. Another three seeds would probably give something similar: the t interval over seeds is [−2.73, −1.45].

- **It chooses the length, nothing more.** The fires of selection choose the weights, and the interval over seeds does not say what would happen on other fires. Whether networks of 500 updates beat the rule is for the [final test](../experiments/final-test/README.md).
- **Part of the gain may still come from the control.** The three D-107 networks, trained with older code and only one zone of EMSR837 left out, average 71.43; against them the long ones gain 1.3 ha.
- **The curve does not fall steadily.** Seed 44 was at 74.05 ha at update 400 and at 70.55 at 425. The three improve at the end, when exploration is low, so stopping early is not advisable. Whether more than 500 would help is not known.

Records: `runs/length-20261225` (`run-seeds.sh`, `run-seeds.log`).

**Commands.** The fires of EMSR837 are left out and not flown at the end, so that nothing is seen of them. Both run from one commit that includes D-148. They need the scenarios, images and learned maps in `runs/`, which are not published yet. Run the same command again after a stop: it goes on.

```sh
UPDATES=250 HOLDOUT="" EXCLUDE=EMSR837 OUT=runs/length-250 STATE=runs/length-250/seed42.state experiments/headline-d107/train.sh 42
UPDATES=500 HOLDOUT="" EXCLUDE=EMSR837 OUT=runs/length-500 STATE=runs/length-500/seed42.state experiments/headline-d107/train.sh 42
```

### Step 3 in detail

**What.** Train seeds 42, 43 and 44 from scratch on the corrected October family with the new training areas. Refit the speed, hold and arrival maps once with the same collection recipe and no turns (D-140). Keep EMSR837, EMSR590, EMSR592, EMSR600, the four selection fires and every final-test fire out of the collection and the fit. Use the same rule and aircraft settings when the training evaluates the corrected selection cases.

**Why.** The corrected October comparison kept the order of the four rules across 960 paired cases. Step 3 asks whether a network can improve on the best rule under the corrected physics. It ends the comparison with D-107.

**How long.** The logs in `runs/length-20261225` give 1 h 07–13 min per seed at 250 updates. At 500, the three seeds took 2 h 09 min, 2 h 22 min and 2 h 24 min. Estimate **about 7 hours** at 500 for three seeds, excluding the map work. Each update samples 32 episodes and the scheduled evaluation still has 128 selection cases, so this estimate uses the same episode and evaluation counts. Changes in how cases burn can change the time per episode. The map collection flies every eligible case, so its time and disk estimates scale by that count. The map fit also depends on the collected data and has no timing measurement on this family.

**How to know if it worked.** For each seed, average the mean burned hectares on all 128 corrected selection cases at the last three checkpoints (updates 200, 225 and 250, or 450, 475 and 500). The training evaluation flies `finish_limited_heuristic` on those same cases. The mean paired difference across three seeds must be at least 1 ha in favour of the network, with less area burned by the network in every seed. Selection fires choose the weights and confirm nothing. The final test confirms or rejects the result using its own criterion.

**Maps (2026-12-26).** Collected in 9 minutes with nine workers and fitted in 9, from 1,632 cases without protected fires. On the areas kept for testing they are about as good as the published maps: log loss 0.193 for water in both, 0.228 for arrival by the end in both, and a mean error of 0.044 against 0.041 for speed, in the scale that the network reads. Records: `runs/corrected-training-20261226/maps-compared.txt`.

**Chosen before starting (2026-12-26).** The owner approved this training. It uses 500 updates (D-159) and one network for both aircraft, because step 2 has not been trained. All of EMSR837 and EMSR881 stay out, and so do the other areas screened in `runs/more-training-20261226`.

**Result of the three seeds (2026-12-26): the step does not succeed. The networks tie with the rule.** Trained from commit 5a9320e without interruptions, about 2 h 15 min each. Mean hectares on the 128 corrected selection cases, where `finish_limited_heuristic` burns 68.32:

| Seed | Updates 450, 475 and 500 | Their mean | Minus the rule |
|---|---|---:|---:|
| 42 | 69.57, 67.94, 67.22 | 68.24 | −0.08 |
| 43 | 69.23, 68.77, 68.47 | 68.82 | +0.50 |
| 44 | 68.05, 68.09, 68.16 | 68.10 | −0.22 |
| **Mean** | | **68.39** | **+0.07** |

- **Both conditions fail:** the mean is not 1 ha below the rule, and one seed burns more than it. The t interval over the three seeds is [−0.88, +1.02]. It covers the luck of training, not other fires.
- **The lead of step 1 does not appear here, and the physics is not the reason.** Those networks, flown on these same corrected cases, still burn 1.09 ha less than the rule. Neither the physics nor the new maps explain the difference; the training cases or luck between trainings may ([comparison](../experiments/corrected-family/README.md#why-is-the-lead-of-step-1-not-there)).
- **The best checkpoints do not change the reading.** They burn 67.22, 68.26 and 67.31 ha, but they were chosen on these same fires.
- **What it does not show:** that no network can do better. [Plans made for several hours](../experiments/ceiling/README.md#is-the-room-still-there-with-the-corrected-physics) still save 5.4 ha on training fires.

The final test stays closed. Records: `runs/corrected-training-20261226` (`run-seeds.sh`, `run-seeds.log`, `check_seed.py`, `500/`).

### Step 5 in detail

Written on 2026-12-26, before training. **Done: the criterion is met ([result](#result-of-step-5-2026-12-27)).**

**What.** Seeds 42, 43 and 44 from scratch on the [corrected baseline](../experiments/corrected-family/README.md#the-corrected-baseline) (D-160), with the target state as input (D-161) and 700 updates (D-162). One network for both aircraft. 41 training areas, 1,312 cases.

**What it is for.** To know where the project stands with everything known corrected. Several things change at once, so it does not say which one matters.

**Where it is compared.** On the ten comparison areas: EMSR674, 678, 690, 747, 749, 831, 895, 923, 925 and 931 (AOI01), drawn with a seed. Neither this training nor its maps use them. They are not a final test: the networks of step 3 trained on them and the rules flew over EMSR678.

**How to know if it worked,** fixed before starting:

- **Weights:** those of the last update, 700, for the three seeds. The selection fires do not choose them.
- **Cases:** those of the ten areas that grow more than 10 ha without aircraft. There are 185, between 8 and 27 for each area.
- **Measure:** hectares burned by the network minus those of `finish_limited_heuristic` on the same case. First the mean of the cases of each area, then the mean of the ten areas, for each seed and for the mean of the three.
- **It succeeds if** the mean of the three seeds burns at least 0.5 ha less than the rule and at least two seeds burn less than it.
- **Also reported, without deciding:** the t interval over the ten areas, all 320 cases, the four selection fires, and the weights of updates 650 and 675.

**What the criterion can see.** With the spread between areas seen until now (standard deviation of 1.8 to 2.7 ha), networks truly 1 ha better pass 69 to 79 % of the time, and 2 ha better 94 to 99 %. Networks equal to the rule pass 21 to 30 % of the time. So a success is a reason to go on, not a proof. Only the final test, with its own criterion, can confirm it.

**How long.** Estimate **7 to 9 hours** for the three together. A rehearsal of four updates with the final command and code took 36 to 55 s for one update of each seed, which would be about 9 hours. Updates of long trainings have been about a quarter faster than those of short trials with new weights ([TRAINING_PERFORMANCE](TRAINING_PERFORMANCE.md#several-seeds-at-once-and-three-smaller-changes-2026-12-26)), which would be about 7.

```sh
OUT=runs/corrected-baseline-20261226/policy UPDATES=700 python experiments/train-seeds.py \
  experiments/corrected-family/train.sh 42:3 43:3 44:3
```

#### Result of step 5 (2026-12-27)

**The criterion is met: the three networks burn 0.79 ha less than the rule on average.** Trained from commit 342a61f without interruptions, 9 h 31 min the three together. Weights of update 700, on the 185 cases of the ten areas that grow more than 10 ha. The rule is `finish_limited_heuristic`. Hectares are means of the cases of each area; the last row is the mean of the ten areas:

| Area | Cases | No aircraft | Rule | Seed 42 minus rule | Seed 43 | Seed 44 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| EMSR674 | 21 | 52.1 | 22.2 | −0.29 | −1.76 | −1.14 | −1.06 |
| EMSR678 | 23 | 119.9 | 64.0 | −1.48 | 0.00 | −1.17 | −0.88 |
| EMSR690 | 27 | 42.1 | 29.9 | −1.81 | −4.93 | −5.22 | −3.99 |
| EMSR747 | 25 | 65.2 | 56.1 | −0.60 | +0.40 | −1.36 | −0.52 |
| EMSR749 | 8 | 39.9 | 3.2 | 0.00 | 0.00 | 0.00 | 0.00 |
| EMSR831 | 12 | 33.7 | 7.2 | 0.00 | +0.25 | −1.08 | −0.28 |
| EMSR895 | 21 | 34.0 | 15.9 | +1.14 | +3.19 | +0.29 | +1.54 |
| EMSR923 | 16 | 128.6 | 33.6 | −2.88 | +0.62 | −4.88 | −2.38 |
| EMSR925 | 12 | 161.8 | 55.6 | −10.67 | −3.92 | −5.08 | −6.56 |
| EMSR931 | 20 | 99.0 | 11.4 | +6.55 | +6.40 | +5.70 | +6.22 |
| **Mean** | **185** | **77.6** | **29.9** | **−1.00** | **+0.03** | **−1.40** | **−0.79** |

- **Both conditions hold:** the mean is below −0.5 ha, and two of the three seeds burn less than the rule.
- **It is not a proof.** The t interval over the ten areas is [−3.19, +1.61]. The spread between areas is 3.4 ha, more than the 1.8 to 2.7 assumed when the criterion was written. With that assumed spread, networks equal to the rule would pass 21 to 30 % of the time; with this one, somewhat more often.
- **Two areas decide much of it, in opposite directions.** The three networks burn less than the rule on EMSR925 and about 6 ha more on EMSR931. The cause has not been studied. These areas were set apart to compare, so tuning on them would spend them.
- **Reported without deciding.** On all 320 cases the difference is −0.40 ha, t [−1.80, +1.00]. On the 128 cases of the selection fires it is −0.94, t [−4.42, +2.53]. On the 185 cases, the weights of update 675 give −0.67 and those of 650, −0.57.
- **What it does not say:** which of the changes helped, or that the networks beat the rule on other fires. The final test stays closed.

Checked: 41 training areas and 1,312 cases, none of the ten areas among them, the commit of the three reports, and that each network, flown again on the selection fires, repeats the mean that its training recorded at updates 650, 675 and 700. Records: `runs/corrected-baseline-20261226/comparison` (`fly.py`, `rows.json`, `summary.py`, `summary.txt`).

### Step 6 in detail

Written on 2026-12-28. **Not launched:** a [short test](../experiments/practice/README.md#a-hundred-more-updates-2026-12-28) of the same day favoured adding new fires too, so [step 8](#step-8-in-detail) took its place. Whether other weather helps on its own is not known. The plan was:

**What.** Step 5 again, from scratch and with the same seeds (42, 43, 44), cases, images, maps and 700 updates. The only change of recipe is `--vary-weather` (D-169): each episode has a new wind and other moisture. The fires that select and compare do not change.

**What it is for.** The networks of step 5 lead the rule by 1.8 ha where they trained and by 0.8 on the ten areas set apart. Part of that may be memory of 1,312 cases that always repeat the same hour; it is not shown.

**How to know if it worked,** fixed before starting. Weights of update 700 on the 185 growing cases of the ten comparison areas: mean of each area, then of the ten, then of the three seeds.

- **Main measure:** these networks minus those of step 5 with the same seed. Varying the weather is better if the mean is −0.5 ha or less and at least two seeds are below 0; worse, the same the other way. Anything else is no difference shown, and the recipe of step 5 stays.
- **Second measure:** the same condition against `finish_limited_heuristic`.
- **Also reported, without deciding:** t intervals over areas, all 320 cases, the four selection fires and the weights of updates 650 and 675.

**What it cannot see.** Ten areas do not show differences much smaller than 1 ha, and they have already compared other networks. Nothing is tuned on them. The final test stays closed.

### Step 7 in detail

Written on 2026-12-28, before training. **Done: the criterion is met.**

**What.** Step 5 again, from scratch and with the same seeds, cases, images, maps and 700 updates. The only change is `--vine-states 999`: in each episode every decision is tried out with four orders, instead of four decisions chosen at random.

**Why.** With the step 5 networks, [only 7 % of the decisions tried out](../experiments/practice/README.md#why-look-at-practice-2026-12-28) had orders that ended in different burned areas.

**How to know if it worked,** fixed before starting. The cases, weights and measures of step 6: these networks minus those of step 5 with the same seed, on the 185 growing cases of the ten comparison areas, at update 700. Better if the mean is −0.5 ha or less and at least two seeds are below 0. The same condition against `finish_limited_heuristic` is the second measure.

**Result (2026-12-29).** Trained from commit ea95098, stopped twice for short tests and continued from its saved state. Hectares; negative means that the first one burns less. The interval is a t interval over the ten areas.

| Update 700 | Seed 42 | Seed 43 | Seed 44 | Mean | Interval |
|---|---:|---:|---:|---:|---:|
| Step 7 minus step 5 | +0.43 | −2.01 | −1.05 | **−0.88** | [−1.31, −0.44] |
| Step 7 minus the rule | −0.57 | −1.99 | −2.44 | **−1.67** | [−4.09, +0.76] |

- **Both conditions are met.** The lead over the rule is not established: its interval includes zero.
- **The gain changes with the seed and with the last weights.** Seed 42 is worse than before. Against step 5 the mean is −0.45 [−1.60, +0.70] at update 675 and −0.13 [−0.99, +0.72] at 650.
- **On the selection fires there is no difference:** −0.03 [−1.62, +1.55]. On all 320 cases, −0.54 [−0.79, −0.29].

Records: `runs/all-decisions-20261228` (`CRITERION.md`, `comparison/summary.txt`).

### Step 8 in detail

Written on 2026-12-28, before training. **Done: the criterion is met.**

**What.** Step 7 with two more options: `--vary-weather` (D-169) and `--new-fires` (D-170), which starts the fires of each episode in other places of the map. The fires that select and compare do not change.

**Why.** It was the only recipe that met the condition of the [short test](../experiments/practice/README.md#a-hundred-more-updates-2026-12-28).

**How to know if it worked,** fixed before starting: the criterion of step 7, against step 5 and against the rule. Also reported, without deciding: the difference with step 7.

**Result (2026-12-29).** Trained from commit 8444d45 without interruptions.

| Update 700 | Seed 42 | Seed 43 | Seed 44 | Mean | Interval |
|---|---:|---:|---:|---:|---:|
| Step 8 minus step 5 | −0.87 | −1.41 | −0.44 | **−0.91** | [−1.81, −0.00] |
| Step 8 minus the rule | −1.88 | −1.38 | −1.84 | **−1.70** | [−4.00, +0.60] |
| Step 8 minus step 7 | −1.31 | +0.61 | +0.60 | **−0.03** | [−0.63, +0.57] |

- **Both conditions are met,** and the three seeds burn less than those of step 5. The interval ends at zero.
- **Level with step 7.** Nothing shows that other weather and new fires add to trying out every decision.
- **Steadier than step 7.** Against step 5 it is −0.59 [−1.51, +0.33] at update 675 and −1.18 [−2.23, −0.12] at 650. That is why it is the recipe of the next trainings (D-171), and not a proved advantage.
- **The lead over the rule is not established.** Most of it comes from EMSR925 (−6.4 ha), EMSR923 (−6.2) and EMSR690 (−4.1). On EMSR931 the networks still burn 4.0 ha more than the rule; those of step 5, 6.2 more.
- **Reported without deciding.** Against step 5: −0.55 [−1.04, −0.07] on all 320 cases and −0.78 [−3.54, +1.98] on the selection fires.

**What steps 7 and 8 cannot say.** The intervals cover the ten areas, not the luck of training: with three seeds, an interval over seeds includes zero in both ([−3.94, +2.19] and [−2.11, +0.29] against step 5). And those ten areas have already compared several recipes, which flatters the best ones a little. Nothing was tuned on them. The final test stays closed.

Checked in both: the reports differ from those of step 5 only in the options named here; the rule and one step 5 network, flown again, repeat every recorded area; and each network repeats on the selection fires the mean that its training recorded at updates 650, 675 and 700.

Records: `runs/new-fires-full-20261228` (`CRITERION.md`, `comparison/summary.txt`). The command:

```sh
EXTRA="--vine-states 999 --vary-weather --new-fires" OUT=runs/new-fires-full-20261228/policy UPDATES=700 \
  python experiments/train-seeds.py experiments/corrected-family/train.sh 42:3 43:3 44:3
```

### An idea that needs a decision first

- **Examples taken from good plans.** The plans of the search are not used for teaching (D-139). Others have done it with success in problems where only the outside is uncertain
  ([RELATED_WORK](RELATED_WORK.md#7-teaching-a-network-with-plans-made-by-someone-who-knows-the-future)). Four small tests did not improve on the rule: see [experiments/ceiling](../experiments/ceiling/README.md#can-a-network-learn-from-the-plans).

## Already tried, not worth repeating as it was

- More branches on the fires that grow (D-89) and more weight for the fast and steep ones (D-103): negative.
- Letting the network wait only when waiting beats every drop together: not confirmed ([EVALUATION](EVALUATION.md)).
- Maps fitted with turned copies: not yet (D-140).
- The same recipe with 500 updates, the corrected physics and 23 more areas: it [ties with the rule](#step-3-in-detail).
- One network for each aircraft on the corrected baseline: [no difference shown](../experiments/teams/README.md#results) (D-166).
- Half the learning rate, orders that the networks would not take, and three networks voting: [no gain shown](../experiments/practice/README.md).
- Making the networks go first to the fire that grows most: [it does not help](EVALUATION.md#where-the-networks-lose-to-the-rule-2026-12-27).

**Tried and set aside by choice:** [starting from the rule](../experiments/rule-start/README.md). Every training starts from scratch (D-168).

The curves and the number of areas are in `runs/training-curves-20261225` (`curves.py`, `power.py` and their outputs).
