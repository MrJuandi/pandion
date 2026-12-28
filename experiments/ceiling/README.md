# How much less could burn?

On the same terrain, with the same weather, aircraft and water model, how much less area can burn in one hour if the
orders change? The search starts from the [finishing rule](../rules/README.md) (D-131 in the [decision record](../../docs/DECISIONS.md)).
It repeats the whole hour, changes one order at a time and keeps a change if the final area falls or stays the same.

This is a measurement, never a controller. Each change is kept because the whole hour was flown with it, wind included,
so nobody could fly the result. The owner has excluded controllers that simulate the future: the fire formula moves the
fire and never reaches the one who decides (D-91), and nothing is simulated at decision time (D-100). The plans do not teach
any controller either, because a network that copied them would be learning from decisions taken with the future known.
One small network was fitted to them only [to measure what can be learned](#can-a-network-learn-from-the-plans).
What they give is an area that is known to be reachable with the same aircraft. It is not a floor: the search tries
a few thousand plans, and in some cases a network that knew nothing of the future burned less.

## Run the experiment

It needs the recorded scenarios, which are not published yet; the invented family of `geographic_family --synthetic` does not work here.
From the repository root, use the project environment with the geographic simulator dependencies installed. Set
`FAMILY` to the geographic family directory and `SCENARIOS` to a JSON list of scenario IDs from the allowed training fires.
The example uses two aircraft and 90 tries per scenario. Use the same family and fleet size in the first two steps.

```sh
mkdir -p runs/ceiling
python -m experiments.ceiling.search --family "$FAMILY" --activations EMSR578 --growing "$SCENARIOS" \
  --tries 90 --seed 0 --fleet 2 --workers 1 --output runs/ceiling/search.json
python -m experiments.ceiling.explain --family "$FAMILY" --input runs/ceiling/search.json \
  --fleet 2 --workers 1 --output runs/ceiling/explained.json
python -m experiments.ceiling.tell --input runs/ceiling/explained.json
python -m experiments.ceiling.changed --family "$FAMILY" --input runs/ceiling/search.json \
  --fleet 2 --workers 1 --output runs/ceiling/changed.json
```

1. **Search** writes one row per scenario. Areas are in hectares. `initial` is the area already reached at the start,
   `urgent` is the finishing rule, `direct` is the direct-attack rule and `best` is the smallest area found.
   Each entry in `curve` gives the try number (starting at 1) and the new area when it strictly improves. Between
   entries the best area stays the same; before the first one it is the area of the finishing rule.
   To continue an interrupted search, rerun it with the same output path and keep the adjacent
   `search.json.resume.jsonl` checkpoint. It saves each finished scenario and discards an incomplete last record.
   The tries, seed, fleet, selected case contents, search and simulator code, and recorded runtime versions must
   match. The worker count can change. Older outputs without a checkpoint need a new output path.
2. **Explain** replays the reported areas and rejects reserved fires, unknown scenarios and area mismatches.
   It keeps only rows that beat the finishing rule and repeatedly tries deleting one override at a time, keeping a
   deletion when the flight still burns at most the recorded `best`. The output gives the reduced `plan`, its
   `pruned_area`, and the area with each kept override flown `alone`. At each decision in the reduced flight, `log`
   gives elapsed seconds, whether the order changed or waited, the number of candidates, and features of the
   chosen and rule targets. At changed decisions it also records features for the other burning candidates,
   excluding the rule target. The rule's choice is recomputed in that same observation.
3. **Tell** groups changed orders into the first 4 decisions, decisions 5 to 12, and later decisions. It shows waits,
   choices of burning cells among paired drop orders, paired means, and how often the chosen cell's value was
   higher or lower. Age, brightness and prior drops are compared only when both targets are burning. The rank is
   the fraction of burning alternatives below the chosen cell, counting ties as half. The chosen cell contributes
   its own tie when it is in that set. Ranks use decisions with at least two alternatives and are reported as
   mean plus or minus descriptive standard error. A dash means no comparisons were available.

4. **Changed** flies each plan that beat the rule, without the changes that do not help, in six hours a little different from
   the one it was searched in: wind 10 % weaker and stronger, wind turned 10 degrees to each side, dead fuel 10 % drier and moister. The finishing
   rule flies the same hours. The output gives the hectares that the plans gain in each one and the share of the original gain that they keep.

A plan key is a zero-based decision index across the fleet. Only moments with water on board and at least one
candidate count. A cell is `[row, column]` with rows increasing north and columns east. `null` waits, and an
unavailable planned cell falls back to the rule. Removing an earlier override can change which later observation
an index refers to. Along-wind and cross-wind positions are measured in cells from the centre of the observed
burning cells. Nearby burning cells are counted in a five-by-five square around the target, excluding the target.

## Limits

The random local search finds an achievable simulated area. The minimum may be lower. With the same seed and
settings, more tries can lower the area further or leave it unchanged. The starting rule affects which plans the
search finds. Deleting single overrides does not check all subsets or isolate an order's causal effect from the
later decisions it changes. The rank summaries describe these searched flights and carry no inference about new
fires or field performance.

## Results

Flown on 2026-12-25 with 2,000 tries per case, on cases that grow over 10 ha without aircraft: about one of every six of the training fires (83), the 85 of the selection fires and
one of every two of the unseen ones (66). Mean hectares; intervals resample mapped areas.

| Two aircraft | Training (83) | Selection (85) | Unseen (66) |
|---|---|---|---|
| No aircraft | 113.0 | 144.3 | 106.2 |
| Fair rule | 90.6 | 118.4 | 92.3 |
| Direct attack | 86.1 | 109.8 | 85.1 |
| Finishing rule | 82.5 | 106.3 | 86.1 |
| Three D-107 networks (mean) | 82.2 | 105.3 | 85.0 |
| Best plan found | 71.9 | 93.2 | 77.9 |
| **Best plan − finishing rule** | **−10.7 [−13.9, −7.7]** | **−13.0 [−18.3, −9.0]** | **−8.2 [−14.5, −2.6]** |

- **All the good controllers are close together and far from the best plans.** The networks and the two strong rules differ by a few
  hectares at most, on the fires that trained the networks too. With the same aircraft and the same water, the best plans burn 13, 12 and 9.5 % less.
- **The search has not converged.** With 400 tries it had reached 75.1, 96.8 and 79.7 ha, and the last 500 still lowered the mean by 0.4. In 3 of the 83 training cases, 4 of the 85 selection ones
  and 1 of the 66 unseen ones, one of the networks burned less than the best plan.
- **Better orders are worth about two aircraft, on average.** On 29 of the selection cases, flown with one to four aircraft. Two aircraft with the best plan burn 0.8 ha less than four with the rule, but these are only four areas: [−8.0, +3.2].

| Aircraft | Finishing rule | Best plan found |
|---|---|---|
| 1 | 119.3 | 107.6 |
| 2 | 109.2 | 97.8 |
| 3 | 102.9 | 92.4 |
| 4 | 98.7 | 87.5 |

### In which fires is there room?

In the easy ones, none: the rule already stops them where they start. Exploratory, the three sets together, with the groups of [FIRE_TYPES](../../docs/FIRE_TYPES.md):

| Difficulty | Cases | Finishing rule | Best plan − rule | In % | Three networks − rule |
|---|---|---|---|---|---|
| Easy | 31 | 2.7 | 0.0 | 0 % | +0.2 [0.0, +0.4] |
| Medium | 68 | 39.9 | −7.2 [−10.4, −3.9] | −18 % | −0.2 [−1.1, +0.6] |
| Difficult | 135 | 139.1 | −15.2 [−18.8, −11.9] | −11 % | −1.3 [−3.0, +0.4] |

By kind of fire the plans gain 14 to 27 % in every group that grows, except in extreme dry shrub (C5e), where they gain 7 % but that is 23 ha.
So a test with easy fires cannot separate two controllers, whatever they are: the reserved test was of that kind.

### Is it luck with the exact future?

Partly. The criterion was written before these flights: the main measure is the share of the gain that the plans of the training fires keep in the changed hours; the selection and unseen fires come second. The plans keep part of their gain when the hour is a little different from the one they were searched in, and nothing in them is adjusted:

| Hectares gained over the finishing rule | Training (61 plans) | Selection (71 plans) | Unseen (44 plans) |
|---|---|---|---|
| In the hour of the search | 14.5 | 15.6 | 12.3 |
| Wind 10 % weaker | 8.9 | 9.5 | 4.6 |
| Wind 10 % stronger | 7.1 | 9.0 | 3.7 |
| Wind turned 10° to the left | 6.1 | 5.3 | 7.3 |
| Wind turned 10° to the right | 6.0 | 4.2 | 3.9 |
| Dead fuel 10 % drier | 8.4 | 8.0 | 5.0 |
| Dead fuel 10 % moister | 9.3 | 10.4 | 6.2 |
| **Share kept (mean of the six)** | **53 % [44, 61]** | **49 % [42, 61]** | **41 % [36, 52]** |

The training fires are the main set. The criterion called the gain mostly independent of the exact future if the lower limit was over 50 %, and mostly fitted to it if the upper one was under 25 %.
It is neither: about half.

Only plans that beat the rule are counted, so the means are larger than in the first table. A fixed plan cannot look at the fire and correct, and it still burns 5 to 8 ha less than a rule that
can. So there are better orders than those of the rule that do not depend on knowing the exact future. This does not show that they can be
recognised from what the aircraft sees; that is a separate question.

### Can fixed orders gain without the exact weather?

Yes, by the criterion written before the flights. The search was repeated on 40 training cases of 18 incidents, but a change was kept only if the mean of five possible
hours did not get worse: the recorded one and four with other winds and fuel moisture (up to 10 % and 10 degrees). The plans then flew the six changed hours of the table above, which the search did not see.

| Minus the finishing rule, in hectares | Recorded hour | Six hours it did not see |
|---|---|---|
| Plan for the recorded hour | −6.03 [−8.45, −3.59] | −3.30 [−4.55, −1.96] |
| **Plan for several hours** | −5.78 [−8.79, −3.21] | **−4.24 [−6.18, −2.58]** |
| Second minus first | +0.25 [−0.85, +1.15] | −0.93 [−2.35, +0.27] |

- The rule burns 67.6 ha in the hours that the search did not see, so the plan saves 6 %. It is better in 28 cases, equal in 10 and worse in 2 (by 0.7 ha at most). The criterion asked for a lower limit of more than 2 ha, with this bootstrap. A t interval over the 18 incidents, which gives each the same weight, starts at 1.87 ha.
- It fixes about five orders; the other decisions are the finishing rule's, which looks at the fire.
- **What it means:** there are better orders than those of the rule that hold when the weather is a little different. They still depend on the terrain and on where the fires are, which the aircraft
  sees too, and they come from flying each hour thousands of times with the simulator, which no controller here may do. With 500 tries the search is far from finished, so the margin may be larger.
- It does not show that a network can find them, nor that they hold with much larger changes of weather. Planning for several hours is not shown to be better than planning for one.

```sh
python -m experiments.ceiling.several --family "$FAMILY" --scenarios "$SCENARIOS" --tries 500 --output runs/ceiling/several.json
```

Each row keeps the areas and both plans. The scenarios and the rows of this table are in `runs/ceiling-20261225` (`several-ids.json`, `several.json`, which has no plans because it was flown before they were kept).

### Is the room still there with the corrected physics?

Yes, by the criterion written before the flights (2026-12-26). The search for several hours was repeated on the 82 training cases, of 22 incidents and all growing more than 10 ha without aircraft under the old physics, whose plans were used [to teach a network](#can-a-network-learn-from-the-plans), now with the two corrections of D-129: fire no longer runs too fast on slopes, and drops that hold a burning cell are recorded. Starts, wind and number of tries (500) are the same.

| In the six hours the search did not see, in hectares | Old physics | Corrected physics |
|---|---|---|
| The finishing rule burns | 72.49 | 70.18 |
| **Plan for several hours, minus the rule** | −6.10 [−9.40, −3.61] | **−5.41 [−8.43, −3.20]** |
| Plan for the recorded hour, minus the rule | −5.02 [−7.66, −3.04] | −4.81 [−7.79, −2.80] |

- The criterion asked for a saving with a lower limit of more than 2 ha. The plan saves 8 %: it is better in 61 cases, equal in 21 and worse in none.
- The saving is 0.69 ha smaller than before the correction, [−0.11, +1.56] by incident. That difference is not established, and a loss of up to 1.6 ha is not excluded.
- These are other cases than the 40 of the section above, so the two savings are not comparable.
- The rule is `finish_urgent_heuristic`, as in the older searches, and not `finish_limited_heuristic`, the reference of the next training.
- As before, it does not show that a network can find these orders.

The command is the one above, with the [corrected family](../corrected-family/README.md). The cases, the criterion, the rows with both plans and the comparison are in `runs/margin-corrected-20261226` (`ids.json`, `CRITERION.md`, `several.json`, `compare.py`).

### Can a network learn from the plans?

Not so far. It is a measurement about what can be learned, on training fires only, with the criterion written before
(`runs/learn-from-plans-20261225`); the main configuration does not use the plans (D-139).

The changes that do not help were removed from the plans. Each drop with several burning cells to choose from is one example. A small network that scores each burning cell, from what the aircraft sees at that moment,
learned to choose like the plans and then flew the training cases that grow and had no plan, always on fires left out of its fit. As a control, the same network learned to choose like the finishing rule.
The second reading adds the plans of the table at the top, searched with four times as many tries.

| Minus the finishing rule, in hectares | First reading: 82 plans, 983 examples | Second: 148 plans, 1,756 examples |
|---|---|---|
| Cases flown | 408 | 342 |
| Learned from the plans | +0.97 [+0.21, +1.88] | +0.80 [+0.13, +1.62] |
| Better / equal / worse | 71 / 242 / 95 | 56 / 205 / 81 |
| Learned from the rule (control) | +0.32 [+0.12, +0.53] | +0.11 [−0.12, +0.35] |

By the criterion neither reading is resolved: the network did not improve on the rule, and the interval does not say that the description of the cells is useless either. The control flies almost like the rule, so the learner can learn a rule. In the second reading a t interval over incidents just includes zero for the network that learned from the plans [−0.01, +1.01].
With almost twice the examples the result is the same. In the second reading the plans choose the same cell as the rule in 79 % of the examples, and the network that learned from them agrees with the plans
in 67 % of those of the fires that only decided when to stop its fit: it copies them worse than the rule that they correct. The description of each cell may lack what matters, or the good orders may depend on what nobody can see.

**Is there anything to learn in what the aircraft sees?** A little. Half of the incidents were used to look and the other half once, with the protocol written before (`runs/learn-from-plans-20261225/signals`):

| On the 11 incidents kept apart | Best model | Best single input | Chance |
|---|---|---|---|
| When a plan leaves the rule (area under the ROC curve, 756 decisions) | 0.66 [0.58, 0.74] | 0.60 [0.54, 0.67] | 0.50 |
| Which other burning cell it takes (hit rate, 159 decisions) | 40 % [32, 48] | 33 % [26, 41] | 28 % |

Plans leave the rule more often early, and when the cell of the rule has more open fuel around it and the wind pushes into it. They then tend to take a cell that is more exposed and already started.
That is far from enough to copy them. The label is noisy too: of 36 equal situations seen by two searches of the same fire, both left the rule in 3 and never for the same cell. What is missing may be the shape of the fire around each cell, which these numbers only summarise; that has not been tried.

**Third reading: plans for several possible hours.** It changes only the plans, on the 82 cases of the first reading: those [searched over five hours](#can-fixed-orders-gain-without-the-exact-weather), whose gain does not need the exact weather. 946 examples, 278 of them different from the rule; the same 408 cases flown, with the criterion written before the search.

| Minus the finishing rule, in hectares | Third reading | Better / equal / worse |
|---|---|---|
| Learned from the plans for several hours | +0.86 [−0.03, +1.91] | 96 / 205 / 107 |
| Learned from the rule (control) | +0.32 [+0.12, +0.53] | 35 / 312 / 61 |

Not resolved by the criterion, and no better than the rule. Against the network that learned from the plans of one hour it changes −0.11 ha [−0.76, +0.75]: plans that survive a change of weather are not easier to learn either. As the criterion said beforehand, more of the same is not worth trying without a richer description of each cell. Three readings fail with the same description and the same small network, so they do not prove that the good orders cannot be learned.

### Can the network learn from the shape of the fire?

The result is unresolved. The fourth reading used the same 82 plans for several hours and the same 408 growing training cases across 23 incidents. Each model flew only cases from incidents left out of its fit. The network saw the same 36 numbers for each burning cell plus an 11 × 11 patch of the current fire picture, with the observed wind turned to point to the right. It also saw reflected patches during training. The criterion was written before fitting and flying.

| Difference in hectares | Mean and 95 % bootstrap | Incident mean and 95 % t interval | Better / equal / worse |
|---|---|---|---|
| Patch, taught from plans, minus the rule | +0.56 [−0.23, +1.44] | +0.43 [−0.29, +1.16] | 100 / 208 / 100 |
| Patch, taught from the rule, minus the rule | +0.08 [−0.27, +0.50] | +0.13 [−0.21, +0.47] | 64 / 271 / 73 |
| Numbers only, taught from plans, minus the rule | +0.86 [+0.18, +1.59] | +0.75 [+0.11, +1.39] | 80 / 215 / 113 |
| Patch minus numbers only, both taught from plans | −0.29 [−0.81, +0.19] | −0.31 [−0.74, +0.11] | 112 / 223 / 73 |

The rule averaged 80.83 ha and reproduced the area of every case in the third reading. The rule-trained control met the half-hectare limit on the mean. Where a plan chose a different burning cell from the rule, the patch network chose the plan's cell in 24 of 278 decisions from incidents left out of its fit, against 13 for the network with numbers only. The flight intervals leave open whether the patch helps over numbers alone. This is a measurement on training fires with this patch and these small networks. The protocol, fits and single set of flights are in `runs/learn-from-shape-20261226`.
