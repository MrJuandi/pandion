# The next training: a proposal

**Status: proposal of 2026-12-25. Nothing here has been trained, and the owner decides what is.** The [generalisation check](GENERALISATION_PLAN.md#result-2026-12-25-not-clear)
(D-126) ended "not clear" and does not change the order.

## What is known

- **The networks are not shown to beat a two-line rule.** Mean of the three D-107 networks minus `finish_urgent_heuristic`: −0.29 ha [−0.77, +0.06] on the
  unseen fires, −0.64 [−1.48, +0.20] on the selection ones and −0.19 [−0.58, +0.20] on their own training ones ([EVALUATION](EVALUATION.md#the-networks-against-the-best-written-rule-d-131-2026-12-25)).
- **Networks trained with this recipe can fall behind that rule.** The five of D-126, each with two fires less, burn 2.17 ha more than it on the difficult cases of the fires they trained on [+1.07, +3.30]. The published three are not shown to differ from it there: +0.48, t [−1.18, +2.13].
- **There is room.** With the same aircraft and water, the best plans found burn 10.7 ha less than that rule on the training fires that grow, 13.0 on the selection ones and 8.2 on the unseen ones.
  About half of that remains when the wind and the moisture are a little different from those of the search ([experiments/ceiling](../experiments/ceiling/README.md)).
- **Part of that room does not need the exact weather.** Plans that fix about five orders of the rule, found over several possible hours, burn 4.2 ha less than it [2.6, 6.2] in hours that were not used to find them, on 40 training cases
  ([result](../experiments/ceiling/README.md#can-fixed-orders-gain-without-the-exact-weather)). A network that looks at the fire could aim for that; whether it can learn it is not known.
- **The training may have stopped too soon,** although the last two networks finished say otherwise ([below](#had-the-training-finished)).
- **The networks do not agree with each other.** With several burning cells to choose from, two of them take the same one 52 % of the time.
- **More of the same tuning of rules does not help.** 116 written variants were tried in two rounds; the second found nothing worth flying.
- **The rule can still be a little better if it knows the three-drop limit:** 0.27 ha less on the training fires [−0.46, −0.09]
  ([detail](../experiments/rules/README.md#with-the-three-drop-limit)). The networks can learn that limit, so it is the fairer reference.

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

- **Against whom:** the finishing rule with the three-drop limit, frozen and flown once on the selection and unseen fires before the training starts; if it is not better there, `finish_urgent_heuristic`. Same observation, fleet and water. The fair rule and direct attack are reported beside it.
- **Where:** first on the selection fires, then once on fires that no training and no rule has used. EMSR837 and EMSR590 have been flown many times and can no longer confirm anything.
- **How much:** at least 1 ha less on the cases that grow over 10 ha, with the t interval over mapped areas below 0.
- **With how many areas:** taking the spread between today's areas and 16 cases in each, the mean of three networks needs about 6 new areas to show a difference of 3 ha
  four times out of five, 10 for 2 ha and 31 for 1 ha. A single network needs 7 or 8, 12 to 14 and 42 to 50. The [inventory](NEW_FIRES.md) has 83 areas waiting for their fuel map.

## Proposed order

One change at a time, with its criterion written before training.

| # | What | Cost | Continue if |
|---|---|---|---|
| 1 | **Twice as long** ([command](#command-of-step-1)): the same recipe for 500 updates, with the exploration bonus falling over the 500. Seed 42 first, then 43 and 44 | 5 to 7 hours per network, from the time per update of the D-126 folds; perhaps less with the faster flights of D-135 | On the selection fires, the mean of its last three checkpoints is at least 1 ha under that of the arm `one` of step 2 with the same seed, which has the usual length and the same code. If not, more length alone is not the answer |
| 2 | **One network or two:** the six trainings of [experiments/teams](../experiments/teams/README.md) | 14 to 18 hours; ready to start, not started | Its own criterion |
| 3 | **The corrected family** (D-129): slopes, enough starting cells in every area. New scenarios, maps fitted again, rules flown again | About a day, and it ends the comparison with D-107 | Done once, with the recipe that comes out of 1 and 2 |
| 4 | **New difficult fires** for the final test, with the criterion written first | Days: fuel, terrain, images, water | Needed for any claim, whatever the recipe |

### Command of step 1

The fires of EMSR837 are left out and not flown at the end, so that nothing is seen of them. Run it from commit `ff8525c`, the one that the six trainings of step 2 are pinned to, so that only the length differs. It needs the scenarios, images and learned maps in `runs/`, which are not published yet. Run it again after a stop: it goes on.

```sh
UPDATES=500 HOLDOUT="" EXCLUDE=EMSR837 OUT=runs/longer STATE=runs/longer/seed42.state experiments/headline-d107/train.sh 42
```

### Two ideas that need a decision first

- **Examples taken from good plans.** The plans of the search are not used for teaching (D-139). Others have done it with success in problems where only the outside is uncertain
  ([RELATED_WORK](RELATED_WORK.md#7-teaching-a-network-with-plans-made-by-someone-who-knows-the-future)). Two small tests, the second with twice the examples, did not improve on the rule: see [experiments/ceiling](../experiments/ceiling/README.md#can-a-network-learn-from-the-plans).
- **What to say if it does not work.** If a longer training does not beat the rule either, the honest conclusion for this simulator is that a simple rule is enough, and the README should say it first.

## Already tried, not worth repeating as it was

- More branches on the fires that grow (D-89) and more weight for the fast and steep ones (D-103): negative.
- Letting the network wait only when waiting beats every drop together: not confirmed ([EVALUATION](EVALUATION.md)).
- Maps fitted with turned copies: not yet (D-140).

The curves and the number of areas are in `runs/training-curves-20261225` (`curves.py`, `power.py` and their outputs).
