# How should a network practise?

Five ways to get more from the same training fires, and two ways to use the finished networks better. The two longest tests, from scratch, are [steps 7 and 8](../../docs/NEXT_TRAINING.md#step-7-in-detail) of the training plan. No network starts from a rule (D-168).

Every difference is in hectares; negative means that the first one burns less. Intervals are 95 % t intervals over mapped areas. They do not cover the luck of each training.

## Why look at practice (2026-12-28)

With the networks of [step 5](../../docs/NEXT_TRAINING.md#step-5-in-detail) at update 700, on 180 flights of 60 training fires, the orders tried in a decision ended in different burned areas only 7 % of the time. That is about 9 useful decisions of the 128 branched in each update. The rest teach nothing about which order is better. On another 45 fires, with seed 42, branching every decision raised the useful ones from 4 to 35 per update.

## A hundred more updates (2026-12-28)

**Question.** Do the step 5 networks still improve if they practise in another way?

**Method.** Each of the three networks went on from its own weights for 100 updates, with a new optimizer. Fourteen of the 41 training areas were left out of this extra practice and used to compare: 156 cases that grow more than 10 ha. The networks had trained on those areas before, so this does not measure fires never seen.

**Criterion, written before.** Worth a full training if it burns at least 0.3 ha less than the starting network, with the whole interval below 0 and at least two seeds better. The two rows marked as added were written later, each before its own flights were looked at.

| Practice | Minus the starting networks | Interval | Seeds 42, 43, 44 |
|---|---:|---:|---:|
| As in step 5: four decisions of each episode | +0.81 | [+0.06, +1.56] | +0.49, +0.54, +1.41 |
| Every decision (`--vine-states 999`) | −0.34 | [−0.95, +0.27] | −0.28, −0.46, −0.28 |
| Every decision and other weather (`--vary-weather`, D-169) | −0.49 | [−1.10, +0.11] | −0.54, −1.40, +0.45 |
| Added: the same and fires that start elsewhere (`--new-fires`, D-170) | **−0.89** | **[−1.45, −0.33]** | −0.96, −0.90, −0.82 |
| Added: the same with half the learning rate | −0.26 | [−0.83, +0.31] | +0.14, −1.40, +0.48 |

- **Only new fires met the criterion,** so that recipe was trained from scratch.
- **It does not show that moving the fires is what helps.** Against practising every decision without it, the difference is −0.55 [−1.23, +0.13].
- **Practising every decision beats practising four:** −1.15 [−2.16, −0.15].
- **Smaller steps did not help.** The learning rate was halved because more than half of the updates went past the limit of change (approximate KL above 0.03). They fell from 157 to 27 of 300, but the networks burned 0.63 ha more than with normal steps [−0.09, +1.35]. The learning rate stays.
- Five recipes were compared on the same 14 areas, so the best one is a little flattered.

## Orders that the networks would not take (2026-12-28)

**Question.** The networks only try orders they already like. Does it help to try others too?

**Method.** Flights on training fires were stored, and the same network (seed 42) was given different lessons from them: 330 growing fires, three folds of whole areas. The options are `--vine-even-actions` (orders drawn evenly), `--vine-lucks` (each order followed more than once) and `--value-coef 0` (no value error in the loss), all in D-170.

**Result: no.** In areas left out, today's lesson saves 0.038 ha per decision (± 0.015); the new ones, 0.007 to 0.016. They stay as options, off, and no full training used them. It is one network, with fixed flights and few updates, so it does not say what 700 updates would do.

## Better use of finished networks (2026-12-28)

- **Three networks voting.** The step 5 networks decide each order together, by the mean of their probabilities. Criterion, written before: at least 0.5 ha less than the mean of the three flying alone, on the 185 growing cases of the ten comparison areas. **Not met:** −0.29 [−1.29, +0.72]. One network keeps flying.
- **Eight views of the same map, and the average of the last weights.** On 108 flights of 36 training fires: +0.04 [−0.70, +0.78] and −0.21 [−1.11, +0.68]. No gain shown.

## Limits

Everything happens inside the simulator. The final test stays closed.

Records, outside the repository: `runs/signal-20261228`, `runs/untried-orders-20261228`, `runs/three-vote-20261228` and `runs/keep-practising-20261228`, each with its criterion or notes and its outputs.
