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

Revised on 2026-12-25, before any `separate` or `blind` network was trained. The first version trained the six networks with older code and 250 updates; this one uses the networks of [step 1](../../docs/NEXT_TRAINING.md#step-1-in-detail) as the arm `one`.

- Arms `one`, `separate` and `blind`; seeds 42 and 43.
- **Code:** commit `9cf4adb` for the three arms, the one that trained step 1. `execution.source_sha256` must be the same in the six reports.
- **Recipe:** [headline-d107/train.sh](../headline-d107/train.sh) with `HOLDOUT="" EXCLUDE=EMSR837`, as in step 1.
- **Length:** 500 updates, because step 1 [succeeded with its three seeds](../../docs/NEXT_TRAINING.md#step-1-in-detail); it would have been 250 if not. It is the same for the three arms.
- **The arm `one` is not trained again.** Its networks are those of step 1 with that length. Four trainings are left, in this order: `separate-42`, `blind-42`, `separate-43`, `blind-43`.
- **Flights:** the selected networks, deterministic, on the 312 unseen scenarios (EMSR837 and EMSR590), the 128 of selection and the training ones without EMSR837, each set apart. The reserved fires EMSR592 and EMSR600 and the [new fires](../../docs/NEW_FIRES.md#rules-for-choosing-and-using-them-2026-12-25) are not flown.
- **Main measure:** burned hectares of `separate` minus `one` on the unseen scenarios, mean of the two seeds, with the 95 % interval over mapped areas. The t interval is reported beside it.

| Verdict | When |
|---|---|
| Separate agents are better | The whole interval is below 0, the difference is at least 0.5 ha and both seeds have the same sign |
| One agent is better | The same in the other direction |
| It does not matter | The whole interval is within ±0.5 ha |
| Not clear | Anything else. If the seeds disagree in sign, seed 44 is trained before saying anything |

`blind` minus `separate` is read in the same way: it says what seeing the other aircraft is worth.

**A bias to remember:** the length is chosen by how `one` learns, which can favour it a little. If `separate` loses and its curve is still falling at the end, the verdict is only for this length.

`RUNS` holds the scenarios, the images and the learned maps of D-107, which are not published yet.

```sh
# from a clean checkout of 9cf4adb
UPDATES=500 HOLDOUT="" EXCLUDE=EMSR837 RUNS=runs experiments/teams/train.sh separate-42 blind-42 separate-43 blind-43
```

The networks are left in `$RUNS/teams/<arm>/seed<seed>.pt`, with the report, the log and the training state beside each one. Run the same command again after a stop: it goes on.

## Results

No `separate` or `blind` network has been trained. The owner decides when they start, after step 1. From the times of step 1, the four would take about 4.5 hours with 250 updates or 8.6 with 500; how long an update of two networks takes has not been measured.

What can be said without training is in [EVALUATION](../../docs/EVALUATION.md#one-network-for-both-aircraft-or-one-for-each-what-can-be-said-without-training-2026-12-25): the published networks show no loss when each aircraft is flown by a different one (−0.10 ha [−0.37, +0.09]). When they cannot see the other aircraft they lose 0.49 ha [+0.06, +0.98], just under the 0.5 that the criterion asked for, and part of it may be the surprise of missing an input they were trained with.
