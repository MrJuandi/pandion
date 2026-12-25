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

Written before any training.

- Arms `one`, `separate` and `blind`; seeds 42 and 43.
- Recipe, length (250 updates), selection fires and held-out fire of [headline-d107/train.sh](../headline-d107/train.sh).
- The three arms are trained with the same code, `one` too: the published D-107 networks come from older code. `execution.source_sha256` must be the same in the six reports.
- Order: `one-42`, `separate-42`, `blind-42`, `one-43`, `separate-43`, `blind-43`. A network whose report exists is skipped, and an interrupted one goes on from its saved state.
- Nothing is tuned on EMSR837 or EMSR590, and the reserved fires EMSR592 and EMSR600 are not flown.

`RUNS` holds the scenarios, the images and the learned maps of D-107, which are not published yet.

```sh
RUNS=runs experiments/teams/train.sh             # the six, in order; run it again after a stop
RUNS=runs experiments/teams/train.sh blind-43    # only one
```

The networks are left in `$RUNS/teams/<arm>/seed<seed>.pt`, with the report, the log and the training state beside each one.

## Results

The six trainings have not been done yet. The training they waited for (D-126) has finished; the owner decides when they start. With the faster code of D-148 they would take about 8 hours instead of 14 to 18, but all six must use the same commit.

What can be said without training is in [EVALUATION](../../docs/EVALUATION.md#one-network-for-both-aircraft-or-one-for-each-what-can-be-said-without-training-2026-12-25): the published networks show no loss when each aircraft is flown by a different one (−0.10 ha [−0.37, +0.09]). When they cannot see the other aircraft they lose 0.49 ha [+0.06, +0.98], just under the 0.5 that the criterion asked for, and part of it may be the surprise of missing an input they were trained with.
