# Experimental: a network that starts by copying the rule

**Status: an experiment, not a line of work. It is not in the training recipe and its code is not in this repository.** The networks of Pandion have to learn by themselves, so none of the next trainings starts from a rule (owner, 2026-12-28, D-168). The result is kept so that nobody repeats the test without knowing it.

## Question

Does a network end up better if it starts by doing what `finish_limited_heuristic` does, instead of starting without knowing anything?

## What was changed

One thing over [step 5](../../docs/NEXT_TRAINING.md#step-5-in-detail), with the same seeds, cases, images, maps and 700 updates. Every drop had one more input: whether the rule would choose it in that same observation. The first weights made that drop the likeliest. Before training, the network flew like the rule: same burned area in 60 of 60 training cases. Training could then move away from it.

## Criterion

Written on 2026-12-28, before training. Weights of update 700 on the 185 cases of the ten comparison areas that grow more than 10 ha without aircraft: the mean of each area, then of the ten, then of the three seeds.

- **Main measure:** these networks minus those of step 5 with the same seed. Better if the mean is −0.5 ha or less and at least two seeds are below 0.
- **Second measure:** the same condition against the rule.

## Result (2026-12-28)

**Both conditions are met, the main one narrowly, and neither difference is established: the intervals include zero.** Hectares; negative means that the first one burns less. The interval is a t interval over the ten areas.

| Update 700 | Seed 42 | Seed 43 | Seed 44 | Mean | Interval |
|---|---:|---:|---:|---:|---:|
| Started from the rule, minus step 5 | +0.01 | −1.58 | −0.38 | −0.65 | [−2.10, +0.79] |
| Started from the rule, minus the rule | −1.00 | −1.56 | −1.78 | −1.44 | [−3.67, +0.78] |
| Step 5, minus the rule | −1.00 | +0.03 | −1.40 | −0.79 | [−3.19, +1.61] |

- **The gain over step 5 depends on the last weights.** It is −0.07 ha at update 675 and −0.22 at update 650.
- **It comes from two areas:** EMSR923 (−4.60) and EMSR931 (−3.27). On EMSR690 these networks are 2.72 ha worse.
- **Elsewhere it is smaller or absent.** Against step 5: −0.30 ha [−1.21, +0.62] on all 320 cases, and +0.22 [−2.23, +2.66] on the selection fires.
- **They do not only copy.** On 60 training cases they leave the order of the rule in 16, 19 and 25 % of the decisions; the networks of step 5, which learned alone, in 31, 26 and 24 %.

The ten areas had already been flown to compare other networks. Nothing was tuned on them. The final test stays closed.

Records, outside the repository: `runs/rule-start-20261228` (`CRITERION.md`, `comparison/summary.txt`, `leaves.txt`).
