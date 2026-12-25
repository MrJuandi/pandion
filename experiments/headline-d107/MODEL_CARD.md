# Pandion main configuration

[D-107](https://github.com/MrJuandi/pandion/blob/main/README.md#results) is a set of frozen
reinforcement-learning policies for simulated aerial wildfire response. The evaluation
reports the mean result of three independently trained networks.

## Inputs and actions

The policy sees the current thermal image, terrain, fuel and weather, plus maps of fire
speed, water effect and fire arrival learned from simulated fires. The observation
assumes a full view of the current grid with no delay or noise. The surface-fire spread
formula is separate from the policy inputs, but the brightness of the thermal image comes
from the simulator's own fire intensity, which the rules read too. The policy chooses where and when aircraft
drop water, including on burning cells or ahead of the fire. Aircraft take time to
travel, drop, return and refill. [README](https://github.com/MrJuandi/pandion/blob/main/README.md)

## Training and evaluation fires

An activation is one request to the Copernicus emergency mapping service; it can cover
several separate fires. The networks trained on 928 scenarios from 24 Spanish
activations (29 mapped areas). Checkpoints were chosen using 128 scenarios from 4 other
activations. The unseen evaluation used 312 scenarios from two activations, with two
aircraft: EMSR837, nine separate burnt areas, and EMSR590, one area. These weights saw
neither during training. Both were used in earlier comparisons of this project, and
EMSR590 also chose the weights of earlier policies.
[README scope](https://github.com/MrJuandi/pandion/blob/main/README.md#scope-and-limitations)

## Results

In this simulator the networks do about as well as a good simple rule and are not shown to
do better.

- On the unseen activations, mean final burned area was 35.02 ha for the policy, 38.68 ha for
  the fair rule (same observation, without the learned maps, any target), and 35.35 ha for direct attack,
  which targets only burning cells. The policy's advantage over direct attack is not
  established. The paired difference was −0.33 ha, with a 95% scenario-resampled interval
  of [−0.66, +0.06] ha. Most of the margin over the fair rule is a weakness of that rule: the
  same rule told to take burning cells first, written after seeing the results, burns 35.45 ha
  ([audit](https://github.com/MrJuandi/pandion/blob/main/docs/EVALUATION.md#audit-of-the-simulator-and-the-training-d-128-2026-12-24)).
  A better written rule, which finishes a started cell before a new one, burns 35.31 ha, and the policy
  is not shown to beat it on any set of fires, its own training fires included (−0.29 [−0.77, +0.06] ha
  here, by mapped area).
  [README results](https://github.com/MrJuandi/pandion/blob/main/README.md#results)
- In the reserved test, by the preset criterion, the policy was not worse than direct
  attack by more than 1 ha; the test does not show that they are equal. The policy averaged
  3.56 ha and direct attack averaged 3.50 ha. They burned the same in 21 scenarios and the policy
  burned more in 3. The unrestricted fair rule averaged 5.25 ha.
  [Reserved test results](https://github.com/MrJuandi/pandion/blob/main/docs/RESERVED_TEST.md#result)

## Limits

All flights and fire outcomes are simulated. The scenarios use observed geography
alongside modeled inputs. The simulator allows unlimited water drops per cell and
assumes extinguished cells never rekindle, which favors direct attack. It omits crown
fire and spotting, and the fire model has not been independently validated against
observed perimeters. The simulated fire runs too fast on slopes, which makes the burned areas
about 3 % too large and leaves the differences between controllers as they are.
The reserved fires were easy and say little about difficult fires.
The model is not for operational use.
[README scope](https://github.com/MrJuandi/pandion/blob/main/README.md#scope-and-limitations)
[Reserved test results](https://github.com/MrJuandi/pandion/blob/main/docs/RESERVED_TEST.md#result)

The generalisation check gave no clear answer on whether networks like these memorise their training fires.
[Result of the generalisation check](https://github.com/MrJuandi/pandion/blob/main/docs/GENERALISATION_PLAN.md#result-2026-12-25-not-clear)

## How to evaluate

The weights and scenarios are not published yet, so these steps need the release ZIP.
Extract it into a directory named `release-inputs`. From the Pandion checkout with
the evaluation dependencies installed, run the evaluation.

```sh
RUNS=release-inputs SUMS=release-inputs/SHA256SUMS OUT=headline-results experiments/headline-d107/evaluate.sh
```

`SUMS` points to the checksums inside the ZIP, where local paths were removed from some files.
The script checks the inputs and scores the frozen networks and rules without training.
Compare `headline-results/summary.json` with the checkout's
`experiments/headline-d107/expected-summary.json`. This evaluates the unseen activations and
a development sample.
[Packaged evaluation](https://github.com/MrJuandi/pandion/blob/main/docs/EVALUATION.md#packaged-evaluation-of-the-main-configuration-d-121-2026-12-24)

## Licences and attribution

Pandion code and documentation are MIT-licensed, © Juan Diego Díaz. The included
`LICENSE` covers the software and documentation. No licence for the unpublished
weights is specified in the repository. Third-party data retain their source terms.
[README licence](https://github.com/MrJuandi/pandion/blob/main/README.md#license-and-citation)

- Contains modified Copernicus Sentinel data and modified Copernicus Emergency
  Management Service products, under the Copernicus terms. The imagery
  `sources.json` records source attributions.
  [README licence](https://github.com/MrJuandi/pandion/blob/main/README.md#license-and-citation)
- Spanish terrain and mapping data are credited to PNOA and MDT, CC BY 4.0,
  scne.es © IGN España. Land-cover inputs include CORINE Land Cover 2018
  (European Environment Agency).
  [README licence](https://github.com/MrJuandi/pandion/blob/main/README.md#license-and-citation)
  [Pandion data preparation](https://github.com/MrJuandi/pandion/blob/main/docs/USAGE.md)
