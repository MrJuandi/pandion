# Plan: does D-107 keep its advantage on fires it did not train on?

Written on 2026-12-24, before any training. Decision D-126. **Status: done on 2026-12-25. The verdict is "not clear"; see the result.** The rest of this page is the plan as it was written before the flights.

**Correction of 2026-12-24, before any result was seen:** this plan called EMSR837 one fire. It is one activation with nine separate burnt areas, and its difficult cases come from four of them. The criterion, the folds and the measure do not change.

## Result (2026-12-25): not clear

Difficult cases, network minus direct attack, 230 cases in ten fires, negative is better. The bootstrap interval is the one of the criterion.

| | Hectares | Bootstrap by fire | t interval by fire |
|---|---|---|---|
| **Outside minus inside** | +0.83 | [−1.01, +3.35] | [−1.84, +3.50] |
| Outside: did not train on the fire | −3.34 | [−6.50, +0.35] | [−7.45, +0.77] |
| Inside: the four that did | −4.17 | [−6.99, −1.60] | [−7.42, −0.92] |

**Share kept: 80 %** [−15 %, 133 %]. **Label: not clear.** It misses "it generalises" because the upper limit of outside is +0.35 and had to be below 0. It is far from "it memorises".

Beside it, against the two better rules:

| Against | Outside | Inside |
|---|---|---|
| Direct attack that finishes a started cell first | +0.94 [−1.34, +4.28] | +0.11 [−1.07, +1.33] |
| `finish_urgent_heuristic` | **+3.00** [+0.59, +6.09], t [−0.37, +6.36] | **+2.17** [+1.07, +3.30], t [+0.80, +3.53] |

**What it says**

- **No sign of strong memorising, and no proof against it.** The interval of the share still contains the 17 % that the unseen fires suggest. So the drop from 5.6 to 0.9 ha on those fires stays unexplained.
- **These five networks burn more than the finishing rule, even on fires they trained on.** Whatever the label, their advantage is over direct attack only.

By fire, network minus direct attack:

| Fire | Cases | Outside | Inside | Difference |
|---|---|---|---|---|
| EMSR375 | 28 | −5.57 | −5.30 | −0.27 |
| EMSR458 | 23 | −1.61 | −2.91 | +1.30 |
| EMSR522 | 27 | −7.00 | −8.69 | +1.69 |
| EMSR538 | 31 | −1.39 | +0.35 | −1.74 |
| EMSR578 | 21 | −6.76 | −8.65 | +1.89 |
| EMSR583 | 20 | −12.40 | −12.86 | +0.46 |
| EMSR597 | 20 | +11.15 | −0.20 | **+11.35** |
| EMSR704 | 18 | +2.72 | +1.49 | +1.24 |
| EMSR898 | 18 | −6.67 | −4.47 | −2.19 |
| EMSR900 | 24 | −4.38 | −0.95 | −3.43 |

Also planned: in the 64 cases that grow 10 to 50 ha, outside is −1.52 and inside −1.87. Against the fair rule, −8.44 and −9.27. The published networks are −5.86 against direct attack on the 230 cases.

**Exploratory, looked at after knowing the label**

- **One fire decides it.** Without EMSR597 outside is −4.72 [−7.18, −2.36] and nothing is lost (−0.17). Without any other single fire the label would still miss. This does not change the verdict: the fire was in the plan, and nobody chose it for being odd.
- **The new networks are worse than the published ones where both trained:** +1.69 ha, t [+0.39, +2.99]. Folds 1 and 4 are close to them (+0.5 and −0.1); folds 2, 3 and 5 burn 1.8 to 3.2 ha more. Fewer fires, a single seed, maps fitted again and newer code all changed at once, so the cause is not known.
- **The published networks tie with the finishing rule** on these cases: +0.48 ha, t [−1.18, +2.13].

**Checks.** `check` passes in the five folds. Direct attack repeats its earlier flights in all 384 scenarios. Of the 1,152 flights of the published networks, 4 differ from the recorded ones, all of seed 43 and by 1 ha. The cause was not traced.

**A second seed** is allowed once by the rules below and has not been trained. It would take about 15 hours. The recommendation is not to: neither label would put these networks ahead of the finishing rule. **The owner decided on 2026-12-25 not to train it**, so this verdict is final.

Everything is in `runs/generalisation-d126`: `verdict.json`, `report.txt` with the planned tables and `detail.txt` with the exploratory ones.

## Question

On difficult fires D-107 beats direct attack by 5.6 ha where it trained, and by 0.9 ha on the unseen activations, a difference that is not established ([analysis](EVALUATION.md#d-107-against-direct-attack-by-difficulty-2026-12-24)). Fire size does not explain it. Two explanations remain:

- **Memorising:** the network learned part of its own fires and carries less to new ones.
- **Unusual test areas:** 51 of the 56 difficult unseen cases come from one activation, EMSR837, in four separate areas.

The current data cannot separate them, because the trained and the unseen fires are different fires. This plan compares networks **on the same fires**: one that did not train on a fire against four that did.

## Design

**Difficult** means growth above 50 ha without aircraft. No controller takes part in that definition.

**Fires.** The ten training fires with at least 15 difficult cases, 230 of the 277 in training. They are paired, largest with smallest, so that each fold removes a similar number. "Fire" here means one activation; one of the ten, EMSR900, has three separate burnt areas, which are always left out together. The choice uses only that count, never the result of a network.

| Fold | Left out | Difficult cases removed |
|---|---|---|
| 1 | EMSR538, EMSR898 | 49 |
| 2 | EMSR375, EMSR704 | 46 |
| 3 | EMSR522, EMSR597 | 47 |
| 4 | EMSR900, EMSR583 | 44 |
| 5 | EMSR458, EMSR578 | 44 |

**Networks.** One per fold, seed 42, with the options of `experiments/headline-d107/train.sh`. The same four fires choose the checkpoint (EMSR457, EMSR632, EMSR719, EMSR892). EMSR837 stays out of training as before.

**Learned maps.** The three maps the network reads (speed, water effect, arrival) were fitted on all 928 training scenarios, so they have already seen the fires to be left out. They are fitted again in every fold without its two fires. Otherwise the test would not be clean.

**Flights.** Each network and direct attack fly all the scenarios of the ten fires, with the same code. Every fire is then flown by one network that never saw it and four that trained on it. EMSR837, EMSR590 and the reserved fires are not flown.

## Measure and criterion

On the 230 difficult cases, in hectares, as network minus direct attack (negative is better):

- **Outside:** the network that did not train on the fire.
- **Inside:** the mean of the four that did.
- **Share kept:** outside divided by inside.

Intervals are 95 %, from 10,000 bootstrap resamples of the ten fires (seed 0).

| Verdict | Condition | What follows |
|---|---|---|
| **It generalises** | Share kept of at least 50 %, and the upper limit of "outside" below 0 | The difference between training and EMSR837 would have to come from something other than memorising. The next step is a new set of difficult reserved fires, to confirm the advantage over direct attack |
| **It memorises** | Share kept under 50 %, and the lower limit of "outside minus inside" above 0 | More difficult fires or more variety in training, before changing the architecture |
| **Not clear** | Anything else | Reported as such. A second seed per fold may be added once, and both results are published |

If "inside" is not below 0, the new networks have not repeated D-107 and there is no verdict: the training is checked first.

Also reported, without changing the verdict: each fire, the cases that grow 10 to 50 ha, the comparison with the fair rule, and the published D-107 networks on the same cases.

Added on 2026-12-24, after an audit and before any result was seen: the same table against direct attack that finishes a started cell first, up to three drops ([D-128](EVALUATION.md#audit-of-the-simulator-and-the-training-d-128-2026-12-24)). It has no weights, so what it gains on a fire cannot be memory. It does not change the verdict.

Added on 2026-12-25, with two folds trained and no fold flown: the same table against `finish_urgent_heuristic`, the best rule of a search that was not allowed to use the three-drop limit ([D-131](EVALUATION.md#the-networks-against-the-best-written-rule-d-131-2026-12-25)). The published networks do not beat it on their own training fires, so the advantage that this experiment divides into memory and skill is over direct attack only.

### Settled before any fold was flown (2026-12-25, three folds trained)

An independent audit read the verdict code, looked for leaks in the first three folds and simulated the verdict 1,000 to 2,000 times per case. It found no leak, and the code does what the
table above says. Four points were open and are fixed here. The conditions of the table do not change.

- **How to read the labels.** "It generalises" means that at least half of the advantage over direct attack was kept. It does not mean that nothing was
  memorised, nor that the networks beat a good written rule. If the outside network only played as well as direct attack that finishes started cells, the
  label would still be "it generalises" in 91 % of the draws. So the result is given in this order: outside minus inside in hectares, the share with its interval,
  the label, and beside it the tables against the two better rules.
- **Precision.** With nothing lost, one seed per fold already moves outside minus inside by about ±1.8 ha (95 % of the draws), and an interval from only ten fires is too narrow. The t interval by
  fire is reported beside the bootstrap one, and a loss is not called established from the bootstrap interval alone.
- **Second seed.** Only if the label is "not clear": seed 43 in the five folds, with the same recipe. "Outside" is then the mean of the two networks that did not see the fire and "inside" the mean of
  the eight that did. Both labels are published, the first one first.
- **No verdict.** If "inside" is not below 0, the checks of `generalisation.py check` are repeated and the result is published as "no verdict". The folds are not trained again under this plan.

The flights and the label come from the version of the scripts that trained the folds (commit 1996108). `generalisation.py check`, from the current version, is run
before reading them: fires, weights, maps, updates, same code in the five folds and no fold started from other weights.

## Chance of a clear answer

Simulated with the three published networks on these ten fires, 1,500 draws per row. Memorising was modelled as losing the same share of the advantage in every case, which is a simplification.

| True share kept | Verdict: generalises | Memorises | Not clear |
|---|---|---|---|
| 100 % | **89 %** | 1 % | 10 % |
| 75 % | 85 % | 6 % | 9 % |
| 50 % | 47 % | 45 % | 9 % |
| 25 % | 5 % | **79 %** | 16 % |
| 17 % (what the unseen fires suggest) | 2 % | **81 %** | 17 % |

Around 50 % the verdict is a coin toss, so the share and its interval matter more than the label.

## Steps

1. **Code.** Add `--exclude-activations` to `pandion.geographic_ppo`: today only one fire can be held out besides the selection ones. Test that no excluded scenario reaches training.
2. **Maps.** Turn the ad hoc scripts that fitted the three maps into one command that takes the excluded fires. Check first that, with nothing excluded, it gives maps equivalent to the published ones. Equivalent, fixed before looking, on the areas that such a fit keeps for testing: log loss of the water map and of the arrival map near the fire (by the end) at most 0.01 above the published ones, and speed with a mean absolute log ratio under 0.10.
3. **Rehearsal.** A short training of fold 1 (a few updates) to check the splits recorded in the report, the maps and the time.
4. **Training.** The five folds, one after another. Everything is written in `runs/` of the main checkout, never in a worktree.
5. **Flights, verdict and documents,** whatever the result.

**Cost.** Seed 42 of D-107 took 2.4 hours for its 250 updates alone on the machine, so five folds are about 12 hours, for one night. Two at a time took 4 hours each and save little. The rehearsal confirms that pace (below). Nothing has to be bought or downloaded.

## Rehearsal (2026-12-24)

Commands, with `PYTHON` and `RUNS` pointing to the environment and the recorded runs:

```sh
experiments/generalisation/run_maps.sh 1 2 3 4 5     # collects the flights once, fits the maps
experiments/generalisation/train.sh 1 2 3 4 5        # a fold that has finished is skipped if run again
PYTHONPATH=. "$PYTHON" experiments/generalisation/generalisation.py check --out "$RUNS/generalisation-d126" 1 2 3 4 5
PYTHONPATH=. "$PYTHON" experiments/generalisation/generalisation.py evaluate --runs "$RUNS" --out "$RUNS/generalisation-d126"
```

If the list of excluded fires cannot be read, the map script exits before fitting that fold. After an interruption, run the same command again: finished maps, folds and flights are kept, and an unfinished step starts over. A step writes to a name ending in `.partial` and takes its final name only when it is complete. This was added while the folds were training, with the version of the scripts that came before it.

**The maps are equivalent** to the published ones with nothing excluded, by the criterion of step 2. The speed map passes narrowly:

| Map | Published | Fitted again | Limit |
|---|---|---|---|
| Water effect, log loss | 0.2043 | 0.2057 | 0.2143 |
| Arrival near the fire within 120 min, log loss | 0.2432 | 0.2443 | 0.2532 |
| Speed, mean absolute log ratio to the published | 0 | 0.098 | 0.10 |

The speed was first measured on one in eight of all the scenarios (0.097) and not on the test areas, as the criterion says; an independent review found it. On the 160 scenarios of the test areas it is 0.098 and still passes.

In that first sample, the speed difference is almost all in the slowest eighth of the cells (under 0.012 m/s, where fire takes over two hours to cross a cell): 0.53 there, 0.11 in the next eighth and at most 0.04 in the rest.

**Training.** Fold 1 with 3 updates, kept apart from the real runs: 40 to 44 seconds per update, against 39 to 50 in the first three of D-107. The report and the maps contain neither EMSR538 nor EMSR898. Its first attempt failed because the script looked for the maps in the wrong folder; it is corrected and the test now covers it.

**Final flights.** Tried on 32 of the 384 scenarios with that rehearsal network in the place of the five. This checks the code and says nothing about the question. The three published networks gave exactly their recorded results on all 32.

| Step | Time |
|---|---|
| Flights to fit the maps (once, done) | 6 min |
| Maps of each fold | 5 to 7 min |
| Training of each fold | about 2.5 h |
| Final flights | about 12 min |

## Fitting the maps with turned copies (2026-12-25, not used by D-126)

Training turns or mirrors seven of every eight episodes, and the maps were fitted without those copies. `fit_maps.py fit --turns` (or `run_maps.sh --turns FOLD...`) turns the recorded samples as `pandion/augmentation.py` turns a scenario, one orientation per batch, with the same updates per epoch and the same areas kept for testing. Nothing is flown again. Without the option the fit is the same, byte for byte. `run_maps.sh --turns` writes in `$RUNS/generalisation-turns` and reads the D-126 flights.

**Only the arrival map needs it.**

- **Water.** Its inputs do not depend on the orientation, except when several neighbours are equally bright: the collection then chose one by its position on the grid, and the flight chooses by wind and slope. With the choice of the flight, 0 of 42,868 turned rows differ from the unturned ones; with the one of the collection, 4,502 do. New collections also save the choice of the flight (`hold_oriented.npy`), and `--turns` uses it. The D-126 flights do not have it, so the exact loss of the water map on turned copies is not available.
- **Speed.** Quarter turns change nothing. A mirror changes only edges with the wind exactly along them, about 400 of the 41,673 test rows. The mean error of the logarithm of the travel time is 0.027 to 0.028 on dry cells, turned or not, with and without `--turns`.

**The fit and the flight read different water rows.** On 20 development scenarios flown once with `heuristic`, the choice differs in 418 of 6,124 rows (6.8 %). There the published map has a log loss of 0.276 with the choice of the collection and 0.260 with the one of the flight, a difference of −0.016 [−0.090, +0.028] by scenario. The mismatch exists, but no harm was measured.

**Arrival map.** Log loss near the fire on 640 grids of the five test areas, one fit per row, CPU. A complete fit takes hours there, so both versions used the same fixed part of the grids:

| Fit | Updates | 10 min, unturned | Turned | By the end, unturned | Turned |
|---|---|---|---|---|---|
| D-126, all the grids, without `--turns` | complete | 0.042 | 0.048 | 0.244 | 0.248 |
| 1/16 of the grids, without | 228 (its best) | 0.057 | 0.064 | 0.245 | 0.274 |
| 1/16, without | 285 | 0.058 | 0.069 | 0.277 | 0.320 |
| 1/16, with `--turns` | 285 (its best) | 0.066 | 0.065 | 0.331 | 0.323 |
| 1/32, without | 100 (its best) | 0.068 | 0.072 | 0.339 | 0.330 |
| 1/32, with `--turns` | 150 (its best) | 0.065 | 0.068 | 0.282 | 0.278 |

With `--turns` the two orientations score about the same, but the turned copies are not predicted clearly better: it wins with 1/32 of the grids and not with 1/16. One area (EMSR538) decides most of the difference. All these fits are far from the complete one at 10 minutes, so they do not say what a complete fit with `--turns` would give.

**Decision for the next training: not yet.** First repeat the complete arrival fit with `--turns` on the GPU, where the original took one to two minutes, with several seeds, and use it only if it lowers the loss on turned copies without raising it on unturned ones. An update costs the same; the number of updates needed by the complete fit is not known. The effect on the networks was not measured.

## Limits

- Leaving two fires out also removes about a sixth of the difficult cases, so part of any loss may come from having less data, not from memorising.
- The published recipe was tuned while looking at these ten fires. This measures what the networks keep, not whether the recipe itself suits them too well.
- The four fires that choose the checkpoint are the same in every fold.
- This is a diagnosis on development data. It cannot be published as a test on unseen fires.
