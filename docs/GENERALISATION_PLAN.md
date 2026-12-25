# Plan: does D-107 keep its advantage on fires it did not train on?

Written on 2026-12-24, before any training. Decision D-126. **Status: steps 1 to 3 done; the five trainings, approved by the owner on 2026-12-24, are under way. No result yet.**

**Correction of 2026-12-24, before any result was seen:** this plan called EMSR837 one fire. It is one activation with nine separate burnt areas, and its difficult cases come from four of them. The criterion, the folds and the measure do not change.

## Question

On difficult fires D-107 beats direct attack by 5.6 ha where it trained and by 0.9 ha on the unseen activations ([analysis](EVALUATION.md#d-107-against-direct-attack-by-difficulty-2026-12-24)). Fire size does not explain it. Two explanations remain:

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

Added on 2026-12-25, with two folds trained and no fold flown: the same table against `finish_urgent_heuristic`, the best written rule found ([D-131](EVALUATION.md#the-networks-against-the-best-written-rule-d-131-2026-12-25)). The published networks do not beat it on their own training fires, so the advantage that this experiment divides into memory and skill is over direct attack only.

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
PYTHONPATH=. "$PYTHON" experiments/generalisation/generalisation.py evaluate --runs "$RUNS" --out "$RUNS/generalisation-d126"
```

After an interruption, run the same command again: finished maps, folds and flights are kept, and an unfinished step starts over. A step writes to a name ending in `.partial` and takes its final name only when it is complete. This was added while the folds were training, with the version of the scripts that came before it.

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

## Limits

- Leaving two fires out also removes about a sixth of the difficult cases, so part of any loss may come from having less data, not from memorising.
- The published recipe was tuned while looking at these ten fires. This measures what the networks keep, not whether the recipe itself suits them too well.
- The four fires that choose the checkpoint are the same in every fold.
- This is a diagnosis on development data. It cannot be published as a test on unseen fires.
