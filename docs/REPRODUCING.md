# Reproducing the headline results

This page rebuilds the results of the main configuration (D-107), which the [README](../README.md) summarises, and of the earlier D-85 configuration. Both use the same [environment](#environment). Two things in the README table need more than `evaluate.sh`: the finishing-rule row (`python -m experiments.rules.against_networks`, [what it needs](USAGE.md#compare-rules-and-networks)) and the intervals that also resample training seeds (`summarize --blocks --seed-intervals`, [packaged evaluation](EVALUATION.md#packaged-evaluation-of-the-main-configuration-d-121-2026-12-24)).

## Main configuration (D-107)

| Step | Status |
|---|---|
| Scoring the networks | **Exact.** On 2026-12-24, with this repository's code, one of the 2,496 stored flights on the 312 unseen scenarios differed, because of a fix made after training (D-116). |
| Summary | [`expected-summary.json`](../experiments/headline-d107/expected-summary.json) is the output of that run. |
| Training new weights | Recipe only: same options as the recorded runs, checked flag by flag, not run again. The recorded networks come from commit `cad7d58` on Apple MPS, and the training code has changed since (D-111, D-116). |

Put the files listed in [`experiments/headline-d107/SHA256SUMS`](../experiments/headline-d107/SHA256SUMS) under one folder (default `runs/`): the scenario family and the imagery described under [Inputs](#inputs), and from `geographic-free-water-20261126/` the weights `v1.pt`, `v2.pt`, `v3.pt` (seeds 42, 43, 44), the report `v1.json` and the three learned maps `learned_*.npz`. Then:

```sh
RUNS=runs WORKERS=9 experiments/headline-d107/evaluate.sh   # 7 minutes with 9 workers on an M3 Pro, CPU only
experiments/headline-d107/train.sh 42                       # one seed of the recipe
```

`experiments/headline-d107/package.py --runs RUNS --output FILE.zip` checks the same files and the scenarios, and puts them in one reproducible ZIP with the [model card](../experiments/headline-d107/MODEL_CARD.md). It rejects JSON with non-finite numbers, including exponents that overflow. It never includes the reserved scenarios. Three of the recorded files (`v1.json`, the scenario manifest and the imagery `sources.json`) contain paths of the computer where they were made, so the ZIP carries copies with only the file names; the originals are checked first and do not change. Inside the ZIP, `SHA256SUMS` describes the published files, `SHA256SUMS.original` is the list in this repository, and `CLEANED.txt` names the three copies. To score an unpacked ZIP:

```sh
RUNS=folder SUMS=folder/SHA256SUMS WORKERS=9 experiments/headline-d107/evaluate.sh
```

Checked on 2026-12-24 with the recorded files: 1,428 files, 174 MB, every sum correct, and the scenarios load. Nothing has been published: the weights still have no license.

`evaluate.sh` checks the hashes, flies the networks and the rules, and writes `runs/headline-d107-eval/summary.json`. Policy minus `fair_rule` should be −3.66, [−5.38, −2.21] by mapped area.

## Earlier configuration (D-85)

PPO with branched advantages (D-85) and with Monte Carlo/GAE advantages (D-84), three seeds each, two aircraft, scored against the downwind heuristic and the hold-aware rule on the 288 held-out EMSR837 scenarios.

| Step | Status |
|---|---|
| Scoring the published checkpoints | **Exact.** On 2026-11-27, with this repository's code, the D-85 checkpoints gave the same final burned area as the recorded evaluation in all 1,224 policy rows (3 seeds × 408 scenarios), and the references matched row by row. |
| Three-seed summary | Exact. `experiments/headline-d85/evaluate.sh` scored all six checkpoints (D-85 and D-84); every mean, interval, per-seed value and paired difference equals the recorded `three-seed.json`. |
| Training new weights | Recipe only. The checkpoints were trained from commit `18362dc` plus the D-85 branching code (later committed), on Apple MPS. The exact scoring match shows that the simulator and the inference path have not changed for this configuration since then. Training on a GPU is not bit-for-bit deterministic, however, and the training code has changed since (D-86 to D-107). A new run therefore reproduces the recipe, not the exact weights, and that has not been checked by retraining. |
| Building the scenario family and imagery from the raw sources | Documented step by step in [USAGE.md](USAGE.md#build-scenarios) (CEMS catalogue, geographic family, environment family, multi-ignition family, Sentinel-2 imagery and its 2 × 2 downsample). Not re-run end to end for this page; the inputs are identified by hash instead. The tools of today read corrected heights (D-113), so a family built now does not match these hashes. |

## Environment

Python 3.12, not a later version, with the pinned extras. A C compiler is needed ([why](GETTING_STARTED.md#2-install-the-simulator)):

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[standard,rl]"
```

`pyproject.toml` pins `numpy==1.26.4`, `pyretechnics==2026.8.10` and `torch==2.14.0`, the versions used for the check above. The `requirements-*.txt` files carry the same pins for CI.

## Inputs

For D-85, put the following under one folder (default `runs/`), at these relative paths. [`experiments/headline-d85/SHA256SUMS`](../experiments/headline-d85/SHA256SUMS) lists the SHA-256 of every file, and `evaluate.sh` checks them before it runs:

- `geographic-multi-ignition-family-d73-20261006/`: the scenario family (manifest hash in `SHA256SUMS`). The loader verifies every scenario against the manifest's scenario hashes.
- `geographic-imagery-s2-d73-px4-20261006/`: pre-fire Sentinel-2 imagery at 4 px per cell.
- `geographic-vine-d85-20261117/seed{42,43,44}.pt.best`: the selected D-85 weights, and `seed42.json`, the training report that gives the inference options.
- `geographic-selection-incidents-d84-20261117/seed{42,43,44}.pt.best`: the selected D-84 weights.

These files are not in Git (`runs/` is ignored). The project owner will decide how to publish them, for example as a release asset with the data licences reviewed (see [PUBLICATION_CHECKLIST.md](PUBLICATION_CHECKLIST.md)). The scenario family contains modified Copernicus EMS products and the imagery contains modified Copernicus Sentinel data.

## Commands for D-85

Score the six checkpoints and rebuild the table (CPU only):

```sh
RUNS=runs WORKERS=6 experiments/headline-d85/evaluate.sh
```

It writes `runs/headline-d85-eval/evaluation.json` (per-scenario rows, with checkpoint and report hashes) and `summary.json`. Compare `summary.json` with [`experiments/headline-d85/expected-summary.json`](../experiments/headline-d85/expected-summary.json). Held out, `branched` minus `heuristic` should be −3.09 [−4.52, −1.88] and minus `hold_aware_heuristic` −0.03 [−0.44, +0.35].

Train one seed of the recipe (2 to 3 hours per seed on an M3 Pro when it was recorded; [an update is shorter now](TRAINING_PERFORMANCE.md#a-whole-update-measured-and-shortened-2026-12-25)):

```sh
experiments/headline-d85/train.sh 42          # D-85, branched advantages
VINE=0 experiments/headline-d85/train.sh 42   # D-84, Monte Carlo/GAE advantages
```

`pandion.headline_eval evaluate --help` and `summarize --help` describe the general commands. They replace the ad hoc `eval_ckpt.py` and `three_seed.py` archived with the runs (D-110).
