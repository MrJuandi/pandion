# Reproducible research

How seeds, files, weights and reports are tied together, so that a result can be repeated and two results can be compared. Reviewed on 2026-12-26. The checks made when this was built are in [history](history/FIRST_REAL_FAMILIES.md#workspace-checks-of-2026-10-06).

## Scenario identity and experimental seeds

Environment-family 0.2 keeps creation time in the family manifest, outside the
scenario payload. Terrain acquisition dates, weather capture/delivery times,
source hashes and scientific inputs remain part of the scenario. Generation
clocks named `created_at_utc` and `generated_at_utc` are removed from newly
derived scenario payloads, including nested terrain metadata.

Ignition and multi-ignition family 0.2 accept `--seed` (default 0). Their draws
use the parent content digest, experimental seed and variant index. With the
same inputs, settings and seed, regeneration at another wall-clock time gives
the same environmental scenarios, foci, wind and scenario hashes. Change the
experimental seed explicitly to request another draw.

```sh
python -m pandion.multi_ignition_family --scenarios-dir runs/environment-family \
  --output-dir runs/multi-family-seed42 --seed 42
python -m pandion.ignition_family --scenarios-dir runs/environment-family \
  --output-dir runs/ignition-family-seed42 --seed 42
```

Existing artifacts are not rewritten. Their complete-payload `scenario_hash`
and manifest checks remain unchanged. The additional `content_sha256` ignores
generation clocks, while preserving scientific timestamps. A child retains
its original parent's full hash for lineage: different legacy parent artifacts
can therefore share a content digest and a draw while retaining distinct full
child hashes. The 0.2 generator is a new experimental configuration, not an
exact reproduction of the 0.1 draw algorithm.

The recorded October family was drawn before this rule, so today's generator does not repeat it ([detail](../experiments/corrected-family/README.md#the-paired-cases)). It is kept by its hashes.

## Weights and their report

A weights file is only numbers. Its report says how to use them, and `<checkpoint>.artifact.json` ties both by hash.

- **A report records** the hash of the weights, the options needed to fly them, the learned maps with their hashes, the code files, the package versions, and the scenarios and images used.
- **With `--training-report`,** evaluation and workspace take the options from it. An option that contradicts it stops the command.
- **Old reports** without hashes still load, with a warning. If they do not say `skip_forced`, give it by hand with `--skip-forced` or `--no-skip-forced`.
- **Best weights.** A selection report also records the hash of `<checkpoint>.best`. With several candidates each one keeps `<checkpoint>.seed<S>.best` and `.partial`, and only the chosen one is copied (D-115).
- **Training state** (`--state`) is another file, with everything needed to go on. It is accepted only with the same options, data, code and packages (D-134).
- **While a report is replaced,** the `.artifact.json` accepts the old and the new one, so a run killed at that moment leaves a report that loads.

Evaluation, workspace and folds fly the network with the same code, without collecting training data.

## Catalogue of experiments

```sh
python -m pandion.experiment_catalog runs/experiment-a runs/experiment-b \
  --output runs/catalog.json --html runs/catalog.html
```

The searchable offline catalog indexes reports, checkpoint bytes, family
manifests, replays and workspaces. It records configuration, results, source
version, hashes, associations, missing checkpoints and read errors. The command
still writes the catalog when some files cannot be read, prints them and exits
with status 1; it writes nothing when it finds no artifact. It does not load
models or run episodes. Scenario directories (`development`, `validation`,
`reserved`) and raw inputs are omitted from recursive scans; family membership
comes from manifests. Existing legacy weights are listed as unbound rather than
paired by filename. Each newly built workspace also emits `experiments.json`
and `experiments.html`, with hashes of its replay artifacts in `manifest.json`.

## Comparable reports

`--holdout-activation EMSR602_AOI02` now excludes **all AOIs of EMSR602** from
training and scores that group after selection on validation. This changes the
meaning of future folds. Historical AOI-specific folds retain their original
meaning and cannot be pooled as separate independent incidents from one group.

```sh
python -m pandion.fold_report runs/folds --output runs/fold-summary.json
python -m pandion.fold_report runs/folds --strict --output runs/fold-summary-strict.json
```

The report rejects changed configurations/source/runtime versions, effective
inference options (`drop_distances`, `action_features`, `action_skip`,
`measured_intensity`, `water_model`, `frontier_ceiling`, and `learned_*` by
digest when both reports record one or by path otherwise), collection mode
(`rollout_envs`, while allowing different `rollout_workers` counts), different
dataset universes or selection sets, repeated group/seed folds, mismatched
scenario hashes, inconsistent baselines, invalid areas and shared incident,
content, source-product or parent lineage across partitions. Complete metadata
allows dataset/imagery relocation without relying on directory names. Strict
mode requires complete provenance (including `collection`); default mode retains
explicitly limited legacy summaries. This is a metadata audit, not independent
reconstruction of every historical experiment.

Scenario bootstrap intervals are conditional on the observed groups and the
mean over available training seeds. A separate pooled interval resamples
incident groups and their scenarios. Per-seed means and sample standard
deviations are descriptive; one available seed yields no estimate of seed
variation.
