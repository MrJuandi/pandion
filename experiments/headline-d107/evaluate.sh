#!/bin/sh
# Score the main configuration (D-107, three seeds) and rebuild its README table.
#
# usage: experiments/headline-d107/evaluate.sh
# environment (defaults in brackets):
#   PYTHON   [.venv/bin/python]
#   RUNS     [runs]           holds every file listed in SHA256SUMS, at those relative paths
#   SUMS     [SHA256SUMS next to this script]   checksum file, relative to the calling directory
#   OUT      [runs/headline-d107-eval]
#   WORKERS  [6]
#
# Checks the inputs against SHA256SUMS, then flies the three seeds and the rules on the 312 unseen
# scenarios (288 of EMSR837 and 24 of EMSR590) and a seeded sample of 120 development scenarios, all
# with water on burning cells and no drop cap. Compare the summary with
# experiments/headline-d107/expected-summary.json. The reserved split is never opened.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-.venv/bin/python}
RUNS=${RUNS:-runs}
SUMS=${SUMS:-"$HERE/SHA256SUMS"}
case "$SUMS" in
  /*) ;;
  *) SUMS="$PWD/$SUMS" ;;
esac
OUT=${OUT:-runs/headline-d107-eval}
WORKERS=${WORKERS:-6}
(cd "$RUNS" && shasum -a 256 -c --quiet "$SUMS")
mkdir -p "$OUT"
D107="$RUNS/geographic-free-water-20261126"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PYTHON" -m pandion.headline_eval evaluate \
  --report "$D107/v1.json" --learned-dir "$D107" \
  --scenarios-dir "$RUNS/geographic-multi-ignition-family-d73-20261006" \
  --imagery-dir "$RUNS/geographic-imagery-s2-d73-px4-20261006" \
  --validation-activation EMSR590 \
  --checkpoint seed42="$D107/v1.pt" --checkpoint seed43="$D107/v2.pt" --checkpoint seed44="$D107/v3.pt" \
  --reference fair_rule=blind_hold_aware_heuristic \
  --reference fair_rule_burning_only=blind_hold_aware_heuristic:burning_only \
  --reference hold_aware_burning_only=hold_aware_heuristic:burning_only \
  --workers "$WORKERS" --output "$OUT/evaluation.json"
"$PYTHON" -m pandion.headline_eval summarize --evaluation "$OUT/evaluation.json" \
  --policy free_water=seed42,seed43,seed44 --blocks \
  --reference fair_rule --reference fair_rule_burning_only --reference hold_aware_burning_only \
  --reference heuristic --reference no_intervention --output "$OUT/summary.json"
