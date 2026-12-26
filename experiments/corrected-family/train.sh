#!/bin/sh
# Usage: UPDATES=250 experiments/corrected-family/train.sh SEED
set -eu
SEED=${1:?usage: train.sh SEED}
: "${UPDATES:?set UPDATES to the length chosen in step 1}"
HERE=$(cd "$(dirname "$0")" && pwd)
RUNS=${RUNS:-runs}
BASE=$RUNS/corrected-family-20261226
OUT=${OUT:-$BASE/policy}
SCENARIOS_DIR=${SCENARIOS_DIR:-$BASE/training-family} \
IMAGERY_DIR=${IMAGERY_DIR:-$BASE/training-images} \
MAPS=${MAPS:-$BASE/maps-all} OUT="$OUT" STATE="${STATE:-$OUT/seed$SEED.state}" \
HOLDOUT="" EXCLUDE=EMSR837 EXTRA="--selection-reference --target-state --keep-last-evaluations 3" UPDATES="$UPDATES" \
exec "$HERE/../headline-d107/train.sh" "$SEED"
