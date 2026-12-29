#!/bin/sh
# Usage: UPDATES=700 experiments/corrected-family/train.sh SEED
# EXTRA adds options. The recipe of the next trainings (D-171): EXTRA="--vine-states 999 --vary-weather --new-fires"
set -eu
SEED=${1:?usage: train.sh SEED}
HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-.venv/bin/python}
RUNS=${RUNS:-runs}
BASE=$RUNS/corrected-baseline-20261226
SCENARIOS_DIR=${SCENARIOS_DIR:-$BASE/training-family}
IMAGERY_DIR=${IMAGERY_DIR:-$BASE/training-images}
MAPS=${MAPS:-$BASE/maps-all}
OUT=${OUT:-$BASE/policy}
# Refuses wrong inputs, and prints the comparison areas to leave out.
EXCLUDE=$(PYTHONPATH="$HERE/../..${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" "$HERE/preflight.py" \
  --scenarios-dir "$SCENARIOS_DIR" --imagery-dir "$IMAGERY_DIR" --maps "$MAPS" --updates "${UPDATES:-}")
export PYTHON RUNS SCENARIOS_DIR IMAGERY_DIR MAPS OUT EXCLUDE UPDATES
HOLDOUT="" EXTRA="--selection-reference --target-state --keep-last-evaluations 3 ${EXTRA:-}" STATE="${STATE:-$OUT/seed$SEED.state}" \
exec "$HERE/../headline-d107/train.sh" "$SEED"
