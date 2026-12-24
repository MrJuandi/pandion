#!/bin/sh
# Train folds of D-126 one after another with the recipe of the main configuration (experiments/headline-d107/train.sh).
# The two fires of the fold and EMSR837 are left out and are not flown at the end, so no result is seen before all finish.
#
# usage: experiments/generalisation/train.sh FOLD...         (1 to 5; run_maps.sh must have fitted their maps)
# environment (defaults in brackets): PYTHON [.venv/bin/python], RUNS [runs], OUT [$RUNS/generalisation-d126],
#   WORKERS [9], UPDATES [250]. A fold whose report exists is skipped, so the command can be run again after a stop.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-.venv/bin/python}; export PYTHON
RUNS=${RUNS:-runs}; export RUNS
OUT=${OUT:-$RUNS/generalisation-d126}
PYTHONPATH=$(cd "$HERE/../.." && pwd); export PYTHONPATH
for FOLD in "$@"; do
  if [ -f "$OUT/fold$FOLD/seed42.json" ]; then
    "$PYTHON" "$HERE/generalisation.py" check --out "$OUT" --updates "${UPDATES:-250}" "$FOLD"
    echo "fold $FOLD: already trained"; continue
  fi
  test -f "$OUT/maps-fold$FOLD/maps.json"
  FIRES=$("$PYTHON" "$HERE/generalisation.py" fires "$FOLD")
  # MAPS goes first: a shell may already use the new OUT for what follows it on the line.
  MAPS="$OUT/maps-fold$FOLD" OUT="$OUT/fold$FOLD" HOLDOUT="" EXCLUDE="$FIRES EMSR837" "$HERE/../headline-d107/train.sh" 42
  "$PYTHON" "$HERE/generalisation.py" check --out "$OUT" --updates "${UPDATES:-250}" "$FOLD"
done
