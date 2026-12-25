#!/bin/sh
# Collect the flights once and fit the maps of D-126: all fires, to compare with the published ones, and the folds asked for.
#
# usage: experiments/generalisation/run_maps.sh [--turns] FOLD...      (1 to 5)
# environment (defaults in brackets): PYTHON [.venv/bin/python], RUNS [runs], OUT [$RUNS/generalisation-d126], DATA [$OUT/data], WORKERS [9]
# With --turns: OUT [$RUNS/generalisation-turns], and DATA is the D-126 collection when OUT has none.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-.venv/bin/python}
RUNS=${RUNS:-runs}
TURNS=
DEFAULT_OUT=$RUNS/generalisation-d126
if [ "${1:-}" = --turns ]; then
  TURNS=--turns
  DEFAULT_OUT=$RUNS/generalisation-turns
  shift
fi
OUT=${OUT:-$DEFAULT_OUT}
DEFAULT_DATA=$OUT/data
if [ -n "$TURNS" ] && [ ! -f "$DEFAULT_DATA/collected.json" ] && [ -f "$RUNS/generalisation-d126/data/collected.json" ]; then
  DEFAULT_DATA=$RUNS/generalisation-d126/data
fi
DATA=${DATA:-$DEFAULT_DATA}
PYTHONPATH=$(cd "$HERE/../.." && pwd); export PYTHONPATH
mkdir -p "$OUT"
if [ ! -f "$DATA/collected.json" ]; then
  OMP_NUM_THREADS=1 "$PYTHON" "$HERE/fit_maps.py" collect --runs "$RUNS" --data "$DATA" --workers "${WORKERS:-9}"
fi
if [ ! -f "$OUT/maps-all/maps.json" ]; then
  "$PYTHON" "$HERE/fit_maps.py" fit --data "$DATA" --out "$OUT/maps-all" ${TURNS:+"$TURNS"}
fi
if [ ! -f "$OUT/maps-compared.json" ]; then
  "$PYTHON" "$HERE/fit_maps.py" compare --data "$DATA" --maps "$RUNS/geographic-free-water-20261126" "$OUT/maps-all" > "$OUT/maps-compared.json.partial"
  mv "$OUT/maps-compared.json.partial" "$OUT/maps-compared.json"
  cat "$OUT/maps-compared.json"
fi
for FOLD in "$@"; do
  if [ -f "$OUT/maps-fold$FOLD/maps.json" ]; then
    echo "fold $FOLD: already fitted"; continue
  fi
  FIRES=$("$PYTHON" "$HERE/generalisation.py" fires "$FOLD")
  # The lookup prints a space-separated list of incident IDs.
  # shellcheck disable=SC2086
  "$PYTHON" "$HERE/fit_maps.py" fit --data "$DATA" --out "$OUT/maps-fold$FOLD" ${TURNS:+"$TURNS"} --exclude $FIRES
done
