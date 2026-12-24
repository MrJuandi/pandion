#!/bin/sh
# Collect the flights once and fit the maps of D-126: all fires, to compare with the published ones, and the folds asked for.
#
# usage: experiments/generalisation/run_maps.sh FOLD...      (1 to 5)
# environment (defaults in brackets): PYTHON [.venv/bin/python], RUNS [runs], OUT [$RUNS/generalisation-d126], WORKERS [9]
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-.venv/bin/python}
RUNS=${RUNS:-runs}
OUT=${OUT:-$RUNS/generalisation-d126}
PYTHONPATH=$(cd "$HERE/../.." && pwd); export PYTHONPATH
mkdir -p "$OUT"
if [ ! -f "$OUT/data/collected.json" ]; then
  OMP_NUM_THREADS=1 "$PYTHON" "$HERE/fit_maps.py" collect --runs "$RUNS" --data "$OUT/data" --workers "${WORKERS:-9}"
fi
if [ ! -f "$OUT/maps-all/maps.json" ]; then
  "$PYTHON" "$HERE/fit_maps.py" fit --data "$OUT/data" --out "$OUT/maps-all"
fi
if [ ! -f "$OUT/maps-compared.json" ]; then
  "$PYTHON" "$HERE/fit_maps.py" compare --data "$OUT/data" --maps "$RUNS/geographic-free-water-20261126" "$OUT/maps-all" > "$OUT/maps-compared.json.partial"
  mv "$OUT/maps-compared.json.partial" "$OUT/maps-compared.json"
  cat "$OUT/maps-compared.json"
fi
for FOLD in "$@"; do
  if [ -f "$OUT/maps-fold$FOLD/maps.json" ]; then
    echo "fold $FOLD: already fitted"; continue
  fi
  # shellcheck disable=SC2046
  "$PYTHON" "$HERE/fit_maps.py" fit --data "$OUT/data" --out "$OUT/maps-fold$FOLD" --exclude $("$PYTHON" "$HERE/generalisation.py" fires "$FOLD")
done
