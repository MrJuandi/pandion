#!/bin/sh
# Run the inventory and, while the CORINE service does not answer, try again every half hour.
#
# usage: experiments/new-fires/run.sh [--clc2018 FILE]      environment: PYTHON [.venv/bin/python], OUT [runs/new-fires], TRIES [48]
set -u
PYTHONPATH=$(cd "$(dirname "$0")/../.." && pwd); export PYTHONPATH
TRY=1
while :; do
  echo "=== $(date '+%F %T') try $TRY"
  "${PYTHON:-.venv/bin/python}" "$(dirname "$0")/inventory.py" --out "${OUT:-runs/new-fires}" "$@"
  CODE=$?
  if [ "$CODE" -ne 75 ] || [ "$TRY" -ge "${TRIES:-48}" ]; then echo "=== $(date '+%F %T') finished with exit $CODE"; exit "$CODE"; fi
  TRY=$((TRY + 1)); sleep 1800
done
