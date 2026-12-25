#!/bin/sh
# Train the arms of README.md one after another with the recipe of the main configuration (experiments/headline-d107/train.sh).
#
# usage: experiments/teams/train.sh [ARM-SEED...]            (all six by default, in the order of the protocol)
# environment (defaults in brackets): RUNS [runs], OUT [$RUNS/teams], and those of headline-d107/train.sh.
# A network whose report exists is skipped and an interrupted one goes on from its last update, so the command can be run
# again after a stop. The code must not change until the last one finishes.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
RUNS=${RUNS:-runs}; export RUNS
ROOT=${OUT:-$RUNS/teams}
[ $# -gt 0 ] || set -- one-42 separate-42 blind-42 one-43 separate-43 blind-43
for NAME in "$@"; do
  ARM=${NAME%-*}; SEED=${NAME##*-}
  case "$ARM" in
    one) OPTIONS="" ;;
    separate) OPTIONS="--team separate" ;;
    blind) OPTIONS="--team separate --blind-team" ;;
    *) echo "unknown arm: $NAME" >&2; exit 2 ;;
  esac
  DIR="$ROOT/$ARM"
  if [ -f "$DIR/seed$SEED.json" ]; then echo "$NAME: already trained"; continue; fi
  echo "$NAME"
  OUT="$DIR" STATE="$DIR/seed$SEED.state" EXTRA="$OPTIONS ${EXTRA:-}" "$HERE/../headline-d107/train.sh" "$SEED"
done
