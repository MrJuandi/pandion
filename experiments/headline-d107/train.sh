#!/bin/sh
# Train one seed of the main configuration (D-107: any-cell actions, thermal image and learned maps
# instead of the spread formula, water on burning cells, no drop cap).
#
# usage: experiments/headline-d107/train.sh SEED
# environment (defaults in brackets):
#   PYTHON   [.venv/bin/python]
#   RUNS     [runs]           holds the family, the imagery and the learned maps listed in SHA256SUMS
#   SCENARIOS_DIR, IMAGERY_DIR   default to the October family and px4 imagery under RUNS
#   OUT      [runs/headline-d107-train]
#   DEVICE   [auto]           the recorded runs used mps
#   WORKERS  [9]              rollout workers (seeds 43 and 44 used 5)
#   MAPS, HOLDOUT, EXCLUDE, UPDATES   learned maps, held-out fire, other fires left out and length; the
#                             defaults are the recipe, and experiments/generalisation/train.sh changes them
#   STATE    [none]           file with the whole training state (D-134): run the same command again after an
#                             interruption and it goes on from the last update, adding to the same log
#   ASYNC_SELECTION [none]   set to 1 to run periodic selection during the next learner update
#   SELECTION_REFERENCE_CACHE [none]   shared SQLite file for --selection-reference
#   EXTRA    [none]           more options for the command, after the recipe (experiments/teams/train.sh)
#
# The recorded networks were trained from commit cad7d58 (code archived with the runs), before the
# fixes of D-111 and D-116. Training on a GPU is not bit-for-bit deterministic, so a new run reproduces
# the recipe, not the exact weights. At the end this command also flies the held-out incident of the
# report, which the recorded runs did not; that does not affect the weights.
set -eu
SEED=${1:?usage: train.sh SEED}
PYTHON=${PYTHON:-.venv/bin/python}
RUNS=${RUNS:-runs}
OUT=${OUT:-runs/headline-d107-train}
DEVICE=${DEVICE:-auto}
WORKERS=${WORKERS:-9}
MAPS=${MAPS:-$RUNS/geographic-free-water-20261126}
HOLDOUT=${HOLDOUT-EMSR837_AOI06}
UPDATES=${UPDATES:-250}
ASYNC_SELECTION=${ASYNC_SELECTION:-0}
case "$ASYNC_SELECTION" in
  0) set -- ;;
  1) set -- --async-selection ;;
  *) echo "ASYNC_SELECTION must be 0 or 1" >&2; exit 2 ;;
esac
mkdir -p "$OUT"
LOG="$OUT/seed$SEED.log"
FIFO="$OUT/seed$SEED.pipe.$$"
trap 'rm -f "$FIFO"' EXIT
rm -f "$FIFO"
mkfifo "$FIFO"
tee ${STATE:+-a} "$LOG" < "$FIFO" &
TEE_PID=$!
set +e
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_ENABLE_MPS_FALLBACK=1 "$PYTHON" -u -m pandion.geographic_ppo --select --candidates 1 \
  --scenarios-dir "${SCENARIOS_DIR:-$RUNS/geographic-multi-ignition-family-d73-20261006}" \
  --imagery-dir "${IMAGERY_DIR:-$RUNS/geographic-imagery-s2-d73-px4-20261006}" \
  --device "$DEVICE" --ppo-epochs 4 --minibatches 4 --gae-lambda 0.95 --reward-scaling --target-kl 0.02 \
  --entropy-coef 0.01 --entropy-coef-final 0.001 --input-mode image --thermal --measured-intensity \
  --action-mode frontier --fleet-size 2 --skip-forced --drop-bonus 0 --augment --slot-features \
  --drop-distances 0 --gamma 1.0 --reward-reference heuristic --action-features --action-skip \
  --learned-speed "$MAPS/learned_spread.npz" --learned-hold "$MAPS/learned_hold.npz" \
  --learned-burn "$MAPS/learned_arrival.npz" --water-on-burning --drop-cap none \
  ${HOLDOUT:+--holdout-activation "$HOLDOUT"} ${EXCLUDE:+--exclude-activations $EXCLUDE} --selection-activations EMSR719 EMSR892 EMSR632 EMSR457 \
  --updates "$UPDATES" --episodes-per-update 32 --checkpoint-every 25 --eval-every 25 \
  --rollout-workers "$WORKERS" --vine-states 4 --vine-actions 4 --seed "$SEED" \
  ${STATE:+--state "$STATE" --continue-state} \
  "$@" ${SELECTION_REFERENCE_CACHE:+--selection-reference-cache "$SELECTION_REFERENCE_CACHE"} \
  --checkpoint "$OUT/seed$SEED.pt" --output "$OUT/seed$SEED.json" ${EXTRA:-} > "$FIFO" 2>&1
STATUS=$?
set -e
wait "$TEE_PID" || true
exit "$STATUS"
