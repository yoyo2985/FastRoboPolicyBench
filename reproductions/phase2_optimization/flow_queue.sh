#!/usr/bin/env bash
set -euo pipefail
: "${PY:?}" "${OUTPUT:?}"
export PYTHONPATH=.:third_party/rti-locked
for S in euler midpoint heun; do
 for N in 4 6 8 10 20; do
  for SEED in 28112800 28112810; do
   "$PY" -u -m reproductions.phase2_optimization.flow_eval --solver "$S" --nfe "$N" --seed-start "$SEED" --checkpoint runs/acceleration_methods/sweep_20261126b/flow/best.pt --output "$OUTPUT/${S}_${N}_${SEED}"
  done
 done
done
