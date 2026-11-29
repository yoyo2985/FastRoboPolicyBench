#!/usr/bin/env bash
set -euo pipefail
: "${PY:?}"; : "${OUTPUT:?}"
export PYTHONPATH=.:third_party/rti-locked CUDA_VISIBLE_DEVICES=0
for M in state plan interrupt; do
 for T in .01 .03 .06 .10; do
 "$PY" -u -m reproductions.phase2_optimization.runner --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --output "$OUTPUT/${M}_${T}" --mode state --chunk-mode "$M" --threshold "$T" --nfe 20 --low 6 --episodes 40 --seed-start 28112800
 done
done
