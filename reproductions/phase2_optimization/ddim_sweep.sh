#!/usr/bin/env bash
set -euo pipefail
: "${PY:?Set PY to audited environment interpreter}"
: "${OUTPUT:?Set unique OUTPUT run directory}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONPATH=.:third_party/rti-locked
CKPT=checkpoints/cps_repro/pusht-train0-ema.ckpt
for N in 4 6 8 10 15 20; do
 "$PY" -u -m reproductions.phase2_optimization.evaluate --scheduler ddim --nfe "$N" --checkpoint "$CKPT" --output "$OUTPUT/ddim_$N"
done
