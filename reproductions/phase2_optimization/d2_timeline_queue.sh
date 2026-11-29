#!/usr/bin/env bash
set -euo pipefail
: "${PY:?}"; : "${OUTPUT:?}"; : "${FLOW_CHECKPOINT:?}"
export PYTHONPATH=.:third_party/rti-locked CUDA_VISIBLE_DEVICES=0
for P in fast flow; do
 CKPT=checkpoints/cps_repro/pusht-train0-ema.ckpt
 if [ "$P" = flow ]; then CKPT="$FLOW_CHECKPOINT"; fi
 for M in sync aligned; do
 MODULE=runner; C=2; if [ "$M" = aligned ]; then MODULE=async_runner; C=8; fi
 "$PY" -u -m "reproductions.phase2_optimization.$MODULE" --policy "$P" --checkpoint "$CKPT" --output "$OUTPUT/${P}_${M}" --nfe 10 --chunk "$C" --episodes 10 --seed-start 28112800
 done
done
