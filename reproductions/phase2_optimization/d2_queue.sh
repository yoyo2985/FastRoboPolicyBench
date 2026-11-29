#!/usr/bin/env bash
set -euo pipefail
: "${PY:?}"; : "${OUTPUT:?}"; : "${FLOW_CHECKPOINT:?}"
export PYTHONPATH=.:third_party/rti-locked CUDA_VISIBLE_DEVICES=0
for P in fast flow; do
 CKPT=checkpoints/cps_repro/pusht-train0-ema.ckpt
 if [ "$P" = flow ]; then CKPT="$FLOW_CHECKPOINT"; fi
 for V in sync unaligned aligned gated period delay; do
 ARGS=(--policy "$P"); E=40; MODULE=async_runner
 case "$V" in sync) MODULE=runner;; unaligned) ARGS+=(--unaligned);; gated) ARGS+=(--gated);; period) ARGS+=(--period .02); E=10;; delay) ARGS+=(--delay .05); E=10;; esac
 "$PY" -u -m "reproductions.phase2_optimization.$MODULE" --checkpoint "$CKPT" --output "$OUTPUT/${P}_${V}" --nfe 10 --chunk 8 --episodes "$E" --seed-start 28112800 "${ARGS[@]}"
 done
done
