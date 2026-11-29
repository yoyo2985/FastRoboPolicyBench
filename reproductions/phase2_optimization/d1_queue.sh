#!/usr/bin/env bash
set -euo pipefail
: "${PY:?}"; : "${OUTPUT:?}"; : "${FLOW_CHECKPOINT:?}"
export PYTHONPATH=.:third_party/rti-locked CUDA_VISIBLE_DEVICES=0
for P in fast flow; do
 for V in fp32 tf32 fp16 bf16 inference graph compile graph_tf32; do
 ARGS=(--policy "$P"); CKPT=checkpoints/cps_repro/pusht-train0-ema.ckpt
 if [ "$P" = flow ]; then CKPT="$FLOW_CHECKPOINT"; fi
 case "$V" in fp32|tf32|fp16|bf16) ARGS+=(--precision "$V");; inference) ARGS+=(--inference-mode);; graph) ARGS+=(--graph);; compile) ARGS+=(--compile);; graph_tf32) ARGS+=(--graph --precision tf32);; esac
 timeout 900 "$PY" -u -m reproductions.phase2_optimization.runner --checkpoint "$CKPT" --output "$OUTPUT/${P}_${V}" --nfe 10 --episodes 20 --seed-start 28112800 "${ARGS[@]}" || printf '%s\n' "FAILED $P $V" >> "$OUTPUT/failures.log"
 done
done
