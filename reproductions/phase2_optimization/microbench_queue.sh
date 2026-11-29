#!/usr/bin/env bash
set -euo pipefail
: "${PY:?}"; : "${OUTPUT:?}"; : "${FLOW_CHECKPOINT:?}"
export PYTHONPATH=.:third_party/rti-locked CUDA_VISIBLE_DEVICES=0
mkdir -p "$OUTPUT"
CACHE_ROOT=$(cd "$OUTPUT" && pwd)
for P in fast flow; do
 CKPT=checkpoints/cps_repro/pusht-train0-ema.ckpt
 if [ "$P" = flow ]; then CKPT="$FLOW_CHECKPOINT"; fi
 for V in fp32 tf32 fp16 bf16 inference graph compile graph_tf32; do
 CACHE_ARGS=()
 if [ "$V" = compile ]; then
  CACHE_ARGS+=("TORCHINDUCTOR_CACHE_DIR=${CACHE_ROOT}/cache_${P}_${V}_inductor" "TRITON_CACHE_DIR=${CACHE_ROOT}/cache_${P}_${V}_triton")
 fi
 timeout --kill-after=30s 900 env "${CACHE_ARGS[@]}" "$PY" -u -m reproductions.phase2_optimization.microbench --policy "$P" --backend "$V" --checkpoint "$CKPT" --output "$OUTPUT/${P}_${V}" > "$OUTPUT/${P}_${V}.log" 2>&1 || printf '%s\n' "FAILED_OR_TIMEOUT $P $V" >> "$OUTPUT/driver_failures.log"
 done
done
