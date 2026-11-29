#!/usr/bin/env bash
set -euo pipefail
: "${PY:?}"; : "${OUTPUT:?}"; : "${FLOW_CHECKPOINT:?}"
export PYTHONPATH=.:third_party/rti-locked CUDA_VISIBLE_DEVICES=0
for P in dp fast flow adaptive; do
 for B in 1 4 10 32; do
 E=20; if [ "$B" = 32 ]; then E=32; fi
 ARGS=(); CHECKPOINT=checkpoints/cps_repro/pusht-train0-ema.ckpt
 case "$P" in dp) ARGS+=(--policy dp);; fast) ARGS+=(--nfe 20);; flow) ARGS+=(--policy flow --nfe 10); CHECKPOINT="$FLOW_CHECKPOINT";; adaptive) ARGS+=(--mode state --nfe 10 --low 6);; esac
 "$PY" -u -m reproductions.phase2_optimization.runner --checkpoint "$CHECKPOINT" --output "$OUTPUT/${P}_batch${B}" --batch "$B" --episodes "$E" --seed-start 28112800 "${ARGS[@]}" || printf '%s\n' "FAILED $P $B" >> "$OUTPUT/failures.log"
 done
done
