#!/usr/bin/env bash
set -euo pipefail
: "${PY:?}"; : "${OUTPUT:?}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} PYTHONPATH=.:third_party/rti-locked
"$PY" -m reproductions.phase2_optimization.spacing_smoke
for E in legacy full; do
 for K in uniform quadratic cosine logsnr; do
  for N in 6 10; do
   for S in 28112800 28112810; do
    "$PY" -u -m reproductions.phase2_optimization.spacing_eval --spacing "$K" --endpoint "$E" --nfe "$N" --seed-start "$S" --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --output "$OUTPUT/${E}_${K}_${N}_${S}"
   done
  done
 done
done
