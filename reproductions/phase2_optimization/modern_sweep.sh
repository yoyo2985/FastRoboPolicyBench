#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
: "${PY:?}"; : "${OUTPUT:?}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONPATH=third_party/phase2_diffusers_024:.:third_party/rti-locked
mkdir -p "$OUTPUT"
"$PY" -c 'import json,diffusers,torch; print(json.dumps(dict(diffusers=diffusers.__version__,torch=torch.__version__,scheduler_scope="isolated modern scheduler dependency overlay")))' > "$OUTPUT/package_versions.json"
"$PY" -m reproductions.phase2_optimization.evaluate --scheduler ddim --parity --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --output "$OUTPUT/parity"
for S in 28112800 28112810; do
 "$PY" -u -m reproductions.phase2_optimization.evaluate --scheduler ddim --nfe 20 --seed-start "$S" --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --output "$OUTPUT/ddim_20_$S"
done
for M in unipc deis; do
 for N in 4 6 8 10 15 20; do
  for S in 28112800 28112810; do
   "$PY" -u -m reproductions.phase2_optimization.evaluate --scheduler "$M" --nfe "$N" --seed-start "$S" --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --output "$OUTPUT/${M}_${N}_${S}"
  done
 done
done
printf '%s\n' '{"status":"QUEUE_EXIT_ZERO_REQUIRES_SUMMARY_VERIFICATION","planned_new_episodes":260}' > "$OUTPUT/queue_done.json"
