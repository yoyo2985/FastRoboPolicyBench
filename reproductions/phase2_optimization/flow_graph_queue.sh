#!/usr/bin/env bash
set -euo pipefail
: "${PY:?}"; : "${OUTPUT:?}"; : "${FLOW_CHECKPOINT:?}"
export PYTHONPATH=.:third_party/rti-locked CUDA_VISIBLE_DEVICES=0
# Verification replay is retained under media and excluded from episode accounting.
"$PY" -u -m reproductions.phase2_optimization.runner --policy flow --checkpoint "$FLOW_CHECKPOINT" --output runs/phase2_optimization/media/flow_graph_eager_reference_20261129a --nfe 10 --batch 10 --episodes 20 --seed-start 28112800 --record-trajectories
for V in graph graph_tf32; do
 ARGS=(--graph); if [ "$V" = graph_tf32 ]; then ARGS+=(--precision tf32); fi
 timeout 900 "$PY" -u -m reproductions.phase2_optimization.runner --policy flow --checkpoint "$FLOW_CHECKPOINT" --output "$OUTPUT/flow_${V}" --nfe 10 --batch 10 --episodes 20 --seed-start 28112800 --record-trajectories "${ARGS[@]}" || printf '%s\n' "CAPTURE_OR_PARITY_FAILED $V" >> "$OUTPUT/failures.log"
done
if [ -f "$OUTPUT/flow_graph/trajectories_by_seed.npz" ]; then
 "$PY" -m reproductions.phase2_optimization.compare_traces runs/phase2_optimization/media/flow_graph_eager_reference_20261129a/trajectories_by_seed.npz "$OUTPUT/flow_graph/trajectories_by_seed.npz" "$OUTPUT/full_trajectory_parity.json"
fi
# Low-latency early-exit mean is 7.723684 observed forwards; nearest fixed budget8.
"$PY" -u -m reproductions.phase2_optimization.runner --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --output runs/phase2_optimization/fairness_20261129a/B3_matched_nfe8_low_latency --nfe 8 --chunk 8 --episodes 40 --seed-start 28112800
