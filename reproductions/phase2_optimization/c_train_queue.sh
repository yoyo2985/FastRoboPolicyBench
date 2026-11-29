#!/usr/bin/env bash
set -euo pipefail
: "${PY:?}" "${OUTPUT:?}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONPATH=.:third_party/rti-locked
"$PY" -u -m reproductions.phase2_optimization.c_train_queue --output "$OUTPUT" --training-budget-seconds 10800
