#!/usr/bin/env bash
set -euo pipefail
cd /home/zyzhong/storage2/projects/FastRoboPolicyBench_20261123
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.:third_party/rti-locked
PY=/home/zyzhong/storage2/frpb_mip_env_20261126/bin/python
CKPT=checkpoints/cps_repro/pusht-train0-ema.ckpt
for N in 6 10 20; do
 "$PY" -u -m reproductions.phase2_optimization.evaluate --scheduler ddim --nfe "$N" --seed-start 28112810 --checkpoint "$CKPT" --output "runs/phase2_optimization/extension_20261128a/ddim_$N"
done
for N in 6 10 20; do
 "$PY" -u -m reproductions.phase2_optimization.evaluate --scheduler dpmpp_clip --nfe "$N" --checkpoint "$CKPT" --output "runs/phase2_optimization/extension_20261128a/dpmpp_clip_$N"
done
