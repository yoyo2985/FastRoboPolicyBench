#!/usr/bin/env bash
set -euo pipefail
cd /home/zyzhong/storage2/projects/FastRoboPolicyBench_20261123
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.:third_party/rti-locked
PY=/home/zyzhong/storage2/frpb_mip_env_20261126/bin/python
for S in 28112800 28112810; do
 for N in 6 10 20; do
 "$PY" -u -m reproductions.phase2_optimization.evaluate --scheduler ddim --nfe "$N" --inference-seed 123 --seed-start "$S" --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --output "runs/phase2_optimization/robustness_20261128a/ddim_${N}_${S}"
 done
done
