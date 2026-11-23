#!/usr/bin/env bash
set -euo pipefail
base="$HOME/storage2"
project="$base/projects/FastRoboPolicyBench_20261123"
exec >"$base/step_pilot_A_20261123.log" 2>&1
cd "$project"
while [[ ! -f checkpoints/cps_repro/pusht-train0-ema.ckpt || ! -f datasets/cps_repro/pusht-official.zip ]]; do sleep 10; done
while pgrep -u "$(id -u)" -f '^/home/zyzhong/storage2/frpb_bootstrap_tools_20261123/bin/uv pip install --python /home/zyzhong/storage2/frpb_py312_env_20261123/bin/python --index-url https://mirrors.aliyun.com/pypi/simple zarr' >/dev/null; do sleep 10; done
sha256sum checkpoints/cps_repro/pusht-train0-ema.ckpt datasets/cps_repro/pusht-official.zip
used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)
if (( used > 100 )); then echo "BLOCKED GPU1 occupied"; exit 2; fi
CUDA_VISIBLE_DEVICES=1 "$base/frpb_py312_env_20261123/bin/python" -m reproductions.train.train_step_predictor \
 --archive datasets/cps_repro/pusht-official.zip --teacher checkpoints/cps_repro/pusht-train0-ema.ckpt \
 --upstream "$base/projects/step_official_20261123" --output runs/next_optimization/step_pilot_A_20261123a \
 --device cuda --epochs 3 --batch-size 64 --model-width 128 --blocks 2 --history 16 --warmup-steps 500
