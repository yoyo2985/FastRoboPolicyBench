#!/usr/bin/env bash
set -euo pipefail
base="$HOME/storage2"
project="$base/projects/FastRoboPolicyBench_20261123"
exec >"$base/step_pilot_A_20261123.log" 2>&1
cd "$project"
while [[ $(stat -c%s checkpoints/cps_repro/pusht-train0-ema.ckpt 2>/dev/null || true) != 261056187 || $(stat -c%s datasets/cps_repro/pusht-official.zip 2>/dev/null || true) != 30988725 ]]; do sleep 10; done
echo '8a8d19eda1185340d6f7983ff02eaba6e45a38222f82a34d53f0ab0e584459e2  checkpoints/cps_repro/pusht-train0-ema.ckpt' | sha256sum -c -
echo '63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9  datasets/cps_repro/pusht-official.zip' | sha256sum -c -
while pgrep -u "$(id -u)" -f '^/home/zyzhong/storage2/frpb_bootstrap_tools_20261123/bin/uv pip install --python /home/zyzhong/storage2/frpb_py312_env_20261123/bin/python --index-url https://mirrors.aliyun.com/pypi/simple zarr' >/dev/null; do sleep 10; done
sha256sum checkpoints/cps_repro/pusht-train0-ema.ckpt datasets/cps_repro/pusht-official.zip
used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)
if (( used > 100 )); then echo "BLOCKED GPU1 occupied"; exit 2; fi
CUDA_VISIBLE_DEVICES=1 "$base/frpb_py312_env_20261123/bin/python" -m reproductions.train.train_step_predictor \
 --archive datasets/cps_repro/pusht-official.zip --teacher checkpoints/cps_repro/pusht-train0-ema.ckpt \
 --upstream "$base/projects/step_official_20261123" --output runs/next_optimization/step_pilot_A_20261123a \
 --device cuda --epochs 3 --batch-size 64 --model-width 128 --blocks 2 --history 16 --warmup-steps 500
