#!/usr/bin/env bash
set -euo pipefail
base="$HOME/storage2"
uv="$base/frpb_bootstrap_tools_20261123/bin/uv"
py="$base/frpb_py312_env_20261123/bin/python"
exec >"$base/gpu312_preflight_20261123.log" 2>&1
echo "WAITING_FOR_TORCH312 $(date -Is)"
while pgrep -u "$(id -u)" -f '^/home/zyzhong/storage2/frpb_bootstrap_tools_20261123/bin/uv pip install --python /home/zyzhong/storage2/frpb_py312_env_20261123/bin/python --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1' >/dev/null; do
    sleep 10
done
"$py" -c 'import torch; print(torch.__version__)'
"$uv" pip install --python "$py" --index-url https://mirrors.aliyun.com/pypi/simple torch-ema==0.3 numpy==1.26.4
used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)
if (( used > 100 )); then
    echo "BLOCKED GPU1 now occupied: $used MiB"
    exit 2
fi
cd "$base/projects/FastRoboPolicyBench_20261123"
CUDA_VISIBLE_DEVICES=1 "$py" -m reproductions.optimization.step_smoke \
    --upstream "$base/projects/step_official_20261123" --device cuda \
    --output runs/next_optimization/step_smoke_gnode1_py312_20261123a
echo "VERIFIED $(date -Is)"
