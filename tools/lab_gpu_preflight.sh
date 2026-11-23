#!/usr/bin/env bash
# Resume-safe, personal-directory GPU preflight; no training or shared writes.
set -euo pipefail
base="$HOME/storage2"
envdir="$base/frpb_env_20261123"
project="$base/projects/FastRoboPolicyBench_20261123"
exec >"$base/gpu_preflight_20261123.log" 2>&1
echo "WAITING_FOR_TORCH $(date -Is)"
while pgrep -u "$(id -u)" -f '^/home/zyzhong/storage2/frpb_env_20261123/bin/python -m pip install --no-cache-dir torch==2.5.1' >/dev/null; do
    sleep 10
done
"$envdir/bin/python" -c 'import torch; print(torch.__version__)'
"$envdir/bin/python" -m pip install --no-deps --index-url https://mirrors.aliyun.com/pypi/simple torch-ema==0.3
used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)
if (( used > 100 )); then
    echo "BLOCKED GPU1 now occupied: $used MiB"
    exit 2
fi
cd "$project"
CUDA_VISIBLE_DEVICES=1 "$envdir/bin/python" -c 'import torch; x=torch.ones((32,32),device="cuda"); print("GPU",torch.cuda.get_device_name(0),"MATMUL",(x@x)[0,0].item()); assert (x@x)[0,0].item()==32'
CUDA_VISIBLE_DEVICES=1 "$envdir/bin/python" -m reproductions.optimization.step_smoke \
    --upstream "$base/projects/step_official_20261123" --device cuda \
    --output runs/next_optimization/step_smoke_gnode1_20261123a
echo "VERIFIED $(date -Is)"
