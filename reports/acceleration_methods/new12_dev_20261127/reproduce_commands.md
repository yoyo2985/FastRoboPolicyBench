# 复现命令

GPU评估在实验室 `gnode1` 执行；项目副本为 `~/storage2/projects/FastRoboPolicyBench_20261123`，环境为 `~/storage2/frpb_mip_env_20261126/bin/python`。在项目目录中设置：

```bash
cd ~/storage2/projects/FastRoboPolicyBench_20261123
export PYTHONPATH="$PWD:$PWD/third_party/rti-locked"
PY=~/storage2/frpb_mip_env_20261126/bin/python
```

本轮四条评估（均用RTX3090、batch10、推理种子42、开发种子28112700–28112709）：

```bash
$PY -m reproductions.acceleration_methods.evaluate_roster --model dp --chunk 8 --seed-start 28112700 --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --upstream third_party/rti-locked --output ~/storage2/runs/acceleration_methods/new12_dev_20261127/dp100
$PY -m reproductions.acceleration_methods.evaluate_roster --model fast --nfe 20 --chunk 2 --seed-start 28112700 --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --upstream third_party/rti-locked --output ~/storage2/runs/acceleration_methods/new12_dev_20261127/fast20_c2
$PY -m reproductions.acceleration_methods.evaluate_roster --model fast --nfe 20 --chunk 8 --seed-start 28112700 --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --upstream third_party/rti-locked --output ~/storage2/runs/acceleration_methods/new12_dev_20261127/fast20_c8
$PY -m reproductions.acceleration_methods.evaluate_roster --model new12 --chunk 2 --seed-start 28112700 --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --upstream third_party/rti-locked --output ~/storage2/runs/acceleration_methods/new12_dev_20261127/new12
$PY -m reproductions.acceleration_methods.evaluate_roster --model new12 --chunk 2 --seed-start 28112700 --media --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --upstream third_party/rti-locked --output ~/storage2/runs/acceleration_methods/new12_dev_20261127/new12_media
```

本地汇总逐回合和调用统计：

```powershell
python -m reproductions.acceleration_methods.analyze_dev_pair
.venv/cps-bc-rnn/Scripts/python.exe -m reproductions.acceleration_methods.batch_probe_mpc_branches --seed-start 28112700 --episodes 10 --steps 60 --output reports/acceleration_methods/branch_restore_20261127/contact_replay_batch_28112700_09.json
.venv/cps-bc-rnn/Scripts/python.exe -m reproductions.acceleration_methods.replay_recorded_rollouts --trajectories runs/acceleration_methods/new12_dev_20261127/new12/statistics/trajectories.npz --seed-start 28112700 --episodes 10 --output reports/acceleration_methods/branch_restore_20261127/recorded_rollout_replay_new12_28112700_09.json
```

录像命令会先运行一次statistics，再运行media，并对完整batch10状态、动作、奖励和终止信号做行为一致性核验。不要把开发场景改作封存独立测试。
