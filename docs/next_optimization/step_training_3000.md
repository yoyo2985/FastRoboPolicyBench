# 3000步续训 — VERIFIED（非精确恢复）

按用户批准，恢复1080模型和AdamW，保留128维/2块/history16、相同数据划分和正常器、Masked MSE。旧scheduler在1080步lr=0，另行冻结新阶段100步warmup至1e-4，再cosine至3000。没有恢复旧RNG/采样器状态，二者重新seed42；不是完全等价断点恢复。

新增1920更新、81.875秒；3000步验证MSE0.026093，验证最优在2880步为0.025982。峰值分配显存96653824字节。2000/3000定点及best分别保存于服务器runs/next_optimization/step_resume_3000_20261123a；训练metadata、loss和源码哈希已归档。

新checkpoint保存optimizer/scheduler/actual_steps/torch RNG，但没有完整数据迭代位置，后续仍不能声称精确恢复。

## 可复现命令（服务器项目根目录，新输出名）

```bash
CUDA_VISIBLE_DEVICES=2 ~/storage2/frpb_py312_env_20261123/bin/python -m reproductions.train.train_step_predictor --archive datasets/cps_repro/pusht-official.zip --teacher checkpoints/cps_repro/pusht-train0-ema.ckpt --upstream ~/storage2/projects/step_official_20261123 --output runs/next_optimization/NEW_RESUME_TAG --device cuda --epochs 20 --batch-size 64 --model-width 128 --blocks 2 --history 16 --warmup-steps 100 --resume runs/next_optimization/step_pilot_A_20261123a/best.pt --target-updates 3000
```

轨迹审计：`python -m reproductions.optimization.audit_step_rollout --help`。实际使用batch2、seed13000000，开关审计记录在对应summary.json；新开发比较使用seed13600000/batch10。离线诊断：`python -m reproductions.optimization.diagnose_step_noise --help`。所有新产物必须换唯一输出目录。
