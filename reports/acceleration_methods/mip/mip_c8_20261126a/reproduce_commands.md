# MIP / Push-T / 3090：已执行命令

以下在实验室工程根目录执行。独立环境 `~/storage2/frpb_mip_env_20261126` 通过只读 .pth 复用原 Python3.12 环境依赖，额外依赖为 loguru0.7.3、torchvision0.20.1+cu121、imageio-ffmpeg0.6.0。实际依赖清单另存 environment_freeze.txt。

作者仓库：simchowitzlabpublic/much-ado-about-noising，固定 commit 9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4。正常器及示范哈希见 manifest。**复跑请改用新的输出名称，不要覆盖本轮目录。**

```bash
cd ~/storage2/projects/FastRoboPolicyBench_20261123
OMP_NUM_THREADS=2 MIP_UPSTREAM=third_party/mip_20261126 ~/storage2/frpb_mip_env_20261126/bin/python -m unittest reproductions.tests.test_mip -v

CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 ~/storage2/frpb_mip_env_20261126/bin/python -u -m reproductions.train.train_mip --upstream third_party/mip_20261126 --archive datasets/cps_repro/pusht-official.zip --teacher checkpoints/cps_repro/pusht-train0-ema.ckpt --output runs/acceleration_methods/mip/mip_c8_20261126a --stop-after 100 --max-seconds 3600

CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 ~/storage2/frpb_mip_env_20261126/bin/python -u -m reproductions.train.train_mip --upstream third_party/mip_20261126 --archive datasets/cps_repro/pusht-official.zip --teacher checkpoints/cps_repro/pusht-train0-ema.ckpt --output runs/acceleration_methods/mip/mip_c8_20261126a --resume runs/acceleration_methods/mip/mip_c8_20261126a/phase_end_100.pt --stop-after 3000 --max-seconds 3600

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=third_party/rti-locked ~/storage2/frpb_mip_env_20261126/bin/python -u -m reproductions.acceleration_methods.evaluate_mip --upstream third_party/mip_20261126 --checkpoint runs/acceleration_methods/mip/mip_c8_20261126a/best.pt --output runs/acceleration_methods/mip/mip_c8_20261126a_best_eval_b --media

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=third_party/rti-locked ~/storage2/frpb_mip_env_20261126/bin/python -u -m reproductions.acceleration_methods.evaluate_mip --upstream third_party/mip_20261126 --checkpoint runs/acceleration_methods/mip/mip_c8_20261126a/best.pt --output runs/acceleration_methods/mip/mip_c2_frozen_20261126a --chunk 2

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=third_party/rti-locked ~/storage2/frpb_py312_env_20261123/bin/python -u -m reproductions.evaluation.pusht --method ddim --ddim-steps 20 --action-chunk 8 --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --output runs/acceleration_methods/mip/fast20_c8_reference_20261126a --episodes 10 --seed-start 13600000 --rollout-batch 10

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=third_party/rti-locked ~/storage2/frpb_py312_env_20261123/bin/python -u -m reproductions.evaluation.pusht --method ddim --ddim-steps 2 --action-chunk 8 --checkpoint checkpoints/cps_repro/pusht-train0-ema.ckpt --output runs/acceleration_methods/mip/ddim2_c8_reference_20261126a --episodes 10 --seed-start 13600000 --rollout-batch 10
```

原评估缺少PYTHONPATH的失败输出、首次FFmpeg失败、字节级奖励审计失败均保留；没有修改原始冻结入口。新的数值审计仅允许奖励/得分1e-12绝对浮点误差，状态/动作/终止和成功判定仍必须一致。

本地数据下载后汇总：

```powershell
.venv/cps-bc-rnn/Scripts/python.exe -m unittest reproductions.tests.test_mip reproductions.tests.test_mip_media -v
.venv/cps-bc-rnn/Scripts/python.exe -m reproductions.acceleration_methods.report_mip --run runs/acceleration_methods/mip/mip_c8_20261126a --evaluation runs/acceleration_methods/mip/mip_c8_20261126a_best_eval_b --reference runs/acceleration_methods/mip/fast20_c8_reference_20261126a --output reports/acceleration_methods/mip/mip_c8_20261126a
```

这是3000步适配短训的可复现路径，不是论文完整预算。正式独立场景尚未运行。checkpoint含完整训练状态，只应加载本项目校验过的可信文件。