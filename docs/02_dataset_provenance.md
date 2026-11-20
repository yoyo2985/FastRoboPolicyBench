# 数据来源与划分

Push-T 使用 Diffusion Policy 官方训练示范，原始文件 `datasets/cps_repro/pusht-official.zip`，SHA-256 `63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9`。读取包内 `pusht/pusht_cchi_v7_replay.zarr` 的三个低维数据字段和 `meta/episode_ends`。每个记录以原 Zarr 顺序的零基索引作为回合 ID，同时保留任务与来源。该归档没有逐步 reward 或 done，读取器保留缺失值，并用 episode_ends 划分窗口。训练未用图像或教师生成轨迹。 [官方训练数据](https://diffusion-policy.cs.columbia.edu/data/training/) · [官方转换逻辑](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/dataset/pusht_dataset.py)

| 子集 | 完整回合 | 控制帧 | 长度 10 的有效窗口 |
| --- | ---: | ---: | ---: |
| 训练 | 185 | 22,992 | 21,327 |
| 验证 | 21 | 2,658 | 2,469 |

先用 NumPy seed 42、不放回抽取约 10% 的完整回合用于验证，再按各回合连续切片。首回合有 161 个动作与 161 个状态，观察每行 20 维，动作为二维绝对位置，0–512 的环境范围内。训练回合拟合观察均值与标准差，以及动作逐维 min/max 并映射到 [−1,1]。验证沿用训练参数，模型出动作时先逆变换再按真实环境范围裁剪。首回合动作归一化往返最大绝对误差实测为 0。

逐回合 ID、完整参数和原文件路径见各训练运行的 `data.json`。七任务数据文件均已读取并做了一步仿真输入检查，训练不使用 DP 教师轨迹。完整哈希、逐维动作上下限、字段、首回合长度和初始观察误差见 `reports/dataset_inventory_20261120.json`。五个机械臂文件均按原发布 ZIP 的成员 CRC 校验，读取的是对应 `ph/low_dim_abs.hdf5`。

| 任务 | 回合 | 控制帧 | 状态/模型动作维度 |
| --- | ---: | ---: | --- |
| Push-T | 206 | 25,650 | 20 / 2 |
| BlockPush | 1,000 | 114,962 | 16 / 2 |
| Lift | 200 | 9,666 | 19 / 10 |
| Can | 200 | 23,207 | 23 / 10 |
| Square | 200 | 30,154 | 23 / 10 |
| ToolHang | 200 | 95,962 | 53 / 10 |
| Transport | 200 | 93,752 | 59 / 20 |

BlockPush 使用公开 `multimodal_push_seed_abs.zarr`；原仿真把绝对二维目标裁剪到其 workspace。机械臂数据包含原始奖励和 done，绝对位姿原始动作是每臂 3 维位置、3 维轴角、1 维夹爪，转换为 6D 旋转再训练。复跑把元信息中的 `control_delta` 切到 False，沿用历史 runner 的动作语义。夹爪位置和可逆转换由测试覆盖。
