# 3000步续训 — VERIFIED（非精确恢复）

按用户批准，恢复1080模型和AdamW，保留128维/2块/history16、相同数据划分和正常器、Masked MSE。旧scheduler在1080步lr=0，另行冻结新阶段100步warmup至1e-4，再cosine至3000。没有恢复旧RNG/采样器状态，二者重新seed42；不是完全等价断点恢复。

新增1920更新、81.875秒；3000步验证MSE0.026093，验证最优在2880步为0.025982。峰值分配显存96653824字节。2000/3000定点及best分别保存于服务器runs/next_optimization/step_resume_3000_20261123a；训练metadata、loss和源码哈希已归档。

新checkpoint保存optimizer/scheduler/actual_steps/torch RNG，但没有完整数据迭代位置，后续仍不能声称精确恢复。
