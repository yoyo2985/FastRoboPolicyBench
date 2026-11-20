# 方法对照进度

| 任务 | DP-100 | 原始 RTI | 旧10 | 最终新12 |
| --- | ---: | ---: | ---: | ---: |
| Push-T | 30/50 | 10/50 | 30/50 | 35/50 |
| BlockPush | 9/50 | 7/50 | 7/50 | 15/50 |
| Lift | 50/50 | 50/50 | 50/50 | 50/50 |
| Can | 49/50 | 49/50 | 49/50 | 49/50 |
| Square | 46/50 | 43/50 | 46/50 | 47/50 |
| ToolHang | 32/50 | 21/50 | 34/50 | 32/50 |
| Transport | 46/50 | 31/50 | 45/50 | 43/50 |

以上为历史 state 开发验证，来自 `records/final-results.json`。同任务使用一组 train0 权重与同 50 个初始场景（13000000–13000049）。历史 batch10 整批仿真时间与 batch1 模型推理延迟在 `timing.csv` 按不同列保存。

本机复跑的 BC-RNN、ACT、SDP 与旧方法进度见 [本机配对矩阵](current_matrix.md)。训练完成状态和权重选择见 [实验记录](../docs/03_results.md)。`episode_details.csv` 逐场景保存源运行和开发/独立标签，`paired_flips.csv` 只计同任务、同种子、同一 rollout batch 的本机实验。
