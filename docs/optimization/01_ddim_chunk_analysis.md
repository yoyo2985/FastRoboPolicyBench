# DDIM 与动作执行长度

## 开发筛选

**PARTIAL**。先在 Push-T 验证 A0–A7 和新12参考 B0。以下是 13000000–13000009、batch10、推理种子 42 的完整闭环结果。表中秒数取同一批筛选的端到端仿真墙钟，专门的模型与仿真计时另见最终记录。

| 配置 | 调度与动作块 | 成功/10 | 任务均分 | 仿真秒 |
| --- | --- | ---: | ---: | ---: |
| A0 | DDPM-100/C8 | 4 | 0.9881 | 20.46 |
| A1 | DDIM-100/C8 | 6 | 0.8936 | 20.27 |
| A2 | DDIM-50/C8 | 7 | 0.9927 | 10.58 |
| A3 | DDIM-20/C8 | 4 | 0.9869 | 5.33 |
| A4 | DDIM-10/C8 | 5 | 0.7563 | 3.53 |
| A5 | DDIM-20/C4 | 4 | 0.8886 | 9.06 |
| A6 | DDIM-20/C2 | 3 | 0.8975 | 16.41 |
| A7 | DDIM-10/C4 | 6 | 0.8289 | 4.90 |
| B0 | 新12/C2 | 6 | 0.9743 | 15.34 |

DDIM-20/C8 与 A0 各成功 4 次，三个种子从失败变成功、三个从成功变失败。同样 20 次去噪，C 从 8 降至 4 或 2 后，反馈更频繁，实际仿真时间从 5.33 秒升至 9.06 或 16.41 秒，成功数为 4、4、3。固定输入的动作切片起点始终为 `n_obs_steps-1=1`。十场景结果进入筛选，候选为 A2、A3 和更短动作块的 A7。 [逐场景翻转](../../reports/optimization/paired_flips.csv)

## 复跑入口

```powershell
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.run --phase screen --tasks pusht --configs A0 A1 A2 A3 A4 A5 A6 A7 B0 --tag new_push_screen
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.run --phase dev50 --tasks pusht --configs A0 B0 A2 A3 A7 --tag new_push_dev50
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.report
```

每个新标签写入 `runs/optimization/<tag>/`，包含原始 `episodes.json`、`calls.csv`，以及运行命令、参数、资产哈希与日志。先跑功能检查，随后十场景筛选与五十场景开发比较。锁定最终配置后使用 13200000–13200049 进行正式验证。 [实验矩阵](../../reports/optimization/experiment_matrix.csv) · [实际质量汇总](../../reports/optimization/quality_results.csv)
