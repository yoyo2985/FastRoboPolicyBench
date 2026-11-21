# 少步采样性能优化

工作分支为 `opt/few-step-dp`，基线提交为 `b6ce122`。本轮复用七任务经 SHA-256 核对的原始数据与 DP EMA，闭环优化实验覆盖 Push-T、BlockPush、Transport。推理仍使用原模型结构和绝对动作接口。

| 阶段 | 状态 | 实际证据 |
| --- | --- | --- |
| 采样审计和功能验收 | VERIFIED | 七份 EMA 和七份数据的哈希匹配；官方 DDIM 的实测 NFE、动作下标、重放和 CUDA Graph 验证通过 |
| 三项任务的十场景筛选 | VERIFIED | 27 组，共 270 回合；含 A0、A1–A7 和新12 |
| Push-T 与 BlockPush 的完整开发组 | VERIFIED | 9 组，各 50 回合；两个任务均已锁定正式配置 |
| Transport 的完整开发组 | PARTIAL | 旧标签 `dev50_20261121a` 的 A0 完成 34/50 个场景后中断，A3、A5、B0 未开始；改用新标签重跑，见[主机执行手册](05_host_runbook.md) |
| Push-T 早期触发信号 | VERIFIED | 50 回合配对重放，两个信号均未通过验证门槛 |
| 在线自适应预算 | NOT_STARTED | 开发复核缺乏一致的判别方向 |
| 正式独立验证与计时 | NOT_STARTED | 封存种子 13200000–13200049；Push-T、BlockPush 已冻结候选，Transport 待开发组结束后冻结 |

本轮到此为止是**开发阶段结论**，不是独立验证结论。Transport 旧标签的 30 条已保存回合（26 次成功）只用于确认中断位置，不能与任何 50 场景结果并列，也不能据此锁定配置。

十场景筛选和完整开发组见 [DDIM 与动作块分析](01_ddim_chunk_analysis.md)。逐回合计分、模型调用次数及时间由 [复算入口](../../reproductions/optimization/report.py)从实际产物生成。所有基线比较都使用本轮同任务、同场景、同批量的运行。

## 已运行的开发命令

```powershell
$py = '.venv/cps-sdp/Scripts/python.exe'
& $py -m reproductions.optimization.run --phase screen --tasks pusht blockpush transport --configs A0 A1 A2 A3 A4 A5 A6 A7 B0 --tag new_dev_screen
& $py -m reproductions.optimization.run --phase dev50 --tasks pusht --configs A0 B0 A2 A3 A7 --tag new_dev50
& $py -m reproductions.optimization.run --phase dev50 --tasks blockpush --configs A0 B0 A4 A7 --tag new_dev50
& $py -m reproductions.optimization.run --phase dev50 --tasks transport --configs A0 B0 A3 A5 --tag new_dev50
& $py -m reproductions.optimization.report
```

实际筛选和完整开发标签为 `dev_screen_20261121a` 和 `dev50_20261121a`。上列命令使用新标签复跑。每项生成 `<phase>_<task>_<config>.launch.json` 与 `.log`，记录命令、权重和数据哈希、独立配置文件哈希及实际退出状态。基础依赖见 [Windows 复跑环境](../04_reproduce_commands.md)。

## 开发阶段能说到什么程度

Push-T 的 50 场景开发组中，DDIM-50/C8 成功 29/50、DDIM-20/C8 成功 28/50，DP-100 为 32/50；A2 与 A3 的整组墙钟分别为 52.24 秒和 24.67 秒，DP-100 为 100.37 秒。两个少步配置各少成功 3 个和 4 个场景（6 与 8 个百分点），超过预设的 5 个百分点优先线，因此只能作为速度—质量的权衡候选，不能表述为替代 DP-100。

BlockPush 的开发组方向相反：DDIM-10/C4 成功 14/50、新12 成功 13/50、DP-100 成功 6/50；A7 整组 84.46 秒，DP-100 179.38 秒。这是本轮唯一在开发组同时改善成功数和墙钟的方向，但样本仍是同一批 50 个开发场景，且 BlockPush 的 DP-100 本身成功率很低（12%），不能用它推断其他任务。

Transport 目前没有可报告的 50 场景结果。少步方案能否在第三个任务上成立，以及三种配置在封存种子上的表现，都要等[主机执行手册](05_host_runbook.md)中的独立验证完成后再写。在此之前，任何“少步扩散可全面替代 DP-100”或“Transport 也成立”的表述都缺乏证据。
