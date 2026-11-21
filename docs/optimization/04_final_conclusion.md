# 少步采样性能优化

工作分支为 `opt/few-step-dp`，基线提交为 `b6ce122`。本轮复用七任务经 SHA-256 核对的原始数据与 DP EMA，闭环优化实验覆盖 Push-T、BlockPush、Transport。推理仍使用原模型结构和绝对动作接口。

| 阶段 | 状态 | 实际证据 |
| --- | --- | --- |
| 采样审计和功能验收 | VERIFIED | 七份 EMA 和七份数据的哈希匹配；官方 DDIM 的实测 NFE、动作下标、重放和 CUDA Graph 验证通过 |
| 三项任务的十场景筛选 | VERIFIED | 27 组，共 270 回合；含 A0、A1–A7 和新12 |
| Push-T 与 BlockPush 的完整开发组 | VERIFIED | 9 组，各 50 回合；两个任务均已锁定正式配置 |
| Transport 的完整开发组 | PARTIAL | 运行标签 `dev50_20261121a`，GPU 串行测试 |
| Push-T 早期触发信号 | VERIFIED | 50 回合配对重放，两个信号均未通过验证门槛 |
| 在线自适应预算 | NOT_STARTED | 开发复核缺乏一致的判别方向 |
| 正式独立验证与计时 | NOT_STARTED | 封存种子 13200000–13200049，开发筛选结束后逐任务运行 |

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
