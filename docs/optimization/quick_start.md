# 快速使用：当前最佳快速策略

本页说明如何直接运行三项任务已接受的快速策略。三个策略都来自[少步采样优化](04_final_conclusion.md)的独立验证（封存种子 13200000–13200049），配置冻结在 [`reproductions/configs/fast_diffusion/`](../../reproductions/configs/fast_diffusion/)，权重与数据哈希来自验证过的回执。所有命令在仓库根目录运行，使用 `cps-sdp` 环境。

## 统一入口

```powershell
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.evaluate --task pusht --policy fast_dp
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.evaluate --task transport --policy dp100
```

| 参数 | 取值 | 说明 |
| --- | --- | --- |
| `--task` | `pusht` `blockpush` `transport`（可多个，或 `all`） | 任务 |
| `--policy` | `fast_dp` `dp100` `new12`（可多个，或 `all`） | `fast_dp` 读任务配置；`dp100` 为 DP-100/C8 严格基线；`new12` 为复用控制器 |
| `--episodes` / `--seed-start` | 默认 50 / 13200000 | 默认组合直接复现已接受基线的场景 |
| `--timing` | 开关 | 10 场景 batch10 整组墙钟 + 同步模型轨迹（`batch10.json`、`model_trace.json`） |
| `--video-seed N` | Push-T 专用 | 录制单个场景的 MP4 与逐步记录 |
| `--tag` | 默认时间戳 | 输出目录标签，重复标签会被拒绝，避免覆盖 |

输出目录 `runs/optimization/evaluate/<tag>/<task>_<policy>/` 自带任务、策略和运行标签；每个运行同时写 `<task>_<policy>.launch.json` 与 `.log`。批量评估、计时与视频都用同一入口：

```powershell
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.evaluate --task all --policy all --tag course_demo_01
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.evaluate --task pusht --policy fast_dp --timing
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.evaluate --task pusht --policy fast_dp --video-seed 13200001
```

第三行的场景 13200001 在独立验证中为 A3 成功场景，适合录制成功演示。入口不修改任何冻结的评估源码；它复用与优化闭环相同的校验逻辑，权重或数据与回执不一致会直接拒绝运行。

## 当前快速配置

| 任务 | 配置 | 去噪次数 | 动作块 | 定位 |
| --- | --- | ---: | ---: | --- |
| Push-T | `A3` | 20 | 8 | 兼顾成功率与速度 |
| BlockPush | `A7` | 10 | 4 | 当前成功数最高的快速配置 |
| Transport | `A3` | 20 | 8 | 成功数与执行效率较好的配置 |
| Lift | `A4` | 10 | 8 | 独立组 50/50 与 DP-100 相同且更快 |
| Can | `A4` | 10 | 8 | 独立组超过 DP-100（49 vs 48） |
| Square | `A4` | 10 | 8 | 独立组与 DP-100 相同且更快 |
| ToolHang | `A3` | 20 | 8 | 独立组与 DP-100 打平（26=26） |

选择过程与逐任务理由见 [七任务扩展](07_seven_task_extension.md)。

## 当前基线总表

独立验证（每任务 50 个封存场景，前三任务种子 13200000–13200049、后四任务 13300000–13300049）+ 计时（10 场景 batch10 与同步模型轨迹）的已接受数字，来自 [`current_baseline.csv`](../../reports/optimization/current_baseline.csv)，由 [`baseline.py`](../../reproductions/optimization/baseline.py) 从实际运行产物复算。

| 任务 | 策略 | 成功/50 | batch10 秒 | 模型 ms/控制步 |
| --- | --- | ---: | ---: | ---: |
| Push-T | dp100 / new12 / fast_dp | 31 / 22 / 29 | 19.9 / 14.2 / 4.8 | 60.98 / 45.49 / 12.20 |
| BlockPush | dp100 / new12 / fast_dp | 6 / 4 / 13 | 35.7 / 30.0 / 17.2 | 61.03 / 45.66 / 12.17 |
| Transport | dp100 / new12 / fast_dp | 44 / 41 / 43 | 208.1 / 209.2 / 180.0 | 60.88 / 45.35 / 12.13 |
| Lift | dp100 / new12 / fast_dp | 50 / 49 / 50 | 59.6 / 53.6 / 35.7 | 60.09 / 47.82 / 6.02 |
| Can | dp100 / new12 / fast_dp | 48 / 49 / 49 | 64.7 / 56.0 / 41.8 | 60.89 / 44.14 / 6.10 |
| Square | dp100 / new12 / fast_dp | 49 / 48 / 49 | 69.5 / 62.5 / 46.3 | 60.34 / 44.87 / 6.02 |
| ToolHang | dp100 / new12 / fast_dp | 26 / 29 / 26 | 132.3 / 115.5 / 95.9 | 60.32 / 44.77 / 12.03 |

七个快速策略相对 DP-100 的成功率点估计差在 −4 到 +14 个百分点之间，Wilson 区间全部重叠；每控制步模型时间降到 A0 的 10%–20%。Transport 与 ToolHang 的整批省时较小（−13.5%、−27.5%）是因为墙钟以 700 步物理仿真为主，分析见 [Transport 运行时间拆分](06_runtime_profile.md)。

## 扩展与边界

- Transport 与 ToolHang 的可选多进程环境步进采用独立入口，命令与同协议对照见 [并行仿真实验](09_parallel_runtime.md)。输出保存在 `runs/parallel_runtime/`，现有七任务总表继续保留原协议数字。

- 扩展新任务的流程：先按 [十场景筛选 → 50 场景开发组 → 冻结 → 独立验证](05_host_runbook.md) 的既有闭环完成，再把选择写进 `make_fast_configs.py` 的 `CHOICES` 并重新生成配置；`baseline.py` 自动纳入新任务。
- 本页覆盖七项已验证任务，每任务单组公开权重、50 个封存场景。`fast_dp` 的配置按任务读取，不要跨任务套用。
