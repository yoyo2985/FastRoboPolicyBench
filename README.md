# FastRoboPolicyBench

面向七个低维状态机器人仿真任务的策略复现与推理加速工程。Fast DP 使用少步 DDIM 生成动作计划，并按任务配置执行 4 或 8 步。仓库也保留 DP-100、原始 RTI、12 步计划复用控制器，以及锁定版本的 robomimic BC-RNN、LeRobot ACT 和 Streaming Diffusion Policy 的对照结果。原始实现见 [RTI-DP](https://github.com/RTI-DP/rti-dp) 与 [Diffusion Policy](https://github.com/real-stanford/diffusion_policy)。

## 七任务独立验证

每项任务使用一组公开权重，在 50 个封存场景上配对比较 Fast DP 与 DP-100。Push-T、BlockPush、Transport 使用种子 13200000–13200049，其余四项使用 13300000–13300049。

| 任务 | Fast DP 去噪次数 | 每轮执行步数 | Fast DP 成功数 | DP-100 成功数 |
| --- | ---: | ---: | ---: | ---: |
| Push-T | 20 | 8 | 29/50 | 31/50 |
| BlockPush | 10 | 4 | 13/50 | 6/50 |
| Transport | 20 | 8 | 43/50 | 44/50 |
| Lift | 10 | 8 | 50/50 | 50/50 |
| Can | 10 | 8 | 49/50 | 48/50 |
| Square | 10 | 8 | 49/50 | 49/50 |
| ToolHang | 20 | 8 | 26/50 | 26/50 |

七项均达到预先设定的质量判据（相对 DP-100 的成功率差值至少为 −5 个百分点，且 Wilson 置信区间重叠）。同步计时中，每控制步分摊的模型耗时降低约 80%–90%。原 batch10 整组墙钟省时达到 30% 的有五项，Transport 和 ToolHang 分别省时 13.5% 和 27.5%。[结果明细](reports/optimization/current_baseline.csv)

可选多进程仿真另用 10 个场景、700 控制步测量整组墙钟，环境创建时间单列。ToolHang 的 4 进程 Fast DP 相对同为 4 进程的 DP-100 省时 56.5%。Transport 在 4 进程首轮耗时增加 35.8%，反序复测省时 32.0%。并行运行的状态、动作及奖励记录均与各自的串行版本一致。[并行测量协议与完整结果](docs/optimization/09_parallel_runtime.md)

## 从这里开始

**查看结果**

- [全阶段实验汇报 PPT（75 页）](docs/presentations/CPS_DP12_to_FastDP_full_report_20261122.pptx)：覆盖 DP12、旧/新12、BC-RNN/ACT/SDP、七任务 DDIM 及并行仿真实验；中文宋体，英文和数字 Times New Roman，包含量化结果、配置、计时口径与来源索引。
- [课程报告](docs/05_course_report.md) 汇总七任务的 2,100 个正式对照回合及 45 组计时。
- [结果与计时矩阵](reports/current_matrix.md) 提供各任务成功数、首轮与稳态调用次数，以及两种计时口径。
- [少步采样优化结论](docs/optimization/04_final_conclusion.md) 与[七任务扩展](docs/optimization/07_seven_task_extension.md)：开发筛选、封存种子独立验证、计时与三项目标核对；已接受基线见 [`current_baseline.csv`](reports/optimization/current_baseline.csv)，汇总图见 [`figures/`](reports/optimization/figures/)。
- [演示视频索引](docs/optimization/video_index.md)：成功、配对翻转、失败三类视频及 batch1/batch10 分歧记录。

**运行快速策略**

- [快速使用说明](docs/optimization/quick_start.md)：统一入口 `--policy fast_dp / dp100 / new12`，见下方[命令示例](#运行当前最佳快速配置)。
- [可选并行仿真](docs/optimization/09_parallel_runtime.md)：Transport 与 ToolHang 的独立 CPU 多进程性能实验入口，包含同协议 DP-100 对照。

**理解项目**

- [项目说明](docs/optimization/08_project_guide.md)：观察/动作/动作块、扩散去噪、DDIM 复用与加速的机制解释。
- [环境配置与复跑命令](docs/04_reproduce_commands.md)、[复现协议](docs/01_reproduction_protocol.md)、[数据来源](docs/02_dataset_provenance.md) 和[实验记录](docs/03_results.md)。

## 目录结构

| 路径 | 内容 |
| --- | --- |
| [`reproductions/`](reproductions/) | 方法适配器、训练、评估、配置、测试和报表生成工具 |
| [`docs/`](docs/) | 本轮工程审计、复现协议、实验记录和课程报告 |
| [`docs/handoff/`](docs/handoff/) | 交接时期的 WSL 运行说明和原始归档索引 |
| [`reports/`](reports/) | 可直接查看的 [指标](reports/metrics.csv)、[逐回合结果](reports/episode_details.csv)、[计时](reports/timing.csv) 和[配对变化](reports/method_comparison.md) |
| [`records/`](records/) | 交接实验协议、公开权重索引与历史结果 |
| [`scripts/archive/`](scripts/archive/) | 交接包的 25 个原始 Python 脚本，保留原始字节与历史路径 |
| [`tools/`](tools/) | 交接归档解包、校验和原运行环境检查工具 |

## 运行当前最佳快速配置

七项任务已接受的少步 DDIM 快速策略提供统一入口（[快速使用说明](docs/optimization/quick_start.md)，扩展结果见[七任务扩展](docs/optimization/07_seven_task_extension.md)）：

```powershell
.venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.evaluate --task pusht --policy fast_dp
.venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.evaluate --task transport --policy dp100
.venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.evaluate --task pusht --policy fast_dp --timing
```

`--policy` 支持 `fast_dp`、`dp100` 和 `new12`。DP-100 每次完整规划执行 100 次去噪，每轮执行 8 个动作。新 12 步控制器每 12 个控制步完整刷新一次计划，每轮执行 2 个动作，并在中间轮次用新观察修正缓存计划。统一入口支持批量评估、计时和 Push-T 单场景视频录制（`--video-seed`）。[Fast DP 任务配置](reproductions/configs/fast_diffusion/) · [视频与正式评估的批次差异](docs/optimization/video_index.md)

## 本地资源

`local/archives/` 保存交接资料，`datasets/` 保存示范数据，`checkpoints/` 保存公开权重，`runs/cps_repro/` 保存训练权重、日志、逐决策轨迹和视频。`.venv/` 与 `third_party/` 存放本地隔离环境和锁定的上游依赖。这些目录由 `.gitignore` 管理。GitHub 上的 CSV 已包含复现结果，`source_file` 列给出对应的本地原始记录路径。

如需恢复交接资料，可在仓库根目录运行以下命令，传入原始资料包与视频包，然后参考[交接资源索引](docs/handoff/resources.md)。

```powershell
python tools/inspect_handoff.py unpack "..\RTI原论文Chunking与新旧12步探索_完整资料包.zip" "..\PPT用视频与封面.zip"
```
