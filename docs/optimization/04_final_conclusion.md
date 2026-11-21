# 少步采样性能优化

工作分支为 `opt/few-step-dp`，基线提交为 `b6ce122`。本轮复用七任务经 SHA-256 核对的原始数据与 DP EMA，闭环优化实验覆盖 Push-T、BlockPush、Transport。推理仍使用原模型结构和绝对动作接口。

| 阶段 | 状态 | 实际证据 |
| --- | --- | --- |
| 采样审计和功能验收 | VERIFIED | 七份 EMA 和七份数据的哈希匹配；官方 DDIM 的实测 NFE、动作下标、重放和 CUDA Graph 验证通过 |
| 三项任务的十场景筛选 | VERIFIED | 27 组，共 270 回合；含 A0、A1–A7 和新12 |
| Push-T 与 BlockPush 的完整开发组 | VERIFIED | 9 组，各 50 回合；两个任务均已锁定正式配置 |
| Transport 的完整开发组 | VERIFIED | 新标签 `dev50_20261121b` 四个配置各 50 回合全部完成；旧标签中断记录已存档于 `runs/optimization_archive/` |
| Push-T 早期触发信号 | VERIFIED | 50 回合配对重放，两个信号均未通过验证门槛 |
| 在线自适应预算 | NOT_STARTED | 开发复核缺乏一致的判别方向 |
| 正式独立验证与计时 | VERIFIED | 种子 13200000–13200049 的 12 组独立验证全部完成；12 组计时（batch10 整组与同步模型轨迹）完成 |
| 七任务扩展（Lift、Can、Square、ToolHang） | VERIFIED | 四任务筛选、开发组、冻结（种子 13300000–13300049）、15 组独立验证与 12 组计时全部完成，见[七任务扩展](07_seven_task_extension.md) |

## 独立验证结论

三项任务使用各自开发后锁定的配置、种子 13200000–13200049，以及原始 EMA。正式结果与计时均已复算通过。下表对照最初优化要求中的三项目标，即成功率点估计下降至多 5 个百分点、每控制步模型时间下降至少 50%、batch10 整组时间下降至少 30%。

| 任务与配置 | 成功/50（A0） | 相对 A0 百分点 | 模型耗时减少 | batch10 耗时减少 | 三项目标的实测点估计 |
| --- | --- | ---: | ---: | ---: | --- |
| Push-T DDIM-20/C8 | 29（31） | −4 | 80.0% | 76.0% | 达到 |
| BlockPush DDIM-10/C4 | 13（6） | +14 | 80.1% | 52.0% | 达到 |
| BlockPush DDIM-10/C8 | 5（6） | −2 | 90.0% | 54.9% | 达到 |
| Transport DDIM-20/C8 | 43（44） | −2 | 80.1% | 13.5% | 整组省时未达 30% |
| Transport DDIM-20/C4 | 43（44） | −2 | 60.3% | 10.7% | 整组省时未达 30% |

点估计支持少步 DDIM 降低推理开销。每项只有 50 个场景和一份权重，Wilson 区间重叠无法证明质量等效或满足 5 个百分点的非劣界值。重新按 seed 配对、以回合为单位进行 100,000 次 bootstrap 后，Push-T A3 的成功率差异 95% 区间约为 [−22,+14] 个百分点，BlockPush A7 为 [0,+28]，Transport A3 为 [−12,+8]。这些是离散小样本的描述性区间，精确 McNemar 双侧 p 值分别为 0.832、0.118、1.000，均未校正多重比较。正式结果已经用于本轮解释，后续调参应另设测试场景。 [配对不确定性](../../reports/optimization/paired_uncertainty.csv)

BlockPush 的 A7 成功次数更高，A4 推理和整组时间更短，两者在当前成功数—耗时点估计中均属于 Pareto 前沿。Transport 的 A3 和 A5 同为 43/50，A3 实测更快。Push-T A2 为 24/50，相对 A0 下降 14 个百分点，未达到质量点估计目标。

新12在这三个独立组的成功数分别为 22、4、41，相对本轮 A0 少 9、2、3 回合。开发组对应为 34、13、44，两个场景群组存在可见波动。单个新场景群组提供了本轮独立证据，尚不足以量化跨权重或更广任务的泛化范围。

Transport 旧标签的 30 条已保存回合（26 次成功）保存在 `runs/optimization_archive/`，完整统计使用新标签的 50 场景记录。

## 完成后的证据复核

重新计算全部冻结源码和输入资产哈希，通过 69 组运行的检查。报表复算覆盖 1,645 个回合，其中正式独立评价仍为 12 组共 600 回合，计时为 12 组。后补三组单环境冒烟和三条演示轨迹只用于展示既有配置的运行行为。各方法保留原正式结果。

配对不确定性可通过 `python tools/summarize_paired_optimization.py` 从已有原始回合复算。图中已修复对数轴次刻度文字重叠，三面板对齐、PDF 文字尺寸与碰撞检查通过。 [质量—耗时图](../../reports/optimization/pareto_independent.png)

同场景 13200000 的 DP-100、DDIM-20/C8、新12各录制 300 个实际控制步，以 10 fps 原速合成。三者均失败，最大任务得分依次为 0.006787、0、0.000185。视频位于本地 `runs/optimization/video_review_20261121a/comparison_seed13200000.mp4`，检查点、场景和播放率相同。它采用 batch1，正式质量评估采用任务规定的 batch，视频分数单独记录。 [视频核验](../../reports/optimization/video_review.json)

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

实际筛选标签为 `dev_screen_20261121a`，Push-T、BlockPush 完整开发标签为 `dev50_20261121a`，Transport 为 `dev50_20261121b`。上列命令使用新标签复跑。每项生成 `<phase>_<task>_<config>.launch.json` 与 `.log`，记录命令、权重和数据哈希、独立配置文件哈希及实际退出状态。基础依赖见 [Windows 复跑环境](../04_reproduce_commands.md)。

## 开发阶段能说到什么程度

Push-T 的 50 场景开发组中，DDIM-50/C8 成功 29/50、DDIM-20/C8 成功 28/50，DP-100 为 32/50；A2 与 A3 的整组墙钟分别为 52.24 秒和 24.67 秒，DP-100 为 100.37 秒。两个少步配置各少成功 3 个和 4 个场景（6 与 8 个百分点），超过预设的 5 个百分点优先线，因此只能作为速度—质量的权衡候选，不能表述为替代 DP-100。

BlockPush 的开发组方向相反：DDIM-10/C4 成功 14/50、新12 成功 13/50、DP-100 成功 6/50；A7 整组 84.46 秒，DP-100 179.38 秒。这是本轮唯一在开发组同时改善成功数和墙钟的方向，但样本仍是同一批 50 个开发场景，且 BlockPush 的 DP-100 本身成功率很低（12%），不能用它推断其他任务。

