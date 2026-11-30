# FastRoboPolicyBench

面向七个低维状态机器人仿真任务的策略复现与推理加速工程。Fast DP 使用少步 DDIM 生成动作计划，并按任务配置执行 4 或 8 步。仓库也保留 DP-100、原始 RTI、12 步计划复用控制器，以及锁定版本的 robomimic BC-RNN、LeRobot ACT 和 Streaming Diffusion Policy 的对照结果。原始实现见 [RTI-DP](https://github.com/RTI-DP/rti-dp) 与 [Diffusion Policy](https://github.com/real-stanford/diffusion_policy)。

## 第二阶段最终验收（2026-11-30）

已完成5388个实际闭环回合，含1200个合法独立测试及100个保留的配对失败回合。10项训练共64000更新、1.307844训练循环GPU小时。Transport固定20→10步在50新场景成功42→44，配对区间[-4,+12]个百分点，通过预设非劣；P95降低约49%，墙钟减少7.46%。Push-T少步候选未通过质量非劣。结论限定本轮权重、种子和批量。

[最终报告](docs/phase2_optimization/FINAL_PHASE2_REPORT.md) · [全过程技术文档](docs/PROJECT_FULL_TECHNICAL_HISTORY_20261130.md) · [20类图](reports/phase2_optimization/figure_catalogue_FINAL_20261130.md) · [最终核验](reports/phase2_optimization/final_delivery_verification_20261130.json)

下方保留历史评估口径。

## 第二阶段早期进展（2026-11-29，历史记录）

RTX3090原始快照已核对217个完成运行、3748个新增完整闭环回合，包含真实训练、采样/自适应消融、GPU与异步对照。另有特权仿真分支和录像，单独记录，不计完整回合。跨任务及最终开发补充仍在串行执行，独立测试尚未开始，尚不更改默认策略。方法、失败与版本边界见[进度与来源](docs/phase2_optimization/04_progress_tracker.md)和[复现入口](docs/phase2_optimization/08_reproduction_and_artifacts.md)。

### 早期开发筛选记录（2026-11-28）

**DEVELOPMENT_ONLY：已在RTX3090完成260个新增闭环回合，尚无独立测试或新优势结论。** 包括20回合基线核验与240回合采样器开发实验。原始DPM-Solver++适配六种NFE均0/10；有界投影消融改善均分，但未达到同场景DDIM成功数。20个开发环境×2个推理种子汇总，DDIM6/10/20分别17/40、26/40、19/40；DDIM10相对20的环境聚类配对bootstrap差为+17.5个百分点、95%区间[0,+35]个百分点，仅为开发观察，仍需独立场景验证。当前默认配置不变。

[第二阶段进度](docs/phase2_optimization/04_progress_tracker.md) · [采样器实验与兼容性](docs/phase2_optimization/B1_high_order_solvers.md) · [原始结果](reports/phase2_optimization/)

## 最新多模型结果（2026-11-27）

**四种新模型已在实验室RTX3090完成真实训练、闭环评估并保存操作视频；尚未得到优于Fast DP的可靠质量—效率全面改进。** 本轮训练MIP、Flow Matching、PSD和Mean Flow，采用锁定作者框架的核心目标，部署时均不调用原DP教师；这些是新的动作生成机制，而非仅修改New12刷新周期。低维Flow Matching适配不等于完整复现点云版FlowPolicy。

先在10个已观察开发场景比较15种配置，随后冻结Flow权重与NFE10/C8配置，在**50个新场景**与三个基线配对评估。统一RTX3090、eager、batch10，未修改成功标准。结果如下：

| 方法 | 每轮执行C | 成功数 | 平均得分 | 决策P95 ms | 模型ms/控制步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DP-100 | 8 | 27/50 | 0.8947 | 1029.94 | 15.651 |
| Fast DP-20 | 8 | 22/50 | 0.8110 | 212.77 | 3.239 |
| 新Flow-10 | 8 | 14/50 | 0.7750 | 112.15 | 1.576 |
| New12 | 2 | 30/50 | 0.9116 | 1208.55 | 11.890 |

Flow相对Fast DP成功率差为−16个百分点，配对bootstrap 95%区间为[−34,+2]个百分点；**不能宣称非劣或全面优化**。New12的C2反馈频率不同。决策延迟为整批同步计时，ms/控制步按实际执行动作摊分，均不是单环境延迟。模型更快不代表仿真整回合同倍加速。Fast DP在这组新场景也低于DP-100，不以历史结果替代本次结果。

四个新模型分别训练10000、10000、10000、5454更新，合计约1.23训练循环GPU小时；MF因预定时间上限停止。部署选择各自验证最优checkpoint，而非假设最后一步最好。开发集MIP为4/10、Flow-10为5/10、PSD-1为0/10、MF-1为0/10；Flow开发优势没有在独立场景复现。独立测试后仅在旧开发集做一次随机初始化对照，为3/10，未追加独立测试或更换主评价指标。

[完整训练、全部模型比较及决策](docs/acceleration_methods/20_multimodel_results_20261127.md) · [逐决策原始CSV](reports/acceleration_methods/sweep_20261126b/calls.csv) · [逐回合结果](reports/acceleration_methods/sweep_20261126b/episodes.csv) · [独立配对与置信区间](reports/acceleration_methods/sweep_20261126b/independent_paired.csv) · [训练成本](reports/acceleration_methods/sweep_20261126b/training_costs.csv) · [复现命令与权重位置](reports/acceleration_methods/sweep_20261126b/reproduce_commands.md)

![50个新场景的速度—质量比较](reports/acceleration_methods/sweep_20261126b/independent_pareto.png)

### 操作视频与素材

[![11种主要配置同场景操作视频](docs/media/roster_13600000_20261127_final.png)](docs/media/roster_13600000_20261127_final.mp4)

[下载/播放11配置对照视频](docs/media/roster_13600000_20261127_final.mp4) · [逐模型视频及来源索引](docs/media/individual_20261127/index.csv) · [历史BC-RNN、ACT、Streaming DP操作视频](docs/media/historical_bc_act_sdp_seed13000000.mp4)

视频是机器人**仿真操作**，按控制时间10fps播放，不表示实际推理速度；主视频为已观察开发场景13600000、正式batch10中的同一场景，不能替代成功率统计。历史视频来自另一场景与旧协议，单独标注。原始轨迹、成功/失败视频及完整训练状态均保留；16组录制行为一致性核验通过。完整权重在实验室两块存储上校验备份，大型权重与数据不写入Git。

### New12 新开发场景配对复测（2026-11-27）

补充使用新开发种子 `28112700–28112709`，同一RTX3090、batch10、eager、推理种子42比较冻结 New12/C2、DP-100/C8、Fast DP-20/C2和/C8。结果分别为 **7/10、5/10、1/10、6/10**；New12相对DP-100的均分几乎持平（0.9492 对0.9496），整组墙钟快约41%，但周期完整刷新使决策P95仍约1014ms。Fast DP-20/C8在本批均分更高（0.9908）且P95约217ms。仅10个开发场景不足以宣布非劣或稳定胜出，C2/C8也代表不同反馈频率；**不据此调整七任务默认配置**。

[逐回合配对与计时分析](docs/acceleration_methods/21_new_seed_new12_evaluation_20261127.md) · [逐场景CSV](reports/acceleration_methods/new12_dev_20261127/paired_results.csv) · [New12成功视频](docs/media/individual_20261127/new12_28112700.mp4) · [New12失败视频](docs/media/individual_20261127/new12_28112701.mp4) · [低分失败视频](docs/media/individual_20261127/new12_28112704.mp4)

短时域仿真分支恢复探针为 **PARTIAL**：刚体快照克隆在活跃接触状态下0/10严格通过、无活动接触状态下8/10通过；从场景起点按历史动作重播则10/10在1e-9像素与1e-12奖励容差内匹配。基于重播状态的候选排序还未验证，也不能称为在线加速策略。[完整核查与原始结果](docs/acceleration_methods/22_pusht_simulator_branch_restore_20261127.md)

下一步保留Fast DP作为现有实用参考，不启动New12或STEP长训，也不把仿真分支排序当作已实现策略。若继续投入，先用确定性重播前缀构造相同状态的候选分支，检验短时奖励是否能预测之后的任务进展，再估算其额外计算成本。CP、OneDP、点云FlowPolicy仍未完成可用策略复现，不用随机网络结果补表。以下保留早期审计和历史实验原始口径。

## 前一阶段进展（2026-11-26，历史记录）

**当前已验证的实用成果仍是 Fast DP；本轮没有新增方法证明相对 Fast DP 的稳健 Pareto 改进。** 当前分支 `opt/public-policy-acceleration` 保存四路线审计、官方模块功能测试及统一开发评估，承接 STEP 探索分支，未合并到 `main`。

需要区分“不再周期性调用完整 DP-100”和“在线完全不用原扩散网络”。Fast DP、RTI-DP、STEP仍调用原扩散 U-Net；Consistency Policy、OneDP和FlowPolicy的发布方法具有不同加速机制，但本项目尚无这三条路线可用的 Push-T 学生策略。

此前四路线交付物已写入 `docs/acceleration_methods/` 和 `reports/acceleration_methods/`；审计与实测产物对应提交 `4f38e26`，后续新增调研和MIP产物见以下链接。历史六方法表保留原评估范围及数字。

### MIP真实GPU短训（2026-11-26）

已完成作者锁定实现的Push-T真实数据3000步训练（3090、batch64），验证Masked MSE从0.11389降到0.01987。独立新动作网络每决策调用2次，在线原DP/教师0次。10个**已观察开发场景**、batch10、C8：MIP为1/10、平均得分0.6457、P95 24.09ms；本轮冻结Fast DP-20/C8复测为4/10、0.9083、235.68ms。**当前更快但质量较低，未达到替代Fast DP的目标，也未做独立测试。** 成功/失败原速视频、逐步轨迹、完整训练状态均保留，不继续盲目长训。

[机制路线调研](docs/acceleration_methods/12_substantive_acceleration_routes_20261126.md) · [执行计划](docs/acceleration_methods/13_mip_execution_plan_20261126.md) · [真实训练与闭环报告](docs/acceleration_methods/14_mip_pilot_results_20261126.md) · [逐场景配对CSV](reports/acceleration_methods/mip/mip_c8_20261126a/paired_fast_dp.csv)

### 四路线复现状态

| 路线 | 本轮实际完成 | 当前边界 |
| --- | --- | --- |
| RTI-DP | 复用官方 `reproduce` 锁定实现，严格加载 EMA，完成 GPU 闭环 | 首次100次去噪，后续3次，C1；没有周期DP-100刷新，但首次延迟峰值仍在 |
| Consistency Policy | 官方CTM小网络前后向、一次CPU更新、checkpoint严格重载 | **PARTIAL / NOT_AVAILABLE**：结构测试不是蒸馏训练；完整环境及兼容EDM教师尚未建立，不能直接加载当前DDPM教师 |
| OneDP | 实际核查作者项目、论文与代码发布链接 | **BLOCKED / NOT_AVAILABLE**：本次未找到可核实的作者可执行代码，没有自写近似损失冒充复现 |
| FlowPolicy | 保留官方点云编码器与CFM损失，完成一次CPU更新、推理与重载 | **PARTIAL / NOT_AVAILABLE**：合成模块测试不是有效策略；官方点云输入未适配当前20维Push-T状态 |

[仓库与资产审计](docs/acceleration_methods/00_repository_audit.md) · [RTI-DP审计](docs/acceleration_methods/01_rti_dp_audit.md) · [Consistency审计](docs/acceleration_methods/02_consistency_policy_audit.md) · [OneDP审计](docs/acceleration_methods/03_onedp_audit.md) · [FlowPolicy审计](docs/acceleration_methods/04_flowpolicy_audit.md) · [冒烟测试](docs/acceleration_methods/05_smoke_tests.md) · [训练结果](docs/acceleration_methods/06_training_results.md) · [兼容矩阵](reports/acceleration_methods/methods_matrix.csv)

### 同协议闭环评估：六个可用参考策略

RTX 3090、Python 3.12、PyTorch 2.5.1+cu121，GPU1串行评估，batch10、eager、推理种子42，开发场景 `13600000–13600009`，最大300控制步。各方法使用相同终止与计分规则；P95为CUDA同步的整批adapter决策延迟，包含输入输出。模型ms/控制步按整批实际执行动作数摊分，不是单环境batch1延迟。C不同的结果必须区分反馈频率；本表不混用历史CUDA Graph计时。

| 方法 | C | 成功数 | 平均任务得分 | 模型ms/控制步 | 决策P95 ms | 最大决策ms | 整组墙钟秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DP-100 | 8 | 7/10 | 0.8554 | 17.925 | 1029.79 | 1133.18 | 40.21 |
| New12 | 2 | 5/10 | 0.9224 | 12.378 | 999.59 | 1103.36 | 28.86 |
| Fast DP-20 | 8 | 4/10 | 0.9083 | 3.324 | 211.30 | 592.10 | 10.66 |
| Fast DP-20 | 2 | 3/10 | 0.9836 | 11.679 | 211.01 | 617.27 | 33.84 |
| STEP-4/3000 | 2 | 4/10 | 0.8133 | 2.962 | 47.52 | 556.85 | 9.82 |
| RTI-DP | 1 | 1/10 | 0.9660 | 3.896 | 34.20 | 1452.95 | 14.20 |

**这60个回合仅为已观察开发场景，不是独立测试，也不足以证明严格非劣。** RTI的高均分不等于高成功率；其P95也掩盖了首次完整初始化的最大延迟。未完成有效复现的方法以 `NOT_AVAILABLE` 保留空指标，没有用随机网络结果补表。本轮没有新策略正式训练，只有Consistency核心与FlowPolicy模块各一次CPU功能更新；未启动新的50/100场景独立验证。

在线调用与 NFE（同一批 60 回合，取自 `benchmark_metrics.csv`）：DP-100 共 38 次完整规划、3,800 次原 U-Net 前向（NFE=100）；New12 为 25 次完整刷新加局部单次前向（NFE 1–100）；Fast DP-20/C8、Fast DP-20/C2 与 STEP-4/3000 的在线完整 DP-100 规划均为 0，但仍分别执行 20、20、4 次原 U-Net 前向；RTI-DP 仅首次 1 次完整初始化，之后每决策 3 次前向，无周期完整刷新。

[完整指标CSV](reports/acceleration_methods/benchmark_metrics.csv) · [逐场景结果](reports/acceleration_methods/per_scenario_results.csv) · [训练成本与范围](reports/acceleration_methods/training_costs.csv) · [复现命令](reports/acceleration_methods/reproduce_commands.md) · [统一评估说明](docs/acceleration_methods/07_unified_benchmark.md) · [Pareto分析](docs/acceleration_methods/08_pareto_analysis.md) · [阶段建议](docs/acceleration_methods/09_final_recommendation.md)

![开发场景速度—质量与延迟峰值](reports/acceleration_methods/development_pareto_latency.png)

### STEP历史结果与当前决策

STEP官方源码锁定 `0a95f2c34a5e37013f9aa047e4be258de16b616b`。128维、2块Transformer、已执行动作history16；1080步后恢复模型和AdamW续训至3000步，因旧cosine已结束而采用另行记录的新调度，**不是精确断点恢复**。验证最优在2880步，MSE为0.02598；3000步为0.02609。实际续训峰值学习率为 `1e-4`，与后来提出的 `3e-5` 要求有差异，原始日志保留。

专家状态上的离线误差优势没有稳定转化为闭环提升；匹配scheduler的低噪声STEP-4单因素对照为0/10，原配置4/10，已保留负结果。当前暂停STEP常规训练和扩展，不增加在线DP兜底。学生状态偏移和候选动作分歧有描述性证据，具体接触、振荡等失效原因仍有UNKNOWN项，不宣称已确定唯一根因。

早期70回合使用 `13000000–13000009`，其中DP-100为5/10；与本表136段DP-100的7/10属于不同场景，不能混用。早期直接Predictor为0/10，不是已验证可替代DP的策略。

[STEP首批试训](docs/next_optimization/11_gpu_pilot_results.md) · [3000步续训](docs/next_optimization/step_training_3000.md) · [轨迹审计](docs/next_optimization/step_student_rollout_audit.md) · [教师候选诊断](docs/next_optimization/step_teacher_on_student_states.md) · [New12对比](docs/next_optimization/step_new12_comparison.md) · [STEP阶段决策](docs/next_optimization/step_round4_decision.md)

## Fast DP 七任务独立验证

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

- [全阶段实验汇报 PPT（80 页）](docs/presentations/CPS_DP12_to_FastDP_full_report_20261122.pptx)：覆盖 DP12、旧/新12、BC-RNN/ACT/SDP、七任务 DDIM 及并行仿真实验；中文宋体，英文和数字 Times New Roman，包含量化结果、配置、计时口径与来源索引。仓库内为无视频版；含内嵌视频的 80 页版本保存在本地 `presentation_20261122/output/`，因体积未提交。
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
