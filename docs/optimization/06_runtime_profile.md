# Transport 运行时间拆分与可达加速范围

后续进展：已新增[可选多进程仿真实验](09_parallel_runtime.md)，同时对 DP-100 和 Fast DP 测串行、2 进程、4 进程。该阶段直接测完整运行时间；本页的多进程收益折算用于记录当时的规划依据，新协议的性能结论以新增实验为准。

目标：解释 Transport 上"模型快五倍、整组只快 13.5%"的来源，并按测量结果决定优化顺序。测量使用 [profile_runtime.py](../../reproductions/optimization/profile_runtime.py)（逐段复刻评估循环，不改动冻结评估源码）与 [measure_batch10_model.py](../../tools/measure_batch10_model.py)（直接复用评估器的 TimedPolicy 与 batch10 基准），场景为计时阶段同批种子 13200000–13200009。正式数字仍以 [timing_results.csv](../../reports/optimization/timing_results.csv) 为准。

## 环节级耗时组成

10 场景、batch2、eager、DDIM-20/C8（A3），剖析器直接测量：

| 环节 | 总毫秒 | 占比 | 结论 |
| --- | ---: | ---: | --- |
| 环境 step（MuJoCo 仿真 + 观测拼装） | 165,048 | 65.6% | 主导项 |
| U-Net 前向（20 次/决策，eager） | 74,566 | 29.6% | 正式运行的 CUDA Graph 更低 |
| 调度器 step | 1,509 | 0.6% | 无需优化 |
| 归一化/反归一化与循环开销 | 3,556 | 1.4% | 无需优化 |
| env 创建 | 4,308 | 1.7% | 一次性 |
| reset | 3,592 | 1.4% | 一次性 |
| 动作转换（旋转→轴角） | 2,728 | 1.1% | 无需优化 |
| 观察堆叠 / H2D / D2H / observe / other | 456 | <0.2% | 张量创建与传输不构成瓶颈 |

原定优化方向中，"张量创建与传输"、"DDIM 调度开销"、"动作转换"、"记录开销"四类合计不到 5%，任何一项的优化对整批墙钟影响都小于 1 个百分点。单步仿真实测随动作内容变化：策略动作平均 23.6 ms/步，恒值保持动作 35–45 ms/步，10 环境交错比 2 环境高约 10%。

## 两种正式口径下的模型占比

评估口径（batch2，graph，独立验证实测）与计时口径（batch10，graph，计时阶段实测）的对照：

| 口径 | A0 每场景墙钟 | A3 每场景墙钟 | A0 模型占比 | A3 模型占比 | 省时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| batch2（正式评估） | 37.7 s | 19.4 s | 58.4% | 23.7% | **48.5%** |
| batch10（计时） | 208.1 s / 10 场景 | 180.0 s / 10 场景 | 见下表 | 见下表 | **13.5%** |

batch10 把一次策略调用摊给 10 个场景，模型成本被摊薄，而仿真对每个场景都是串行的，因此整批墙钟由仿真主导。

## batch10 的精确分解（graph，与正式计时同路径）

模型时间为复用评估器 TimedPolicy 的逐次调用实测；仿真按单步实测折算。官方墙钟取计时阶段 `timing_20261121a`。

| 量 | A0 = DP-100/C8 | A3 = DDIM-20/C8 |
| --- | ---: | ---: |
| 整组墙钟（官方计时） | 208.1 s | 180.0 s |
| 模型（88 次策略调用，graph，含同步） | 45.2 s（21.7%） | 12.5 s（6.9%） |
| 仿真与其余合计 | 162.9 s（78.3%） | 167.5 s（93.1%） |

每次 batch10 策略调用：A0 约 514 ms（100 次前向）、A3 约 142 ms（20 次前向）——batch10 摊给 10 个场景后，模型成本几乎与批大小无关，占比随之坍塌。注：重测时整组墙钟为 274.1 / 241.1 s（机器连续满载后散热降频，仿真变慢约 30%，模型时间稳定），分解使用官方墙钟与实测模型时间。

## 可达加速范围

**模型侧天花板**：A0 的 batch10 墙钟中模型占 21.7%（45.2 s）。即使 A3 的模型时间降为零，整批省时上限也只有约 21.7%；当前 13.5% 已占天花板的 62%。A3 剩余模型时间 12.5 s（6.9%）全部消掉最多到约 20%，缓冲复用、调度常量缓存、转换批处理等微优化实际只贡献其中一小部分，合计 2–4 个百分点，到不了 30% 目标。

**并行步进实测**（[test_sim_parallel.py](../../tools/test_sim_parallel.py)，2 线程）：35.1 → 27.6 ms/步，**1.27×**，奖励序列与串行逐位一致——MuJoCo 绑定只释放了部分 GIL，线程方案折算到 batch10 整批约为 16% 省时。多进程步进（环境在子进程内创建、经 IPC 交换动作与观测）可摆脱 GIL：2 路约 22%、4 路约 33%，但每路需要独立进程与内存，且正式计时口径"串行进程内仿真器"需要为此重新定义，还要补随机数消耗一致性核查。

**结论**：

1. 维持现有协议时，Transport batch10 的整批省时实际可达范围为 **13.5%–20%**；30% 目标在此协议内不可达。
2. 若接受协议级改动（并行步进并重新定义计时口径），4 路并行可以超过 30%，但改动涉及评估基础设施与冻结校验的边界，属于方案决策。
3. 模型侧微优化收益小（2–4 个百分点上限）且会触碰冻结计时路径的语义，优先选择不做。
4. 更实际的表述口径是 batch2 评估口径：那里模型占比高，少步方案已省 48.5%，是"为什么模型快五倍"成立的口径；batch10 的 13.5% 是"为什么整组没有快五倍"的口径，两者都写入报告即可。

## 收益表（按改动独立评估）

| 改动 | 预期 batch10 收益 | 实测依据 | 建议 |
| --- | ---: | --- | --- |
| 输入缓冲复用、减少重复转换 | <1 pp | h2d+obs_prep+d2h <0.2% | 不做 |
| DDIM 调度常量缓存 | <1 pp | scheduler 0.6% + residual 1.4% | 不做 |
| 动作转换批处理 | <1 pp | convert 1.1% | 不做 |
| 合并日志写入 | <1 pp | 无逐决策文件写入 | 不做 |
| 消除逐决策 CUDA 同步 | 不确定 | 计时路径的 TimedPolicy 逐次同步 | 不做：主要缩短 A0（其 GPU 工作量 5 倍），可能反而缩小相对省时，且改变冻结计时口径语义 |
| 线程并行环境步进 | 约 2.5 pp（13.5%→16%） | GIL 实测 1.27× | 收益小，不建议 |
| 多进程环境步进 2 路 / 4 路 | 22% / 33% | 由实测单步与模型时间折算 | 需重新定义计时协议后再定 |

## 复算命令

```powershell
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.profile_runtime --task transport --config A3 --scenes 10 --tag profile_transport_a3_20261121
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.profile_runtime --task transport --config A3 --scenes 10 --batch 10 --tag profile_transport_a3_b10_20261121
& .venv/cps-sdp/Scripts/python.exe tools/measure_batch10_model.py --task transport --config A3 --tag profile_transport_a3_b10graph_20261121
& .venv/cps-sdp/Scripts/python.exe tools/test_sim_parallel.py --task transport --steps 200
```

原始结果在 `runs/optimization/profile/<tag>/`，汇总在 [runtime_breakdown.csv](../../reports/optimization/runtime_breakdown.csv)。
