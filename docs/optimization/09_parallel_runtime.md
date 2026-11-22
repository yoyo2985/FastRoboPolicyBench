# Transport 与 ToolHang 的可选并行仿真

本阶段在已接受的七任务 DDIM 结果上增加 CPU 多进程环境步进。原有质量结果、计时文件、冻结评估代码和默认入口保持原样。新增入口为 `reproductions.optimization.parallel_runtime`，运行产物单独存于 `runs/parallel_runtime/`。

## 实现与比较口径

GPU 在主进程中按固定顺序为全部场景生成动作。每个 CPU 子进程持有一组独立环境；主进程发送动作，收齐全部环境结果后再推进下一个控制步。状态按原始场景索引重新组装，避免进程完成顺序影响策略批次。

DP-100 和 Fast DP 都测串行、2 进程、4 进程。每组使用相同场景、batch 大小、推理种子 42、CUDA Graph 和规定控制时域。整组墙钟包含 reset、策略推理、动作转换、IPC 和仿真，不含模型加载、环境创建与关闭；环境创建时间单列。进程启动成本对一次性短任务仍有实际影响，不能只引用不含创建的速度。

每种策略的并行运行与其串行运行比较完整状态和执行动作序列的 SHA-256，以及逐场景奖励记录。轨迹不一致时立即停止，不把该运行认定为保行为的加速。这里是新增的执行协议比较，不覆盖七任务正式成功率评估。

分析区分三种收益：同一策略的并行收益、相同进程数下 Fast DP 相对 DP-100 的采样收益，以及并行 Fast DP 相对串行 DP-100 的组合收益。组合收益不能全部归因于 DDIM。

## 已完成的最小测试

Transport、2 场景、40 控制步，标签 `parallel_smoke_20261122b`：

| 策略 | 串行秒 | 2 进程秒 | 省时 | 状态与动作轨迹 |
| --- | ---: | ---: | ---: | --- |
| DP-100 | 5.446 | 4.225 | 22.4% | 逐字节一致 |
| Fast DP | 2.988 | 1.995 | 33.2% | 逐字节一致 |

这是短时域功能测试，不代表完整任务成功率或正式性能结果。首次标签 `parallel_smoke_20261122a` 因新增入口遗漏显式推理随机数初始化而停止，产物保留。原评估器在 `batch10_benchmark` 中显式调用 `seed_inference`，而 `FrozenPolicy.reset` 本身不设置 torch 种子；新增入口现已沿用相同初始化顺序。

## 完整测量命令

在工程根目录执行，标签必须未被使用：

```powershell
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.parallel_runtime --task transport --workers 0 2 4 --tag parallel_full_20261122a
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.parallel_runtime --task tool_hang --workers 0 2 4 --tag parallel_full_20261122a
```

每项任务为 10 场景、700 控制步，统一采用 `13200000–13200009`（Transport 与原计时场景一致，ToolHang 的历史正式组采用另一种子段）。这是执行效率测试场景，不用于新增调参或独立质量声明。每项任务先 DP-100 后 Fast DP，每策略按 0、2、4 进程运行。

结果写入 `<task>/dp100_w0.json` 等文件，包含实际墙钟、模型时间、创建时间、逐场景奖励与轨迹摘要。`comparison.json` 与 `comparison.csv` 在该任务全部运行完成后生成；`protocol.json` 保存参数与运行状态。单次顺序运行受系统负载与温度影响，仅作为本轮工程测量；临界目标的结论需要重复测量确认。

## 首轮完整结果

12 组运行、120 个实际回合，共 84,000 个环境控制步。全部并行运行与对应串行版本的状态、动作轨迹逐字节一致，逐场景奖励记录一致。[完整表](../../reports/optimization/parallel_runtime_20261122.csv) 单列模型时间、环境创建时间、同协议收益与组合收益。

| 任务 | CPU 工作进程 | DP-100 秒 | Fast DP 秒 | Fast 相对同进程数 DP 省时 | Fast 相对串行 DP 的组合省时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transport | 0（串行） | 267.88 | 205.46 | 23.3% | 23.3% |
| Transport | 2 | 162.43 | 126.89 | 21.9% | 52.6% |
| Transport | 4 | 111.34 | 151.18 | −35.8% | 43.6% |
| ToolHang | 0（串行） | 155.88 | 112.48 | 27.8% | 27.8% |
| ToolHang | 2 | 150.66 | 111.53 | 26.0% | 28.5% |
| ToolHang | 4 | 113.39 | 49.35 | 56.5% | 68.3% |

ToolHang 的 4 进程 Fast DP 在本次匹配协议下超过整组省时 30% 的目标。计入环境创建后，4 进程 DP 为 117.28 秒，Fast 为 53.07 秒，仍省时约 54.7%；模型加载时间另外保存在原始记录中。该结果支持将 4 进程作为 ToolHang 的可选配置，暂不修改历史默认协议。

Transport 首轮 Fast DP 使用 4 进程反而慢于 2 进程，也慢于同为 4 进程的 DP。该记录保留，不能据此把 4 进程设为所有任务的默认值。针对该现象完成了下文的反序复测。

这里验证的是本次 10 场景的执行一致性和实测时间。七任务原有独立质量结果、27 组计时以及五项达到原整组省时目标的结论继续按原协议引用；新增并行结果单独列示。

汇总命令（输出文件已存在时请使用新名称）：

```powershell
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.parallel_report --tag parallel_full_20261122a --output reports/optimization/parallel_runtime_20261122.csv
```

## Transport 反序复测与当前建议

新标签 `parallel_reverse_20261122a`，先 Fast DP 后 DP-100，仅测 4 进程；没有删除或替换首轮记录。

| 轮次 | 运行顺序 | DP-100 秒 | Fast DP 秒 | 相对同轮 DP 省时 |
| --- | --- | ---: | ---: | ---: |
| 首轮 | DP → Fast | 111.34 | 151.18 | −35.8% |
| 反序复测 | Fast → DP | 161.62 | 109.89 | 32.0% |

反序复测的完整状态、动作和奖励同样与首轮各自串行版本一致。两轮运行行为相同，墙钟却明显波动；本轮没有测量足以判定波动原因的 CPU 温度、频率与系统调度数据，因此不把原因归结为散热、负载或进程数中的任何一项。

当前建议：ToolHang 可选用 4 进程 Fast DP，本轮同协议省时 56.5%；Transport 保留 2、4 进程入口，4 进程复测省时 32.0%，但两轮结果尚不支持稳定达标或固定最优进程数的结论。原七任务默认配置不变。

完整阶段共 14 组、140 个实际回合、98,000 个环境控制步。[含反序复测的结果表](../../reports/optimization/parallel_runtime_with_repeat_20261122.csv) 保留全部 14 行，各行用 `source_file` 区分首轮和复测。这里的组合收益以本轮串行 DP 为参考，跨轮组合比例只作为描述；判断 DDIM 在并行协议中的收益使用同轮、同进程数的 DP 对照。

实际命令：

```powershell
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.parallel_runtime --task transport --policy fast_dp dp100 --workers 4 --tag parallel_reverse_20261122a
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.parallel_report --tag parallel_full_20261122a --repeat-tag parallel_reverse_20261122a --output reports/optimization/parallel_runtime_with_repeat_20261122.csv
```

尚未完成：多轮交替运行的稳定性测量、其他权重组与更多场景的并行质量评估。原始记录均留在本地 `runs/parallel_runtime/`，代码、文档和汇总表入库。
