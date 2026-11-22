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

结果写入 `<task>/dp100_w0.json` 等文件，包含实际墙钟、模型时间、创建时间、逐场景奖励与轨迹摘要。`comparison.json` 与 `comparison.csv` 在该任务全部运行完成后生成；`protocol.json` 保存参数与运行状态。正式结果表在完整测量结束后追加。单次顺序运行受系统负载与温度影响，仅作为本轮工程测量；临界目标的结论需要重复测量确认。
