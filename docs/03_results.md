# 实验记录

## 完整训练和本机评估

Push-T 的 BC-RNN、ACT、SDP 已完成完整训练和权重选择。详细逐回合质量、运行中的七任务覆盖情况和计时路径见 `reports/current_matrix.md`、`reports/metrics.csv` 和各次 `runs/cps_repro`。初始阶段的日志保留下方，作为单批验证证据。

| Push-T 方法 | 完成 epoch | 保存 epoch | 完整验证指标 | 训练循环秒 | 参数量 |
| --- | ---: | ---: | --- | ---: | ---: |
| BC-RNN | 80 | 79 | MSE 0.001055739 | 116.99 | 1,959,202 |
| ACT | 42 | 32 | 有效动作 L1 0.093691044 | 280.27 | 7,409,474 |
| SDP | 50 | 48 | EMA 噪声 MSE 0.032033209 | 407.73 | 10,392,898 |

ACT 原生两步动作队列与适配层一致，单批实际训练损失 64.47353（L1 0.51891，KL 6.39546，权重 10）。SDP 原宽度模型首批损失 1.16536，梯度 L2 24.20978，缓冲区和 NFE 实测符合官方推进。完整运行的训练模式、日志和检查点哈希可由各 `config.json`、`loss.csv` 和 `summary.json` 复核。

BlockPush 的第一次 ACT 扩展在官方 VAE 填充掩码创建处触发 `KeyError: observation.state`。源码即使配置为只有环境状态，也从本体状态张量读取设备。修复使用该任务实际存在的 4 维末端状态，保留两个状态块的全体 16 维以及原队列、损失和模型文件。新目录 `runs/cps_repro/act_blockpush_smoke_20261120_b` 通过首批训练，实际梯度 L2 805.86847。第一次尝试保留在 `suite_extension_20261120_a/act_blockpush_train.txt`。

SDP 单环境第一个开发组为 1/5。五十回合已在统一 batch10 流程完成开发组 12/50 和独立组 9/50。为释放资源，单环境的重复 50 回合运行在输出第 28 个场景后中断，日志中记下中断位置，报表只纳入完整群组。GPU 有其他任务同时进行的质量复跑不用于判断方法间推理加速。

Push-T 的四个历史对照均在本机完成两组 50 回合。采用归档 CUDA Graph 优化前验证完整政策动作和随机数消耗相等。SDP 也验证了可选的原 U-Net CUDA Graph 回放，两个连续决策的动作、动作缓冲、噪声缓冲与随机数完全一致；同 10 个实跑场景的成功判定和结束步完全一致，逐步奖励最大差约 5.6e-16。复核输出见 `runs/cps_repro/sdp_pusht_graph_parity_20261120_a`。

七任务的公开 EMA 都已恢复，记录见 `reports/public_baseline_receipts_20261120.json`。每项各 162 个张量并核对到公开原档 CRC 和本地 SHA-256，原模型状态维度、动作维度与总预测长度全部匹配。

## 首批阶段记录

2026-11-20 · RTX 5060 Laptop GPU · PyTorch 2.11.0+cu128 · robomimic 0.3.0。

| 项目 | 状态 | 实际结果 |
| --- | --- | --- |
| 工程、归档、权重、七任务接口审计 | DONE | 检查 Git 与运行路径，核对 7 个最终小模型哈希、任务配置及历史首帧 |
| 官方 Push-T 数据核验 | DONE | 206 回合、25,650 步，首回合 161 步，无超范围动作 |
| BC-RNN 首批训练 | DONE | 1 个训练批次、1 个验证批次。观察 `(8,10,20)`、动作 `(8,10,2)` |
| 共享数据与评估适配层 | DONE | 回合切片、C=2 逐动作执行与结束停止、历史计分，共 4 个单元测试通过 |
| BC-RNN 完整训练和 Push-T 仿真 | NOT_STARTED | 本阶段已保存单批权重。完整训练及仿真待后续阶段 |
| 原 DP-100/RTI/新12 同环境重测 | BLOCKED | 原 WSL 发行版、运行布局及公开大模型权重缺失 |
| ACT、SDP 训练与评估 | NOT_STARTED | 官方提交及依赖已核对 |

## 本轮实测

训练批次 MSE **0.2325005978**，梯度 L2 **0.5567660332**。1,959,202 个模型参数内的 10 个参数张量均发生更新。单个独立验证批次 MSE **0.1019671559**。先推理两个状态再重置，复测首步动作最大绝对差为 **0**，恢复物理尺度的首步动作约为 `[256.58,273.29]`。训练批循环 **0.80049 秒**，包括取首批数据和 CUDA 首次运行开销。此计时属于单批训练。

运行命令如下，工作目录 `E:\CPS\rti-dp-reproduction`。

```powershell
$env:PYTHONPATH=(Resolve-Path third_party/robomimic-0.3.0).Path
& .venv/cps-bc-rnn/Scripts/python.exe -m reproductions.train.bc_rnn_smoke --archive datasets/cps_repro/pusht-official.zip --config reproductions/configs/bc_rnn/pusht_smoke.json --output runs/cps_repro/bc_rnn_pusht_smoke_20261120_a --device cuda
& .venv/cps-bc-rnn/Scripts/python.exe -m unittest discover -s reproductions/tests -v
```

运行目录含 `config.json`、`data.json`、`loss.csv`、`summary.json` 和 `smoke.pt`。权重 SHA-256 为 `12553dca8a6bc4a8e3bc9697157514c294cd1433a68b42c3af1a26f7b5306702`。新运行目录按独占方式创建。

使用相同命令与新输出名 `bc_rnn_pusht_smoke_20261120_repeat` 独立复跑后，损失、梯度 L2、动作和权重文件哈希全部一致。清理 v0.5.0 尝试所装的两个局部依赖后，该复跑仍通过。另从首个 `smoke.pt` 重新加载模型和归一化参数，CUDA 上逐元素复现保存的首步动作。原输出名再次传入时，程序以 `FileExistsError` 停止，存量权重哈希复核一致。

报表含 28 条历史质量汇总、1,400 条历史逐回合结果和 28 条历史计时。逐回合得分按原始 rewards 重新计算，并和归档一致。两次 BC-RNN 单批测试另列训练与验证损失、训练循环时间，评估列为空。

## 已处理的问题

v0.5.0 抓取时 Git 传输截断，随后从锁定提交逐文件获取并按 Git blob 校验了 76 项。该版低维模块导入时依然进入语言模型路径，并触发 Transformers/HF Hub 冲突。改用经过 SHA-256 校验的官方 v0.3.0 发布包，最终使用未经修改的 BC_RNN。官方 Push-T ZIP 曾出现整包下载长时间等待，以分段方式复取后通过 CRC 和长度核验，原整包请求最终得到相同 SHA-256。两次获取七任务配置的批量网络调用因自动审批连接中断而未执行，七任务已通过本地原始运行元数据和保存的观察核对。
