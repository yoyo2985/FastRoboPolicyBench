# 模仿策略失败诊断

状态 **VERIFIED**。本页复算已有闭环日志，并在 CPU 上重放留出的示范数据。闭环数字取种子 `13100000–13100049`、相同任务批量和合格的 50 场景记录。示范重放给策略真实示范状态，每一步的误差相对该示范动作计算。其分数不参与本轮 DDIM 的配置选择。

## 闭环失败与逐场景变化

| 任务 | DP-100 → 新12 获益／退化 | DP-100 → RTI 获益／退化 | DP-100 → SDP C=8 获益／退化 |
| --- | ---: | ---: | ---: |
| Push-T | 10／13 | 5／20 | 4／26 |
| BlockPush | 8／8 | 6／8 | 0／11 |
| ToolHang | 8／12 | 7／20 | 0／31 |
| Transport | 2／4 | 4／17 | 0／44 |

BlockPush 的 DP-100 和新12均成功 11 次，16 个场景的成败发生翻转。三种模仿策略在 BlockPush、ToolHang、Transport 的成功数均为 0，任务分数也全部为 0。Push-T 中，BC-RNN C=1 的平均分为 0.2934，50 场景有 11 个零分。ACT 平均分为 0.2498，19 个零分，另外有 7 个场景达到 0.9 以上但未到成功阈值 1。DP-100 在 48 个场景达到 0.9，31 个达到成功阈值。Push-T 有明确的接近完成和未取得分两类失败。逐回合结果保留奖励、步数和首次成功步，逐决策日志保存 NFE 与时间。缺少可用于逐帧重建全部场景的状态与动作序列，因此这些分数不能定位某次接触或计算正式闭环的状态分布距离。 [既有配对数据](../../reports/paired_flips.csv) · [逐回合索引](../../reports/episode_details.csv)

复盘种子可直接由 `logs` 参数输出。Push-T `13100000` 在 DP-100 成功，在新12、RTI、SDP C=8 失败。BlockPush `13100000` 在 DP-100 成功并在新12失败，`13100001` 的方向相反。Transport 新12 相对 DP-100 至少可检查获益场景 `13100005` 和退化场景 `13100009`。

## BC-RNN

原生 robomimic `BC_RNN` 使用确定性回归头和 10 步训练窗口。每回合清空隐状态，官方接口每 10 次 `get_action` 再初始化一次。C=1 每个控制步接收新观测。C=2 使同一个已取得的状态连续进入 LSTM 两次，两次动作都在新观测取得前生成，且两个槽位延续的是已经受重复观测影响的隐状态。Push-T 两种执行方式共用同一权重，均为 0/50，改成 C=2 后平均分从 0.2934 降至 0.1729。

同一冻结 checkpoint 在 21 个留出 Push-T 示范、共 2,658 个真实示范状态上的 CPU 探针如下。误差是物理动作坐标上二维欧氏距离的均值，单位为像素。

| 执行方式 | 样本 | 平均误差 |
| --- | ---: | ---: |
| C=1 | 2,658 | 7.52 px |
| C=2 第一槽 | 1,334 | 64.69 px |
| C=2 第二槽 | 1,324 | 84.02 px |

第一槽也出现较大误差，说明问题涉及先前隐状态演化。C=1 在真实示范状态上的误差低得多，闭环仍是 0/50。这个差距支持优先检查状态偏移和接触时机，现有日志无法量化各因素。最佳轮次 79 的训练与验证归一化 MSE 分别为 0.001075 和 0.001056。第 80 轮验证为 0.001076。示范集上已趋于平稳的损失不足以解释闭环失败，也不足以证明增加训练预算会改善闭环。扩展任务最多 25 轮且每轮最多 100 批，仍存在不同任务训练覆盖不足的可能。 [BC-RNN 适配器](../../reproductions/adapters/bc_rnn.py) · [训练实现](../../reproductions/train/bc_rnn_full.py)

为检查多模态假设，取 BlockPush 900 个训练和 100 个留出示范，每 4 步从留出示范采样。2,948 条查询在训练演示的 16 维标准化状态中各找最近邻。状态差用全维均方根 z 距离。动作差使用绝对目标命令减去观测中当前末端目标，两个位移均达到 5 mm 且点积为负定义为相反方向。距离不超过 0.10 的只有 5 条，其中 1 条方向相反，2 条动作差至少 1 cm。放宽到 0.20 后有 248 条，其中 243 条两边都发生位移，25 条方向相反。严阈值下样本过少，宽阈值下几何状态、操作阶段及历史仍可不同。现有证据不足以把闭环失败归因为条件多模态，也不足以启动 GMM 重训。 [BlockPush 状态读取](../../reproductions/datasets/cps_tasks.py)

## ACT

标签由同一回合的 `action[t:t+H]` 构成，尾部重复目标带 True mask。官方 ACT 的训练损失把补齐槽置零后对整个张量取均值，项目验证 L1 按有效元素计数。推理 C=2 执行预测最前两个槽位。Push-T 按关键点和机器人二维位置拆分，BlockPush 的机器人四维取 `[6:10]`，剩余二维向量和角度并入环境状态。机械臂沿用在任务读取器中定义的顺序，将末端位置、四元数和夹爪维度置于物体状态之后。这些路径的训练与推理共用同一字段转换。已有冒烟检查用官方 `select_action()` 复核了两个动作槽位。 [动作标签和掩码](../../reproductions/datasets/chunks.py) · [状态字段与推理](../../reproductions/adapters/act.py) · [训练和验证](../../reproductions/train/act_pusht.py)

冻结 Push-T 权重在相同 21 个留出示范上的 CPU 重放，前两槽位的平均物理 L2 误差为 **20.99** 和 **23.93 px**，第 15 槽为 **47.96 px**。第一、第二槽分别覆盖 2,658 和 2,637 个有效目标，整段目标的补齐比例为 5.53%。长预测误差随跨度增大，实际执行的最短两槽也已有可见误差。最佳轮次 32 时训练 L1 为 0.06779、乘 10 后的 KL 为 0.00469、有效槽验证 L1 为 0.09369。第 42 轮训练 L1 降到 0.06353，验证回升到 0.09591。这个训练轨迹没有显示后期 KL 主导，也不足以把失败定为欠拟合、均值化或模型宽度问题。本轮没有调整损失或扩大模型。

## Streaming Diffusion Policy

| 系统 | Push-T 成功／50 | 均分 | 成功场景首次到达中位控制步 | 实测每批次决策 NFE |
| --- | ---: | ---: | ---: | --- |
| DP-100 | 31 | 0.9514 | 140 | 100 |
| SDP C=8 | 9 | 0.9160 | 205 | 50（190 次决策） |
| SDP C=2 | 16 | 0.8977 | 239.5 | 11（670 次）、12（80 次） |

SDP C=2 相对 C=8 有 14 个场景转为成功，7 个转为失败。两种配置共享示范划分，各训练 50 轮，使用同为 1,039 万参数的 U-Net 和两帧状态，阶段验证指标为 EMA 噪声 MSE。C=8 和 C=2 分别在第 48 和 45 轮保存最佳权重，最佳验证 MSE 为 0.03203 和 0.03855。训练时有 80% 机会按动作块设置噪声，因此 C 变化也会影响噪声分布。闭环质量差异涉及分别训练的权重与反馈频率，成功场景首次到达中位数来自各自成功子集。两配置的推理均冻结 EMA，序列长度为 20，从索引 `n_obs_steps - 1 = 1` 起执行。每次调用丢掉已执行动作及尾端未对齐槽位，追加满噪声样本并重设历史槽的噪声步标记。 [配置](../../reproductions/configs/sdp/) · [SDP 接口](../../reproductions/adapters/sdp.py)

现场核对锁定上游代码还发现缓冲区的一处实现差异。`conditional_sample` 给历史动作槽重设噪声步标记，调用 `add_noise` 后未接收返回值。CPU 探针使用 `[0.25, -0.5]`、噪声 `[0.75, 0.125]` 和步号 49，调度器返回约 `[0.70927, -0.26244]`，传入缓冲切片仍为 `[0.25, -0.5]`。因此这一步会更新噪声标记却保留原数值。由于历史槽不直接作为执行输出，实际影响仍需通过锁定权重并保持随机数消耗一致的配对闭环试验测定。动作平滑性与闭环观测偏移需要新增轨迹记录，目前状态为 **NOT_STARTED**。上游代码保持原样。 [锁定 SDP 采样源码](https://github.com/Streaming-Diffusion-Policy/streaming_diffusion_policy/blob/c4e78d6401a7972eddaf3ea89c36a6ff0cdeba29/diffusion_policy/policy/tedi_unet_lowdim_policy.py)

## 复算命令

在项目根目录运行。`logs` 和 `blockpush` 分别复算闭环记录、重做跨示范的最近邻分析。其余三条分别运行本机锁定的 CPU 推理探针。

```powershell
& .venv/cps-bc-rnn/Scripts/python.exe tools/diagnose_imitation.py logs
& .venv/cps-bc-rnn/Scripts/python.exe tools/diagnose_imitation.py blockpush
$env:PYTHONPATH = (Resolve-Path third_party/robomimic-0.3.0).Path
& .venv/cps-bc-rnn/Scripts/python.exe tools/diagnose_imitation.py bc
$shared = (Resolve-Path .venv/cps-bc-rnn/Lib/site-packages).Path
$env:PYTHONPATH = $shared
$env:HF_HOME = (Resolve-Path local/cps_repro).Path + '\hf-cache'
& .venv/cps-act/Scripts/python.exe tools/diagnose_imitation.py act
$sdp = (Resolve-Path third_party/sdp-c4e78d6401a7972eddaf3ea89c36a6ff0cdeba29).Path
$rb = (Resolve-Path third_party/robomimic-0.3.0).Path
$env:PYTHONPATH = "$sdp;$rb;$shared"
& .venv/cps-sdp/Scripts/python.exe tools/diagnose_imitation.py sdp
```
