# 复现协议

## BC-RNN · adapted reproduction

实际运行使用 [robomimic v0.3.0](https://github.com/ARISE-Initiative/robomimic/tree/40e427a695a9f085d3fc0f70ffb0d687a10802c8) 的 `BC_RNN`、损失计算、反传与优化入口。CPS 代码负责从 Zarr 读取示范、按回合拆分、归一化和对接状态接口。参考官方示例的 2 层 LSTM、400 隐维、长度 10、无额外 MLP 和学习率 1e-4，选用同库原生的确定性单动作头与 MSE。首批次 batch 8、训练和 split 随机种子均为 42。每个控制步读取一次真实观察并预测下一动作，C=1。沿用官方 `reset()` 和每 10 次调用重新初始化隐藏态的推理行为。Push-T 另测了执行两步的接口。

## ACT · adapted reproduction

实测使用 [LeRobot v0.4.3](https://github.com/huggingface/lerobot/tree/0b067df57d21d3a02d6c511f1609172fa39ac29b) 的 `ACTPolicy`。state-only、`n_obs_steps=1`、`temporal_ensemble_coeff=None`、`n_action_steps=2`。动作 chunk 为 15（BlockPush 11），从当前观察的同索引动作起切片，尾部填充只在回合内进行并用官方 mask 排除。Push-T 将 18 维关键点和 2 维 agent 状态传入两个原生特征。机械臂将物体状态和机械臂本体状态分别传入。BlockPush 将 4 维末端当前及目标位置交给本体状态，剩余 12 维是块及目标区域状态。保留官方 CVAE、KL 权重 10、训练采样与推理零潜变量。模型宽度 256、前馈宽度 1024，优化学习率 1e-4，属于本机配置。验证在推理模式计算未填充动作 L1。v0.4.3 顶层注册器会加载与本机 Transformers 不兼容的可选 GROOT 政策，薄适配隔离该注册入口，实际 ACT 源码保持不变。

## SDP · adapted reproduction

锁定 [官方 SDP](https://github.com/Streaming-Diffusion-Policy/streaming_diffusion_policy/tree/c4e78d6401a7972eddaf3ea89c36a6ff0cdeba29) 与[论文](https://arxiv.org/abs/2406.04806)。官方公开 [Push-T 检查点配置](https://huggingface.co/sigmundhh/streaming_diffusion_policy/blob/main/PushT/config.yaml) 使用图像和二维 agent 位置，本项目从低维示范重新训练。调用官方 `TEDiUnetLowdimPolicy`、`DDPMTEDiScheduler`、官方窗口索引和 EMA。执行 C=8、序列总长 20、连续两帧观察、100 个噪声级，0.2 constant 和 0.8 chunk-wise。首次缓冲区按 zero 配置初始化，每一轮去噪直到最前一段动作干净，再移出已执行块并将最大噪声补到末端。实际首轮和第二轮各 50 次 U-Net，移位后余下两个噪声级 49 与 99。最小测试保留官方 256/512/1024 宽度，课程完整训练设 64/128/256 以控制成本；推理时复用训练权重与原生 SDP 逻辑。

Push-T 另设 C=2，独立训练对应噪声调度的权重。总预测长度、历史长度、噪声级、模型宽度和训练预算与 Push-T 的 C=8 配置一致。执行器在两步内仍保存每一步的实际观察，下一轮输入最近两帧。

## 共同评估

每任务沿用历史观察键、动作转换、步上限和计分定义。训练示范、开发验证与独立评估从三个不同的来源记录。开发种子 13000000–13000049，独立种子 13100000–13100049；种子 42 控制推理随机性。同轮比较使用一致的 rollout batch 选项，seed→槽位确定。质量保留每个场景的成功值、任务得分、回合步数和首次成功步。单环境延迟用相同示范的固定 160 个或最长可用的观察行，输入预置设备，模型预热 6 次后清空策略状态，保留真实首决策和周期峰值。另计 batch10 整批仿真，开始于 reset，顺序步进十个场景，排除环境创建、关闭、渲染。用相同计算机的独立计时作比较。推理重复检查与批量吞吐量分别输出。

RTI 复用公开代码中每个任务的 lowdim 配置。首决策执行 100 次去噪，后续 Push-T、BlockPush、Lift、Can、Square、ToolHang、Transport 的配置分别有 3、3、11、15、16、17、19 个采样索引。Push-T 的 `[2,1,0]` 只用于该任务，BlockPush 的三个索引为 `[3,1,0]`。

BC-RNN C=2 以同一最近观察连续前推官方 LSTM 两次，各使用一次更新后的隐藏态。执行两个不同预测步后才重新读观察。C=1 是主结果。

七任务扩展设每任务每方法至多 25 epoch、每轮至多 100 批、18 轮后可按固定验证早停。每轮对训练窗口重新无放回打乱，验证评估整个固定验证集。这个预算是预先设定的课程配置。Push-T 主训练使用各方法的全训练集配置。

ToolHang 的首次 batch10 质量试验在 MuJoCo 分配模型内存时失败。ToolHang 与 Transport 后续质量试验统一使用 batch2；其余任务使用 batch10。比较时用同一任务同一 batch 的组，并保留原失败日志和输出名。

七任务扩展优先完成 50 个独立场景的正式比较。Push-T 各方法都有两个 50 场景组；扩展任务已有的本机开发组保留在原运行目录。新扩展调用默认集中资源运行独立组，明确传入 DevelopmentEpisodes 时另行执行开发复跑。
