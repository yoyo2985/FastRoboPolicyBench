# 面向机制改进的下一阶段调研（2026-11-26）

## 决策与边界

用户的新要求：不要求原创，但下一阶段应超过刷新周期、控制执行长度及采样步数的调参。此前11号报告以部署与高阶求解器为优先路线；本报告调整**研究主线**，保留它们作为辅助工程优化。没有启动新训练，也没有产生新的闭环成功率。

New12并非字面意义上只有一个参数：已有轻量校准模块；但仍依赖周期DP100，核心计算节省来自计划复用与刷新调度。下一阶段应改变动作生成的训练目标或模型，实现部署时独立的一步/两步动作生成。

## 推荐：MIP优先，Consistency Policy作为蒸馏对照

### 1. MIP：有监督的两阶段动作生成

来源：Much Ado About Noising: Dispelling the Myths of Generative Robotic Control（2025，arXiv预印本，不在此声称已同行评审）。

- [论文](https://arxiv.org/abs/2512.01809)
- [作者代码](https://github.com/simchowitzlabpublic/much-ado-about-noising)
- 锁定提交：`9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4`，MIT。
- **VERIFIED（源码）**：`mip/losses.py`的`mip_loss`对初次预测与含噪动作修正分别监督；`mip/samplers.py`的`mip_sampler`执行两次动作网络调用，观察编码另计。没有在线原DP或周期刷新。
- **VERIFIED（源码）**：当前实现还保留`mip_origin_loss`与`mip_origin_sampler`。默认简化版本和论文原始版本的缩放不同；必须成对锁定，不能混搭或称完全相同。
- **VERIFIED（配置）**：`examples/configs/task/pusht_keypoint.yaml`为20维观察；`pusht_state.yaml`为5维，不能直接冒充现有20维接口。基础协议有观察历史2、预测16、执行8；数值相同不代表数据排序、归一化和动作切片已一致。
- **PARTIAL（适配）**：数据类可读Push-T zarr；需验证关键点顺序、坐标尺度、索引1和固定训练划分，最终仍接本项目冻结评估器。
- **VERIFIED（协议风险）**：作者默认划分存在验证比例0的配置；不得取代本项目既有划分。其原生评价把四舍五入的最高奖励记作success字段，不能直接作为本项目二元成功率；必须沿用冻结的成功阈值与逐回合评价。
- 不直接复用现有DDPM权重；复用演示、任务、评估器，并训练新策略。源码目标不要求先训练一个独立DP教师。实际GPU小时、显存、闭环效果为UNKNOWN。

机制差别：DDIM2是在原多时间步去噪模型上减少采样；MIP从训练时就针对两阶段动作预测与修正提供监督。它不是把现有DP的步数改为2，也不是STEP预测器之后再调用冻结DP精修。

### 2. Consistency Policy：学习大跨度生成映射

- [RSS 2024论文](https://www.roboticsproceedings.org/rss20/p071.pdf)
- [作者代码](https://github.com/Aaditya-Prasad/consistency-policy)，锁定`eed0c465d3c1aa6dcf22f10e784df07dec06beac`。
- **VERIFIED（原实现审计）**：官方EDM/CTM路径与现有epsilon-DDPM教师的参数化、预条件与时间编码不同。不能直接加载现有权重后宣称完成蒸馏。
- 部署目标为一步/少步学生、零在线教师；前期需要兼容教师训练和闭环验证。当前没有本项目有效Push-T学生。
- 既有合成核心反向测试只证明组件可执行，不证明官方真实蒸馏损失、教师质量或策略效果。
- 工程投入高于MIP，但作为成熟的教师→学生路线，有清晰的机制与对照价值。教师与学生训练费用必须分开记账。

### 3. 自蒸馏Flow：备选，而非直接采用原3D FlowPolicy

同一作者框架还实现PSD/LSD等目标。PSD源码结合flow matching与跨时间跨度一致性约束，为一步/少步生成提供训练；它与本项目原DDPM权重的直接兼容性未获证明。建议只在MIP基础接口可运行后挑一个，不同时训练所有目标。

原`zql-kk/FlowPolicy`是点云架构，已有模块冒烟但非20维Push-T复现；不能删除其核心点云机制后仍称原方法复现。新框架适配成本较低是基于配置与代码的工程判断，尚无实测训练成本。

## 暂不作为主线

|路线|原因与状态|
|---|---|
|继续New12/RTI调度|原RTI核心已存在，重复包装不构成新增机制|
|继续STEP长训|离线改善未稳定转化为闭环；保留负结果，暂停|
|DPM-Solver++、CUDA Graph|可作为辅助优化；不能满足本轮主要机制要求|
|OneDP|论文与作者项目可核实，尚未找到可核实作者可执行仓库；非“证明不存在”|
|One-Step Flow Policy，arXiv:2603.12480|方法论文可读，但没有核实作者可执行代码，且任务/规模与当前低维接口不同|
|LightDP|压缩+蒸馏具有机制价值，但尚未核实完整官方可执行路径，不优先押注|

OneDP来源：[ICML论文](https://proceedings.mlr.press/v267/wang25ba.html)。LightDP来源：[ICCV论文](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_On-Device_Diffusion_Transformer_Policy_for_Efficient_Robot_Manipulation_ICCV_2025_paper.html)。

## 受控执行门槛

1. 保留Fast DP作为最可靠已有成果；新代码独立模块，不改历史教师、统计与测试记录。
2. 先锁定MIP提交、损失/采样器配对与20维输入，做真实数据单batch梯度、checkpoint重载、动作切片和reset测试。状态为NOT_STARTED。
3. 一次有预算短训前先测100 updates吞吐/显存；预先写最大步数、墙钟和早停，不假定100步能验证闭环能力。不启动多个大规模训练。
4. 用已观察开发种子检验接口，再做固定开发组筛选。对照DP100、Fast20、DDIM2与MIP2；首先同C8，随后最多增一个C2对照，避免混淆反馈频率。单独统计编码与动作网络调用。
5. 如果新策略只有更低离线损失、闭环却无收益，不宣称优化成功。合理短训无效先诊断，再决定是否投入完整训练或转CP。
6. 有实际速度—质量改善后冻结权重/源码/配置，审计历史种子，再进行至少50个未见场景配对评价，报告区间与逐回合数据。

## 视频与数据必须同步留存

每次运行保存commit、配置、权重/数据SHA256、划分、随机数、optimizer/scheduler/scaler状态、训练与验证曲线、显存和耗时。闭环保存每步观察、动作、奖励、终止、模型调用与计划。定期检查点同时保留成功、失败及成败翻转的视频，不只挑最好看的案例。

正式batch录像先验证开启/关闭不改变动作和状态；保留原速与同步对比、seed/batch槽位/C/NFE/checkpoint索引。渲染耗时不混入模型计时。大文件另存两份，Git提交代码、报告及素材索引。

## 本轮完成状态

- VERIFIED：现有计划复核、三路子代理调查、作者文档/源码与关键配置核查。
- PARTIAL：MIP/自蒸馏Flow适配可行性；尚未在本环境执行新代码。
- NOT_STARTED：新路线真实训练、统一闭环与独立测试。
- 结论：下一阶段优先复现MIP两阶段策略；CP作为教师蒸馏路线。两者均是有公开方法依据的机制替换，能否优于Fast DP必须以新实验决定。
