# 务实下一步：不训练的求解器优先（只读研究，2026-11-26）

本次仅重新检索原始来源，不实现、不训练、不把论文数字作为本项目成果。所有候选仍须在冻结低维Push-T接口上实测。

## OneDP重新核查

[作者项目页](https://research.nvidia.com/labs/cosmos-lab/onedp/)目前仍只有论文、机制图和演示，没有可确认的官方可执行仓库入口；[正式论文页](https://proceedings.mlr.press/v267/wang25ba.html)仍使用将公开代码的表述。检索可见的[aminamazlin第三方复现](https://github.com/aminamazlin/onestep-diffusionpolicy)明确标记re-implementation且配置未齐，不能升级为作者官方代码。状态仍为 **BLOCKED/NOT_AVAILABLE（本工程官方复现）**，结论仅限此次核查，并非证明全网不存在代码。

## 推荐候选与排序

|顺序|成熟方法及原始来源|是否训练/复用现有epsilon教师|相对Fast DDIM的不同机制|实际阻碍|
|---|---|---|---|---|
|1|[DPM-Solver/DPM-Solver++官方代码](https://github.com/LuChengTHU/dpm-solver)、[DPM-Solver论文](https://arxiv.org/abs/2206.00927)、[++论文](https://arxiv.org/abs/2211.01095)|官方支持离散beta和noise-prediction，不要求重训；保留EMA与正常器|高阶扩散ODE数值求解，而非DDIM一阶更新；仍需多次原U-Net，不是独立学生|inpainting在每次内部model evaluation及状态更新处的约束、100步训练的时间映射、裁剪语义须适配|
|2|[UniPC官方PyTorch实现](https://github.com/wl-zhao/UniPC)、[论文](https://arxiv.org/abs/2302.04867)|training-free predictor-corrector，可复用冻结扩散模型；本项目未运行|预测/校正高阶框架，区别于DDIM；不是一步蒸馏|校正器与multistep历史必须遵守观察约束，reset/新规划清空历史，时间步和实际NFE须计数|
|3|[Progressive Distillation官方代码/权重](https://github.com/google-research/google-research/tree/master/diffusion_distillation)、[论文](https://openreview.net/forum?id=TIdIXIpzhoI)|需要学生训练，用教师两次DDIM更新监督一次学生更新；原则上可利用已有教师，但当前权重未适配验证|把多步教师行为压缩到更少学生调用，是真正训练型机制|官方为图像生成工程，不是现成低维Push-T PyTorch插件；需迁移数据/网络接口、输出参数化与inpainting。成本高于前两项|

前三项源码和论文存在是 **VERIFIED（来源核查）**；对当前checkpoint的闭环兼容及收益均 **UNKNOWN/未实测**。优先级为工程判断，不是性能排名。第三项不建议在前两项尚未完成最低成本筛选时立即启动。

## 当前checkpoint的关键约束

现有Push-T教师是epsilon-DDPM低维inpainting：轨迹包含动作与观察，不能把它当作仅输出二维动作、全局视觉条件的模型。保持既有beta/alpha累计积、EMA正常器、两帧观察、horizon16和action index1；同C2/C8分别比较，不能靠改变执行频率制造算法收益。

对DPM-Solver++，官方README明确noise模型仍可使用，内部转换至data prediction不是要求重训x0模型。官方离散时间包装存在时间标签换算，不能把100步训练错误映射成默认1000步。原始输入/输出、condition_mask、设备、dtype必须逐一验证。

对两种高阶求解器，必须在每次U-Net子调用前恢复已知观察槽，并在返回轨迹上再次强制inpainting；仅在外层最后覆盖是不够的。多步历史中的模型输出/状态也须与该条件约束一致。必要时先验证单步/低阶实现，再启用高阶历史，而不是把投影后的状态直接塞进未经检查的多步公式。

原DDIM基线使用clip_sample等配置；DPM-Solver++的dynamic thresholding是另一个处理，不能直接作为同义替换。关闭、静态裁剪或动态阈值必须分开记录；action bounds和夹紧的时机可能改变闭环行为。默认先不引入新的dynamic thresholding调参。

模型调用数不能从scheduler步数推断：高阶singlestep的中间调用、predictor-corrector复用及可选末端降噪都应由hook记录。每次新规划和episode reset必须清空multistep历史；否则会把不同观察条件下的导数混用。

## 建议的最小下一轮（未执行）

锁定上述官方commit和许可证后，优先只做DPM-Solver++一个分支：固定相同EMA/正常器、C、batch、GPU与推理seed，先检查alpha及时间标签、每子步inpainting和NFE，再比较5/10/20次实际U-Net预算与DDIM。保留DP100和已接受Fast DP，不改历史记录。质量不足则停止，不必为了“更少步”接受明显退化。

只有求解器筛选出现可用质量—延迟点，才冻结配置做新独立场景；否则可保留现有Fast DP为务实最终方案。若明确需要在线零原U-Net，则求解器不满足该要求，应另行评估需要训练的成熟蒸馏路径，不能改名冒充学生。

本轮新增研究不包含任何训练GPU小时、成功率、时延或Pareto改善的实测声明。
