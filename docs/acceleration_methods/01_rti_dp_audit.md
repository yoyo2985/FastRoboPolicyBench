# RTI-DP 官方机制审计

论文：Real-Time Iteration Scheme for Diffusion Policy，Yufei Duan/Hang Yin/Danica Kragic，2025，arXiv2508.05396。官方 https://github.com/RTI-DP/rti-dp ，MIT。git ls-remote实测main=6e51ec9ac20699e065f3accfdbfecfd4ecad281e，reproduce=2310c05f85c7eeabce9c31ee961ad0c7aac44fb6；项目锁定版本正是reproduce，不擅自换成main。README明确建议复现论文用reproduce分支。

VERIFIED：官方提供Push-T lowdim配置、训练与eval_rti入口，RTI-clip直接复用公开DP权重；scale版本另需对应重训权重。本轮使用clip，不把两者混称。

已实现：`reproductions/adapters/baselines.py:load_baseline`→归档build_policy→官方DiffusionUnetLowdimRTIPolicy；严格EMA加载，初始化100次DDPM；后续猜测序列移1步、末动作复制补尾、重施inpainting、[2,1,0]三次U-Net；保留完整guess，下一次新观察重规划。scheduler.step保留其随机过程。源码生成一个noise张量但不直接加到guess上，不能声称这里有额外前向噪声注入；本轮不擅自修复官方行为。Push-T无夹爪；其他任务离散动作处理不属于本轮验证。

原配置把RTI scheduler替换为官方yaml规定的DDPMScheduler(num_train_timesteps=100)，其默认beta参数与原DP训练scheduler不同；这是锁定官方复现路径的行为，不私自改成DDIM或原cosine来制造收益。后续如比较替代scheduler须另列消融。

缓存reset显式initial_guess=True/guess=None；首次100，此后3。原RTI C1。已有归档chunk4/8同时增加外层C-1移位，合成官方内层1，总移位C，有对应验证且历史闭环质量退化，不重复当成新算法。New12则每12控制步刷新100、C2中间一次大模型加小模块修正，是不同控制器，不能把RTI的理论保证直接套给New12。

没有发现需要为本轮重新实现的缺失核心机制。已有评估器支持rti，直接在新runs/acceleration_methods目录评估。周期DP100：无；首次DP100：有。无需教师重训、无需新学生训练；复用当前EMA，在线仍用原U-Net。理论NFE：首次100/随后3；不同于Fast DP从新噪声启动的每轮DDIM。

训练成本0；具体显存、延迟和质量来自本轮新实测，不引用论文速度替代。当前完整闭环结果待统一报表。论文及官方机制VERIFIED，当前环境闭环性能仅按实际summary标记。

## 第四代理独立复核（CPU实际构造）

已在本地隔离环境执行 `load_baseline(..., device=cpu, task=pusht, method=rti)`，严格加载同一EMA。实测scheduler配置为：`beta_schedule=linear, beta_start=0.0001, beta_end=0.02, clip_sample=True, variance_type=fixed_small, prediction_type=epsilon`，steps=[2,1,0]，C=1。源码AST检查显示局部 `noise` 变量只有Store、没有Load；这一未使用随机张量仍然消耗RNG，不能因为“没用于加噪”就删除而声称轨迹等价。证据及源码/权重哈希见 `reports/acceleration_methods/rti/review.json`。

“clip”在本Push-T配置中不表示额外夹爪裁剪：`has_discrete_action=False`，不走离散夹爪分支；DDPM scheduler的 `clip_sample=True` 仍保留。其他机器人任务的discrete-action符号化和scale因子需另行检查，不以Push-T验证概括全部机器人任务。

输入/输出：两帧20维obs；未使用obs global/local condition时内部joint trajectory为[B,16,22]，动作预测[B,16,2]，执行索引1的[B,1,2]，保留15个未来位置。condition_mask每轮去噪前及结束时施加；生成计划移位包含joint observation部分，随后新观察槽被覆盖。原论文图示称补充未来预测，锁定代码具体实现是末槽复制后再整体去噪，不能描述成已有独立学习补尾器。

已阅读[论文v1方法与初始化部分](https://arxiv.org/html/2508.05396v1)：论文主张初始完整规划后进行实时局部更新，不要求New12式周期刷新。main/reproduce分支指针及README复现建议已核实；本轮未对main全部实现做逐文件差异审计，因此不宣称两分支所有机制完全相同。没有发现当前锁定复现路径需要补写的核心算法，保持原代码，实际性能由主代理新闭环结果判断。
