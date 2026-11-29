# 第二阶段方法与实现来源

这些来源说明方法背景，不证明本项目取得相同效果。所有效果以本项目冻结配置的闭环记录为准。

- DDIM：[原论文](https://arxiv.org/abs/2010.02502)；[Diffusers v0.11.1实现](https://github.com/huggingface/diffusers/blob/v0.11.1/src/diffusers/schedulers/scheduling_ddim.py)。B2使用实际相邻时间步alpha的确定性更新，是项目适配。
- DPM-Solver：[作者代码](https://github.com/LuChengTHU/dpm-solver)；[Diffusers接口](https://huggingface.co/docs/diffusers/api/schedulers/multistep_dpm_solver)。归一化动作上的限幅消融明确区别于原版求解器。
- 渐进蒸馏：[Salimans与Ho论文](https://arxiv.org/abs/2202.00512)；[Google Research代码](https://github.com/google-research/google-research/tree/master/ddpm_w_distillation)。本项目优化裁剪后两步教师终点与一步学生终点的误差，不是官方实现的完整复现。
- 数据聚合：[Ross等，AISTATS 2011](https://proceedings.mlr.press/v15/ross11a)。C3借鉴学生访问状态再标注与聚合思想；本项目教师不是完美专家，标签分歧与独立闭环结果需分别报告。
- 异步动作分块：[Physical Intelligence研究说明](https://www.pi.website/research/real_time_chunking)。该方法将实时分块表述为inpainting。本项目D2是线程推理与时间索引对齐原型，没有复现其全部inpainting机制，不继承其实时控制结论。
- 仿真环境：[Robosuite官方安装说明](https://robosuite.ai/docs/installation.html)。新增服务器依赖位于独立目录，版本、资产和环境重置检查需记录，不能与历史设备计时混算。
- UniPC：[原论文](https://arxiv.org/abs/2302.04867)、[作者实现](https://github.com/wl-zhao/UniPC)。本项目使用隔离Diffusers版本的调度器适配；论文的少步图像生成结果不能当作动作策略质量保证。
- DEIS：[原论文](https://arxiv.org/abs/2204.13902)、[作者实现](https://github.com/qsh-zh/deis)。本项目保留当前动作归一化与条件策略，未进行论文全部配置的重现；当前适配的负结果不外推到所有DEIS应用。
- Flow Matching：[原论文](https://arxiv.org/abs/2210.02747)、[Meta方法与代码说明](https://ai.meta.com/research/publications/flow-matching-guide-and-code/)。C1沿用项目已有条件动作网络，实验关注真实NFE下的ODE求解与训练目标；不是图像生成论文实验的直接复现。
