# DP-100 采样审计

起点为 `b6ce1221aaf08df348523e09ffd98fd56061beb6`。已读取七个本地 `*-train0-ema.ckpt` 的实际策略配置，七个均可在 CPU 上打开，各含 162 个 EMA 张量。原环境为 Python 3.12.7、PyTorch 2.11.0+cu128、CUDA 12.8、Diffusers 0.11.1。RTX 5060 Laptop GPU 可用显存总量 8,151 MiB。复用 `cps-sdp` 虚拟环境和 RTI-DP `2310c05f85c7eeabce9c31ee961ad0c7aac44fb6`。公开 EMA 路径和校验值见 [权重校验记录](../../reports/public_baseline_receipts_20261120.json)，数据路径和校验值见 [数据清单](../../reports/dataset_inventory_20261120.json)。

本轮重新计算七份 checkpoint 和七份数据文件的 SHA-256，均与上述清单一致。扫描既有运行、表格和历史归档后预留 13200000–13200049 为全新的正式评估场景。检测范围和限制见 [种子审计](../../reports/optimization/independent_seed_audit.json)。优化代码使用 `opt/few-step-dp` 分支，新原始产物保存在 `runs/optimization/`。

## 调用链与原始参数

1. `reproductions/evaluation/pusht.py` 初始化任务环境及两个状态时刻的历史。`reproductions/adapters/baselines.py` 经 `scripts/archive/evaluate_paper_alignment.py::build_policy` 载入 EMA 导出配置，Hydra 实例化原 `DiffusionUnetLowdimPolicy`，以 `strict=True` 加载 `ema_model`。动作和观察归一化器在同一状态字典中。
2. 原策略用 `predict_action` 归一化观察。Push-T 在轨迹前两帧对观察维进行 inpainting。另六项使用两帧全局条件输入。`conditional_sample` 在策略设备上采样初始高斯噪声，按实际调度逐步调用 U-Net 与 `scheduler.step`，并在每一步与最后恢复 inpainting 条件。
3. 七个权重均使用 `DDPMScheduler`、训练与推理时间步数 100、`prediction_type=epsilon`、`squaredcos_cap_v2`、`beta_start=0.0001`、`beta_end=0.02`、`variance_type=fixed_small`、`clip_sample=True`。原 DP CUDA 路径已有行为等价的剖析移除，输出与 CPU/GPU 随机状态曾逐位核对。
4. 输出先按 EMA 归一化参数恢复物理尺度。原策略 `n_obs_steps=2`、`oa_step_convention=True`、`pred_action_steps_only=False`，取 `action_pred[:,1:1+C]`。BlockPush 总预测长度 12，可执行未来长度 11，其余总长度 16、未来长度 15。Transport 动作维度 20。机械臂的六维旋转在环境入口转换成轴角，夹爪通道沿用原 DP 值。环境内部限制有效动作范围，优化适配器沿用同一行为。
5. 推理种子由统一评估入口调用 `seed_inference` 设置，包括 Python、NumPy、Torch。固定输入对照复位状态并还原随机状态。CUDA Graph 复用原 FP32 U-Net，样本、条件和单个 `timestep` 使用固定缓冲。调度循环仍在图外，未来时刻数量可变化，新的张量形状需要重新捕获和核查。

## DDIM 兼容性和改动范围

现有 EMA 训练预测噪声，Diffusers 0.11.1 的 `DDIMScheduler` 支持同一 cosine beta 和 epsilon 参数化。使用相同 beta、归一化器与模型。DDPM 的 `fixed_small` 方差属于原随机反向过程。DDIM 采用官方 `step`、默认 `eta=0`、`set_alpha_to_one=True`、`use_clipped_model_output=False`、`steps_offset=0`。锁定版本的默认离散网格在 100/50/20/10/5 步分别从 99/98/95/90/80 开始并在 0 结束。低步数对初始高斯噪声的适配和闭环表现需要实测，且 DDIM-100 可用于隔离调度器改变。

新增 `reproductions/adapters/fast_diffusion.py` 加载既有 DP EMA 后配置官方 DDIM，切换 `num_inference_steps` 与执行动作长度。原 U-Net、历史窗口、归一化、动作切片起点、环境、成功判定均沿用既有路径。`reproductions/evaluation/pusht.py` 增加独立 `--method ddim` 入口及真实 NFE 记录。`reproductions/tests/test_fast_diffusion.py` 检查调度网格、条件回填、动作长度与计数。CUDA Graph 需针对实际模型输入验证输出和随机数消费。真实场景的成功率、时间和独立验证见各阶段结果。

## 首次闭环检查

**VERIFIED**。同一个 Push-T 场景 13000000、batch1、推理种子 42。DDPM-100 的完整回合 168 步、21 次决策，成功。DDIM-100 与 DDIM-20 均能连续输出有限动作，两个回合都运行到 300 步上限。前者得分 0，后者 0.993122。两种 DDIM 实测每回合各 38 次决策、共 3,800 和 760 次 U-Net 调用。两个 DDIM CUDA Graph 固定输入检查的完整输出逐位相等，随机状态消费逐位相等。这个单场景用于功能验收，质量筛选见开发组数据。

```powershell
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.run --phase smoke --tasks pusht --configs A1 A3 --tag ddim_smoke_20261121a
```

## 真实 EMA 的 CPU 输出

**VERIFIED**。Push-T、BlockPush 和 Transport 的同一首段示范状态运行 DDIM-20/C4，实测分别得到 4×2、4×2、4×20 的动作形状。每次决策 20 次去噪，动作直接等于 `action_pred[:,1:5]`，相同种子的重置重放逐位一致。三个模型均保留 EMA 与归一化器的 162 个张量。三个归一化动作最大绝对值依次为 0.404540、0.940937、1.000000。同噪声的 Push-T batch10 与逐个 batch1 物理动作最大绝对差为 `7.6294e-05`。 [CPU 原始核查](../../reports/optimization/cpu_preflight.json)

[DDIM 原论文](https://arxiv.org/abs/2010.02502) · [Diffusers 0.11.1 调度器源码](https://github.com/huggingface/diffusers/blob/v0.11.1/src/diffusers/schedulers/scheduling_ddim.py) · [锁定 RTI-DP 的低维策略](https://github.com/RTI-DP/rti-dp/blob/2310c05f85c7eeabce9c31ee961ad0c7aac44fb6/diffusion_policy/policy/diffusion_unet_lowdim_policy.py)
