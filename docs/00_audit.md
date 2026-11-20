# CPS 工程与数据审计

2026-11-20，工作目录 `E:\CPS\rti-dp-reproduction`。起始 `git status --short --branch` 为干净的 `main...origin/main`，复现工作使用新分支 `course/bc-rnn-act-sdp`。原始资料保存在上级目录及 `local/archives/`。

## 运行环境

- Windows、Python 3.12.7、RTX 5060 Laptop GPU（8151 MiB），NVIDIA 驱动 596.13。PyTorch 2.11.0+cu128，CUDA runtime 12.8，支持设备计算能力 12.0，实际 GPU 张量平方求和输出 140。E 盘可用约 37 GiB。
- `wsl -l -v` 查无发行版，`Test-Path D:\CPS-runtime` 返回 False。交接检查工具确认 Push-T 原运行布局存在七项缺件。Windows 新建的 `.venv/cps-bc-rnn` 复用本机已验证的 PyTorch/torchvision，只在该环境补充训练依赖。
- 初次盘点缺少五个 Robomimic 任务的 `low_dim_abs.hdf5` 和旧版仿真环境。原 GPU 计时环境是 WSL2、RTX 4060、PyTorch 2.1.2+cu121。当前 Windows 的训练批次与历史推理计时采用不同测量口径。恢复结果见本文末节。

## 七任务接口

维度来自历史 `quality/<task>/dp/initial_observations.npz`、`metadata.json`、最后一版小模型的归一化载荷及历史评估代码。控制步上限来自保存的 runner 配置。

| 任务 | DP 单帧 obs / 动作维度 | H / 最大控制步 | 动作与评估 |
| --- | --- | --- | --- |
| Push-T | 20 / 2，runner 返回值另附20维可见掩码 | 15 / 300 | 绝对二维位置目标，每维环境范围 [0,512]，无夹爪。历史 `legacy_test=true`、全可见。最大归一化覆盖得分达到 1 为成功 |
| BlockPush | 16 / 2 | 11 / 350 | runner 设 `abs_action=true, obs_eef_target=true`，平面末端绝对目标，无夹爪。对不同奖励值求和，严格大于 0.9 为成功 |
| Lift | 19 / 10 | 15 / 400 | 单臂绝对位姿与夹爪，二值最大奖励为成功 |
| Can | 23 / 10 | 15 / 400 | 同 Lift |
| Square | 23 / 10 | 15 / 400 | 同 Lift |
| ToolHang | 53 / 10 | 15 / 700 | 同 Lift |
| Transport | 59 / 20 | 15 / 700 | 双臂绝对位姿与两个夹爪，二值最大奖励为成功 |

机械臂观察按 `object`、`robot0_eef_pos`、`robot0_eef_quat`、`robot0_gripper_qpos` 拼接，Transport 后接第二只手臂的三项。模型每臂动作编码为位置 3、旋转 6D、夹爪 1，零基夹爪索引是 9（双臂另有 19）。旧 runner 把旋转还原为轴角后再步进环境。BlockPush 与五个机械臂任务的动作范围与数据核验见 [数据来源与划分](02_dataset_provenance.md)。

历史 runner 传入两帧并按任务裁出有效观测，按配对 seed 初始化，运行至所有环境结束。Push-T 源环境 `done` 使用覆盖率严格大于 0.95，而历史汇总使用最大得分达到 1，二者分别保留。原 DP-100 每次执行 8 步，原 RTI 1 步，最终新12每次 2 步且间隔 12 控制步完整刷新。七任务历史质量每项 train0 权重、50 个开发验证场景（13000000–13000049），推理种子 42。更早的 Push-T RTI 分块是 3×50，采用另一组场景。

## 数据与权重

- 官方 Push-T 专家演示已获取，`datasets/cps_repro/pusht-official.zip` 大小 30,988,725 字节，CRC 校验通过，SHA-256 `63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9`。Zarr 元数据记录 206 个回合边界、25,650 行；原映射为九个二维关键点展平后拼 agent 的二维位置；动作二维同索引。归档还有图像，state 实验仅加载低维字段。代码许可证与演示的再分发许可分别核对，官方数据下载索引未单独注明逐包许可条款。
- 从 Zarr 实际读出首回合 161 步，拼接后观察为 `(161,20)`，动作 `(161,2)`，首末动作分别为 `[233,71]` 与 `[164,355]`。全数据最小值 `[12,25]` 和最大值 `[511,511]` 均处于原声明范围，0 行超界。
- 官方训练索引另列 `block_pushing.zip`、`robomimic_lowdim.zip`。五项历史 CPS 采用 `<task>_ph_low_dim_abs.hdf5`；下载后需核对压缩包成员及位姿控制版本。通用 robomimic low-dim 数据需要确认绝对/增量动作语义。
- 旧资料中的 DP 在线执行状态、cache-age 与 DP 对齐修正数据各有独立生成路径。旧 BlockPush 训练曾另外采集 DP 执行状态，其 state 序列与修正标签均不进入此次专家训练。历史逐回合奖励用于核对评估，不能提供逐步观察与专家动作对。
- `records/public-model-sources.json` 有七项 train0 公开 EMA 检查点与配置来源，主权重在原运行路径缺失。七项新12小模型文件已逐一与 `records/selected-protocol.json` 的 SHA-256 比较，全部一致。结果与原时延记录见 `records/final-results.json` 和 `local/archives/experiments/03_新12步最终结果/`。

## 上游版本与兼容性

| 上游 | 锁定来源 | 核验结果 |
| --- | --- | --- |
| robomimic | 实际采用 v0.3.0，`40e427a695a9f085d3fc0f70ffb0d687a10802c8`，MIT | v0.5.0 候选 `ae5799f0fae05c4559ee1f9645b0f77eb5251929` 的包导入进入语言编码路径，并出现新 transformers 与旧 HF Hub 的导入冲突。官方 v0.3.0 可直接导入原生 `BC_RNN`（LSTM）、工厂与 train/reset 接口，使用轻量 Zarr 数据接入 |
| LeRobot ACT | v0.4.3，`0b067df57d21d3a02d6c511f1609172fa39ac29b`，Apache-2.0 | 依赖声明要求 torch <2.8 和 torchvision <0.23，和本次 Windows torch 2.11 环境不同，另建环境验证；配置按 state-only、单帧、关闭 temporal ensemble、C=2 |
| 官方 Streaming Diffusion Policy | `c4e78d6401a7972eddaf3ea89c36a6ff0cdeba29`，MIT | 官方环境 Python 3.9、torch 1.12.1/CUDA 11.6、gym 0.21、pymunk 6.2.1、free-mujoco-py。与本机 Windows Python 3.12 和 sm_120 存在代际差异。后续单独验证低维配置和新版 CUDA 兼容性，使用 SDP 官方训练与缓冲区逻辑 |
| 历史 RTI-DP 源码恢复入口 | `reproduce` 当前指向 `2310c05f85c7eeabce9c31ee961ad0c7aac44fb6` | 该提交是本次查到的恢复候选，历史部署的精确提交未确认 |

评估入口是 `scripts/archive/evaluate_horizon_safe12_20261111.py` → `plan_transfer_state_20261110.py`，支持 `dp,rti,old10,new12`。旧路径和 checkpoint 元数据来自历史 WSL 布局。新方法以薄适配调用原任务定义，再用同一组任务计分规则和最大步数。质量可先用历史 seed 验证，最终比较另设固定新 seed。历史 batch10 整批秒数与 batch1 CUDA 同步延迟分别保留。

[示范下载索引](https://diffusion-policy.cs.columbia.edu/data/training/) · [Push-T 数据映射](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/dataset/pusht_dataset.py) · [robomimic](https://github.com/ARISE-Initiative/robomimic/tree/ae5799f0fae05c4559ee1f9645b0f77eb5251929) · [LeRobot](https://github.com/huggingface/lerobot/tree/0b067df57d21d3a02d6c511f1609172fa39ac29b) · [SDP](https://github.com/Streaming-Diffusion-Policy/streaming_diffusion_policy/tree/c4e78d6401a7972eddaf3ea89c36a6ff0cdeba29)

## 环境恢复后的复核

已在 Windows 建立分开的 BC-RNN、ACT、SDP 环境，并恢复七个公开数据源。Push-T 使用锁定 RTI 源的仿真，兼容 Matplotlib 已移除的颜色映射 API。BlockPush 使用 conda-forge 的 PyBullet 3.25 Windows cp312 构建、其 Bullet 和 zlib 动态库，及一个仅影响 Gym 注册入口的兼容层。原物理版本使用 pybullet-svl。机械臂使用 Robosuite 1.4.1、MuJoCo 3.2.7，并由原 HDF5 环境元信息配置绝对控制。Windows MuJoCo 动态库通过安装包提供，私有宏关闭默认 EGL GPU 绘制。

Push-T 50 个存档初始场景最大差异约 5.7e-14。七任务各三个场景都进行 reset/step 试验，BlockPush 初始状态完全一致，机械臂最大差异 2.39e-7 以内。不同物理引擎绑定版本仍可能产生累计轨迹差异。所有正式对照使用本机相同环境重新运行，历史结果保留原条件。实验复现文件不包含原始数据的再分发。

公开基线从原 Diffusion Policy 检查点只取配置和 EMA 张量。逐 ZIP 存储项校验 CRC，精确加载所有 EMA 模型参数，保存 `*.download.json`。配置和状态不作微调。old10 与 new12 复用原归档控制模块，原小模型哈希都匹配。
