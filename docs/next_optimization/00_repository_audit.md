# 新阶段审计（2026-11-23，PARTIAL）

## 已核实的连接与资源

Windows OpenSSH 使用既有私钥、严格主机验证成功连接 `zyzhong@10.103.10.151:8001`，远端 `hostname=gnode1`。未复制或输出私钥。首轮沙箱内连接返回 Permission denied，获准在沙箱外执行后登录成功。

检查时驱动 580.126.09，4×RTX 3090（24576 MiB/卡）。GPU0 有 Python 计算进程，占12668 MiB、利用率92%；GPU1–3空闲。此为瞬时状态，运行前重查，计划用 GPU1。tmux 已安装。storage/storage2 均可写，剩余134G/252G。路径是 NFS，不代表本机磁盘。

服务器 Python3.10.12，无 torch/numpy，无 conda。系统 venv 缺 ensurepip；已在个人目录 `~/storage2/frpb_env_20261123` 使用 get-pip 恢复 pip。未修改系统 Python。共享 robodiff 环境包权限600，当前用户不可读。

源码快照部署到 `~/storage2/projects/frpb_20261123`。该目录由 git archive 解包，**不是 Git checkout**，来源提交如下；不能直接在那里声称完成了分支提交。

## 版本与本地资产

本地仓库 `E:/CPS/rti-dp-reproduction`，fetch 后 origin/opt/few-step-dp 为 `7235f9de1a887f440dc28dd2c6e3f622711f0e4d`，初始工作树干净。新增开发分支 `opt/student-policy-acceleration`。冻结的8份评估源码未修改。

本地 Push-T demo `datasets/cps_repro/pusht-official.zip`（30988725字节），EMA `checkpoints/cps_repro/pusht-train0-ema.ckpt`（261056187字节）存在；本轮未重新核对全部七任务资产。远端公共目录发现 block_pushing.zip 以及 low_dim/pusht/diffusion_policy_cnn/train_0/checkpoints；尚未与仓库 receipts 比较哈希，不认定为匹配权重。

## 调用链与接口

`reproductions.optimization.evaluate` → `evaluation.pusht` → adapters；fast_dp 由 `adapters.fast_diffusion.load_fast_diffusion` 调用 `load_baseline`，核对 epsilon DDPM 后转换官方 DDIM，训练 alphas 必须逐值一致。入口只支持 dp100/fast_dp/new12，没有已实现的 STEP 或 Consistency。

`FrozenPolicy` 提供 reset(batch_size,seed)、observe(obs)、predict(obs)，不是任务书示意签名；reset 本身不设置 torch 随机种子，需要入口 seed_inference。预测器输入为两帧观察。Push-T obs/action维度20/2、未来15；BlockPush16/2、未来11；其余任务未来15，机械臂动作10维/臂。DP 实际首动作下标 `n_obs_steps-int(oa_step_convention)`，Fast DP 在 configure_ddim 中断言。新方法必须读取 checkpoint 的真实字段，不能照抄固定切片。

历史基线表：`reports/optimization/current_baseline.csv`；计时为旧设备结果，不可与3090上的新计时直接算加速比。Push-T历史独立组 DP100 31/50、Fast29/50、New12 22/50。已查看失败诊断、触发信号、最终结论、七任务扩展和并行运行记录。已有13000000、13100000、13200000、13300000段均已被观察，不能再作为全新最终测试。完整新 seed 审计尚未完成。

## 当前验证边界

VERIFIED：SSH、GPU枚举、存储写权限、个人 pip 恢复、官方预测器 CPU 合成功能测试。

PARTIAL：仓库接口/官方STEP审计、Linux环境部署。CUDA PyTorch 官方源下载极慢，已尝试镜像源。

补充：官方源780.4MB下载数分钟后仅约8MB；镜像906.4MB包同样慢且出现DNS重试。服务器STEP clone尚未取得有效HEAD，不能执行固定版本测试。因NFS属主映射，已仅将本轮STEP目录加入当前用户Git safe.directory；没有使用通配信任。下载进程的日志保留在个人storage2，安装成功须另行核实，不将启动下载计为安装完成。

NOT_STARTED：服务器CUDA张量计算、七任务仿真复跑、STEP真实示范训练、combined闭环评估、新协议基线和统计、Consistency、缓存消融。本轮尚无优于Fast DP的实验结果。

## 后续状态更新（17:16，以上初始状态由此更新）

VERIFIED：GPU1 上 CUDA 矩阵乘法（32×32全1矩阵乘积元素32）、官方Transformer前向/反向/优化器/严格checkpoint重载。Python3.10.12 + torch2.5.1+cu121，RTX3090，5804546参数，输出[2,16,2]。合成MSE1.5299389362；这不是机器人训练结果。原日志 `~/storage2/gpu_preflight_20261123.log`，结果在服务器项目runs及本仓库reports/next_optimization/functional_smoke_20261123/gnode1_gpu。

VERIFIED：个人CPython3.12.16已安装。正式环境 `~/storage2/frpb_py312_env_20261123` 的torch依赖仍在安装；不能将3.10 GPU预检算成3.12环境已通过。预检分别使用tmux并先检查GPU1空闲。

服务器现有正式Git工作树为 `~/storage2/projects/FastRoboPolicyBench_20261123`，已由本地bundle部署并快进到2fbcd65。原始源码快照目录保留。当前分支仍为opt/student-policy-acceleration。

PARTIAL：真实示范两批训练/验证、CPU combined推理及单回合闭环功能测试均已执行（详见01），不代表正式训练、质量验收或新协议基线完成。七任务仿真、完整论文一致性、正式训练与独立对照仍待完成，没有新方法优于Fast DP的证据。
