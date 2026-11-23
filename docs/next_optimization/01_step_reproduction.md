# STEP 最小复现（PARTIAL）

官方源码 `https://github.com/Kimho666/STEP`，锁定提交 `0a95f2c34a5e37013f9aa047e4be258de16b616b`，根许可证 MIT。未修改上游；其中 VAE 文件另有 NVIDIA I2SB 许可声明，当前测试仅使用 Transformer，不复制该文件进入本项目。

README 的 step_predictor/step_diffusion 等路径在此提交不存在；真实路径为：

- `model/action_predictor/action_predictor_transformer.py`：Transformer，历史动作和当前观察编码后交叉注意力生成动作。
- `policy/action_predictor_lowdim_policy.py`：归一化、零历史初始化、预测后反归一化。
- `policy/enhanced_diffusion_unet_lowdim_policy.py`：在 scheduler 第一个采样时间处加噪，循环选定步数；不是直接把干净预测送入末端2步。
- `policy/combined_inference_policy.py`：将上一轮完整扩散 action_pred 回馈；此历史语义与数据集过去专家动作段不同，须量化适配。
- `dataset/action_predictor_dataset.py`：Push-T专用数据集取序列过去段，通用wrapper有用当前动作构造prev_action的选项，不能未经时间泄漏审计直接采用。

关键适配门槛：原DP的 inpainting 动作/观察拼接维度、oa_step_convention、EMA正常器、动作切片必须保持；官方低维 predictor 直接切最前C步，不能据此替换原DP的动作下标。官方README提到扰动，尚未核实低维实际实现与论文完全一致，不标记为已复现。

## 第一项功能测试

```powershell
.venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.step_smoke --upstream third_party/step-official --device cpu --output runs/next_optimization/step_smoke_cpu_20261123a
```

先安装 `torch-ema==0.3`（包初始化间接导入VAE而需要它）。CPU测试通过：官方默认256宽、4层、8头预测器，5,804,546参数；输入obs[2,2,20]、历史[2,8,2]，输出[2,16,2]；一次合成MSE=1.505293369293213，反向梯度有限，AdamW更新后保存/严格重载输出逐值一致。结果与合成权重在上述run目录。该损失不是训练质量证据。

本地 CUDA 尝试返回 No CUDA GPUs are available，未生成成功结果。远端GPU测试命令（安装完成后）：

```bash
cd ~/storage2/projects/frpb_20261123
CUDA_VISIBLE_DEVICES=1 ~/storage2/frpb_env_20261123/bin/python -m reproductions.optimization.step_smoke --upstream ~/storage2/projects/step_official_20261123 --device cuda --output runs/next_optimization/step_smoke_gnode1_20261123a
```

下一步须完成环境及上述GPU测试、匹配公开EMA与demo哈希，再实现过去已执行动作的无泄漏数据构造、正常器共用和combined推理；不能把当前合成检查点用于正式评价。论文方法细节完整核对及扰动实现审计仍待完成。

## 后续实际进展（同日）

新增 `datasets/step_windows.py`，以控制时间t构造obs[t-1:t]、已执行动作[t-8:t-1]、完整目标[t-1:t+14]。缺失历史为归一化后的零，目标补齐位置有mask，不跨回合。6项unittest通过；逐项注入未来动作泄漏、错误起点填充值、目标mask错误等变异均被对应测试捕获，恢复后6项再次通过。锁定RTI路径后，原Fast DP三项测试也通过。

新增 `train/train_step_predictor.py`，复用官方Transformer、AdamW lr1e-4/wd1e-4、教师归一化，按回合划分训练/验证。首次真实数据CPU功能运行 `runs/next_optimization/step_realdata_cpu_20261123a`：batch4，两批训练、两批验证、1轮，MSE=7.9480357468/11.4241312432。数据哈希63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9；教师哈希8a8d19eda1185340d6f7983ff02eaba6e45a38222f82a34d53f0ab0e584459e2。此为冒烟，不是完成训练或收敛证据。

新增 `optimization/step_policy.py`，直接加载官方增强采样器、严格加载官方Transformer，保留原教师模型/正常器/动作下标1，改为已执行动作历史而非官方上一轮整计划反馈；这是明确的协议适配。初始化也走预测器，无DP100兜底。默认拒绝冒烟权重用于正式评价。速度感知扰动尚未实现，不声称完整论文复现。

`step_combined_smoke.py` 在真实demo观察上通过：C2、NFE2、预测器1次；两轮调用计数正确，显式重置推理种子及episode历史后输出逐值一致。结果 `runs/next_optimization/step_combined_cpu_20261123a/result.json`。

新增 `optimization/evaluate_student.py`，复用冻结evaluate/TimedPolicy/make_env，不改旧评估源码。`step_closedloop_cpu_smoke_20261123a`：旧开发seed13000000、batch1、CPU、300步，0分/失败、150次决策、NFE300、总模型调用450；墙钟17.7504秒，预测平均117.1656ms、P95 130.8836ms。使用仅两批训练的冒烟权重，**不能据此评判STEP训练后的质量，也不能与历史GPU Fast DP比较速度**。保留episodes.json/calls.csv/summary.json。

服务器官方源码已取得锁定HEAD。Python3.10缺contextlib.chdir/hashlib.file_digest，正式仓库评估需个人Python3.12环境；正在通过uv部署，未改冻结代码以绕开版本要求。

## 论文与发布代码差异门禁

已读取[论文方法3.2/3.3与附录A](https://arxiv.org/html/2602.08245v2)。表7为embedding128、cross-attention2块、batch64、warmup+cosine、100000次predictor迭代；发布低维默认256/4块/batch256。训练入口现显式记录width/blocks/history，并以128/2、batch64、历史16及warmup/cosine为默认；历史冒烟权重按其metadata恢复256/4/8，不能混用。

新小配置CPU冒烟 `step_paperconfig_cpu_smoke_20261123a` 两批训练/两批验证MSE0.8266393244/1.3210023717；`step_paperconfig_combined_20261123a`也通过NFE2、C2及reset检查。这不是大小模型优劣比较，两次初始化和历史配置不同。

关键未决：论文Algorithm1缓存整段计划，历史定义与当前C2已执行动作适配不同；论文正常状态无扰动，发布低维函数却使用scheduler.add_noise，调用set_timesteps(2)得到[50,0]。不能把“2次NFE”误写成“从原训练时间索引2启动”。对已下载低维policy/model源码搜索未找到velocity-aware perturbation实现。故当前标记为官方低维发布代码的功能适配，不是完整论文复现；正式训练前须冻结噪声/历史协议并分开对照。

闭环入口新增运行前launch.json（参数、commit、源码哈希、RUNNING/FAILED/VERIFIED），避免失败运行缺元数据。新入口验证复跑 `step_closedloop_cpu_smoke_20261123b`仍0分/300步，回合奖励与首次一致；CPU墙钟23.2447秒仅用于功能记录，不作为速度比较。
