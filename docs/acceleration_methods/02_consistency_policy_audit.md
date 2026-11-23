# Consistency Policy 审计 — PARTIAL / 正式策略 NOT_AVAILABLE

## 来源与版本

论文：**Consistency Policy: Accelerated Visuomotor Policies via Consistency Distillation**，RSS 2024。原文 https://arxiv.org/abs/2405.07503 。官方源码 https://github.com/Aaditya-Prasad/consistency-policy ，本次锁定 `eed0c465d3c1aa6dcf22f10e784df07dec06beac`；MIT，版权 Stanford Interactive Perception and Robot Learning Lab。源码保存在忽略目录 `third_party/consistency-official/`，未改上游。

源码与README核实（VERIFIED）：`train.py` 为Hydra入口；`teacher/edm_workspace.py`、`teacher/edm_policy.py` 是教师路径；`student/ctm_workspace.py`、`student/ctm_policy.py` 是一致性学生路径；`utils.get_policy` 与 `policy_wrapper.py` 为部署入口。提供Square示例配置 `configs/edm_square.yaml`、`configs/ctmp_square.yaml`，不是本项目Push-T已验证配置。README未提供可直接用于本项目低维Push-T的已验证checkpoint；预训练权重可用性标UNKNOWN，不声称全网不存在权重。

## 八个兼容问题

| 问题 | 结论与边界 |
|---|---|
| 在线DP100？ | 设计上不需要。CTM单步学生直接调用网络；`drop_teacher()`明确删除教师。正式在线0教师调用尚未在本项目实测。 |
| 重训教师？ | 按官方现成路径需要兼容EDM教师。本项目尚无经审计可用EDM教师；因此实际需要另训，或另行验证参数化转换，不能直接加载DDPM。 |
| 复用当前DP checkpoint？ | 不能直接当官方EDM/CTM教师使用，详见下表。最多复用数据、任务接口与正常器设计；不等于权重数学兼容。 |
| Push-T低维？ | 核心CTM U-Net可接受2维动作和40维条件，已做合成shape测试。完整policy是Robomimic hybrid/image类，可配置low_dim键，但本项目20维keypoint状态与Push-T runner/dataset适配未完成。 |
| 保留时域协议？ | horizon16、obs2可配置；本项目应保留动作索引1、未来15、C2/C8。官方包装器/形状路径未完成逐项对齐，不能宣称直接支持。 |
| 在线NFE？ | README默认single-step；student `chaining_steps=1`。理论1次学生网络；多步可配置。EDM教师Heun等solver的NFE不等于bins，不能写80 bins=80 calls。 |
| 与Fast DP区别？ | 真正的教师蒸馏/一致性轨迹映射，而非仅替换DDIM scheduler减少冻结U-Net迭代。需要新教师/学生训练。 |
| 成本？ | 本次仅CPU合成结构测试3.15秒、190850参数、1次optimizer更新，训练GPU小时0；正式EDM教师与蒸馏GPU小时/显存UNKNOWN，未训练有效策略不能用tiny模型成本估计最终成本。 |

## 与已有教师的实证不兼容

本次直接读取当前已验证 `checkpoints/cps_repro/pusht-train0-ema.ckpt` 的cfg：`input_dim=22`（action2+obs20 inpainting）、`global_cond_dim=None`、time embedding256、down_dims[256,512,1024]、horizon16、obs2、oa_step_convention=True。调度器是100步cosine DDPM，训练目标epsilon。

官方Square配置：time embedding128、down_dims[512,1024,2048]，sigma范围0.02–80，data_std0.5；学生CTM还有stop-time编码。`diffusion.py` 中EDM预条件 `c_skip=data_std²/(sigma²+data_std²)`、`c_out=sigma*data_std/sqrt(sigma²+data_std²)`、输入缩放及log(sigma)时间编码，与离散DDPM epsilon预测不同。`ctm_unet.py`条件维度包含timestep与stoptime，不能strict-load原U-Net即称蒸馏成立。官方README明确其DDIM baseline不能用于distillation。

因此当前选择：**B路径（先验证官方EDM教师，再蒸馏），尚未启动训练**。不自行发明DDPM→EDM近似损失，不将此作为一次训练成功。

## 实际最小运行

唯一短预算：CPU、batch2、horizon16/action2/global_cond40、官方CTMConditionalUnet1D缩小至time_embed32/down_dims[32,64]，合成MSE目标，**仅1次AdamW更新**。不是官方DSM/CTM蒸馏目标，不是数据训练，不是算法有效性证据。

VERIFIED：前向[2,16,2]、反向梯度有限、checkpoint保存/strict重载后输出逐值一致；torch2.11.0+cu128但device=CPU；参数190850、合成loss0.1311291、3.146秒。结果：`reports/acceleration_methods/consistency/core_smoke_result.json`；权重留在 `runs/acceleration_methods/consistency/core_smoke_20261123a/synthetic_core.pt`，不提交二进制。

实际完整policy import首次报缺robomimic；将本地已有robomimic-0.3.0加入PYTHONPATH后，错误定位到 `utils.py:11 import pytorch3d.transforms`。错误日志 `reports/acceleration_methods/consistency/full_policy_import.log`。没有以stub删除该依赖，也没有在共享服务器基础环境安装或替换依赖。

BLOCKED：当前完整policy环境缺pytorch3d；完整官方蒸馏损失、EDM教师加载、真实示范训练尚未运行。NOT_STARTED：训练正常器核对、在线教师调用instrumentation、统一策略接入、闭环冒烟与正式质量测试。正式评估必须标 **NOT_AVAILABLE**，不能用上述随机小网络结果补表。

## 可复现命令与后续门槛

```powershell
# 在仓库根目录，先保证主项目已有CPU torch/einops等依赖
$env:PYTHONPATH=(Resolve-Path .venv/cps-bc-rnn/Lib/site-packages).Path
.venv/cps-sdp/Scripts/python.exe -m reproductions.acceleration_methods.consistency_smoke --upstream third_party/consistency-official --output runs/acceleration_methods/consistency/NEW_UNIQUE_TAG
```

下一步应建立独立官方依赖环境，运行官方EDM训练loss并验证teacher闭环，再将同一teacher参数化用于CTM。用户预算仅允许每路线一次明确短程验证；本轮未使用GPU训练预算。任何有效训练须另存配置、数据划分、optimizer/scheduler/RNG与原始逐回合结果。不要把本次结构测试算作训练或闭环成功。
