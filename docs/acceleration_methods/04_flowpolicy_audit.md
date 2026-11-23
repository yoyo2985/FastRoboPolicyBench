# FlowPolicy 审计与真实功能验证

状态：官方策略模块功能 VERIFIED；Push-T state 迁移 BLOCKED；统一闭环 NOT_AVAILABLE。没有正式训练或质量结论。

## 锁定来源

- 论文：FlowPolicy: Enabling Fast and Robust 3D Flow-based Policy via Consistency Flow Matching for Robot Manipulation，AAAI 2025（arXiv 2412.04987，2024预印本）。[作者仓库](https://github.com/zql-kk/FlowPolicy)。
- 官方commit `86d10c14972b4eab083abec9026749c340f8e5ed`；本地稀疏检出 `third_party/flowpolicy-code`，读取FlowPolicy/scripts及根README/install/LICENSE。未修改官方跟踪源码。
- 根MIT License Copyright2025 zql-kk；继承的losses.py/models.utils有Google Apache-2.0声明，复用应保留各文件声明。
- README提供Adroit/Metaworld演示生成、训练和eval脚本。稀疏源码未找到Push-T配置或预训练checkpoint；是否在其他外部渠道提供权重为UNKNOWN，不能把未找到说成全球不存在。
- 后续完整clone也完成，同commit；包含 `third_party/VRL3/vrl3_ckpts/vrl3_{relocate,pen,hammer,door}.pt`，这是生成Adroit演示的专家权重，不是训练完成的FlowPolicy权重；没有将其作为本项目DP教师或Push-T模型加载。

## 八项兼容结论

|问题|结论与状态|
|---|---|
|在线DP100|不需要，VERIFIED：predict_action从高斯动作初始化，执行CFM速度场Euler更新，没有扩散教师调用。|
|教师重训|官方compute_loss直接在demonstration动作与高斯噪声间采样直线轨迹，不需要EDM/DDPM教师，VERIFIED。需要训练新的FlowPolicy本身。|
|复用现有DP checkpoint|不能直接复用，VERIFIED：当前epsilon DDPM预测目标与CFM速度场/一致性目标不同，且pointcloud encoder与global condition架构不同。不能因为U-Net命名相同就加载并认定兼容。|
|Push-T低维输入|不能直接支持，VERIFIED：FlowPolicyEncoder强制访问point_cloud与agent_pos；predict_action/compute_loss也显式处理point_cloud。当前20维keypoint/state数据没有原生3D点云。|
|保留预测范围/控制|构造器允许horizon16、obs2、action2及C2，CPU模块已验证输出[2,2,2]；官方默认horizon4/n_action_steps4且从To-1取动作，完整默认动作长度存在边界需审计。Push-T horizon可以配置但不代表环境迁移已完成。|
|规划NFE|num_inference_step默认1：一次velocity U-Net前向，加一次观测编码；训练compute_loss使用t/r两次velocity前向。此为源码核实，不是闭环计时结果。|
|区别于Fast DP|训练一致性流匹配速度场，部署少次Euler流更新；不是原扩散checkpoint换DDIM预算。|
|成本|新数据/模型训练、3D编码器和原环境恢复成本高于RTI。正式训练GPU小时/显存UNKNOWN；本轮仅CPU一次更新，预算<=1更新、<=1分钟，实际2.766秒。|

## 源码机制

`FlowPolicy/flow_policy_3d/policy/flowpolicy.py`：encoder将point cloud与agent_pos编码为global_cond，速度U-Net建模动作序列。compute_loss用同一高斯a0构造xt与xr，比较分段Euler终点，并加速度一致性约束；没有本项目DP教师。推理sigma_var0、num_inference_step1，执行一轮模型更新后反归一化，动作切片start=n_obs_steps-1。

`model/vision/pointnet_extractor.py`：FlowPolicyEncoder不可省略point_cloud；只把20维state接入agent_pos并伪造点云会改变观测任务，不能称完整复现。替换encoder为state-only可构成另一个明确标注的CFM适配实验，但应先单独审计和训练，不能删除3D机制后继续声称官方完整FlowPolicy。

官方安装README以Python3.8、CUDA11.7、MuJoCo2.1/mujoco-py/gym0.21、Metaworld/Adroit、pytorch3d为环境。当前Linux3.12项目不具备该完整环境。train_policy.sh还硬编码`/data/code/FlowPolicy/FlowPolicy`、gpu_id=${0}；数据配置绝对zarr路径需要修改配置，原脚本不能直接照抄运行。

## 实际运行证据

运行 `reproductions/acceleration_methods/flowpolicy_smoke.py`，直接调用官方FlowPolicy类和compute_loss/predict_action，不复制或近似损失。保留点云encoder、条件U-Net及分段一致性损失；只缩小网络宽度至down_dims32/64、embedding32、pointcloud32点和batch2，以符合一次CPU功能预算。horizon16、obs2、action2、C2。没有伪装成真实Push-T数据。

- 初次调用普通dict shape_meta失败：dict_apply递归使列表被当元数据访问。官方Hydra路径提供DictConfig；包装脚本改为OmegaConf.create，官方源码不变。初次失败日志保留。
- 唯一完成的训练更新：991225参数，MSE式CFM loss `0.0001953686005435884`；前向/反向/AdamW一步、输出shape[2,2,2]且有限、checkpoint严格重载后同随机种子输出逐值一致。
- 输出在 `runs/acceleration_methods/flowpolicy/cpu_smoke_20261123b/`；合成checkpoint仅功能验证，不可用于正式闭环评价。小结果已复制至 `reports/acceleration_methods/flowpolicy/smoke_result.json`，失败记录`initial_shape_config_failure.json`。
- 使用现有本地隔离venv，没有修改共享服务器环境或启动GPU训练。完整官方独立仿真环境、真实示范训练、Push-T策略接入及闭环均NOT_STARTED/BLOCKED，不以随机网络补统一评测表。
- 本次CPU运行环境：Python3.12.7，torch2.11.0+cu128（device=CPU），以cps-sdp隔离环境加cps-bc-rnn共享依赖路径执行。不是官方Python3.8/MuJoCo环境。

## 复现命令

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/zql-kk/FlowPolicy third_party/flowpolicy-code
git -C third_party/flowpolicy-code sparse-checkout set FlowPolicy scripts
git -C third_party/flowpolicy-code rev-parse HEAD
$env:PYTHONPATH=(Resolve-Path .venv/cps-bc-rnn/Lib/site-packages).Path
.venv/cps-sdp/Scripts/python.exe -m reproductions.acceleration_methods.flowpolicy_smoke --upstream third_party/flowpolicy-code --output runs/acceleration_methods/flowpolicy/NEW_UNIQUE_TAG
```

必须核对锁定commit。完整仿真应按官方install.md另建环境，不能把当前CPU张量检查标成官方环境已恢复。建议本轮在此停止FlowPolicy的Push-T迁移，优先RTI及兼容原教师的蒸馏路线；这不是方法性能负结论，而是输入与框架迁移成本判断。
