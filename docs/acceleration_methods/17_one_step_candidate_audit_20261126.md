# 一步生成候选只读审计（2026-11-26）

**选择：父流程PSD之后，仅保留同框架MF（Mean Flow）为下一项一步候选。** 本文未运行训练、未修改共享环境或核心实现。源码可用性VERIFIED；本项目MF算法效果NOT_STARTED。不能把同库提供实现称为原MeanFlow论文作者亲自发布的机器人复现，也不能把它与FlowPolicy混名。

## 锁定来源

作者框架：[*Much Ado About Noising: Dispelling the Myths of Generative Robotic Control*](https://github.com/simchowitzlabpublic/much-ado-about-noising)，本地 `third_party/mip-9f28318`，实际Git HEAD `9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4`，MIT。该作者代码明确列出PSD/LSD/ESD/MF；README同时警告依赖升级和清理后的结果可能不精确复现论文数字。因此这里只核实代码机制，不引用论文成功率作为本项目结果。

## 为什么MF比重新恢复原CP更低成本

原[Consistency Policy](https://github.com/Aaditya-Prasad/consistency-policy)核心机制是EDM教师+CTM/DSM蒸馏；不能把当前22维inpainting epsilon-DDPM当EDM checkpoint。已有最小结构测试不是官方蒸馏。完整Push-T路径仍需：独立环境解决完整policy依赖、建立low_dim shape_meta/dataset、训练并验证EDM教师、再运行官方CTM与DSM真实目标。这些核心步骤不能删掉后仍称CP复现。

可保留原CP核心的最低成本路径是先用官方Square真实数据小批次验证EDM和CTM真实loss，再迁移20维Push-T low_dim；须单列教师训练与蒸馏成本。本轮未核实可直接用的Push-T低维EDM预训练模型。已有CP `02_consistency_policy_audit.md` 的PARTIAL/NOT_AVAILABLE状态不变。

相较之下，父流程已经接入的MIP数据/网络/训练框架原生有MF目标，MF无需外部EDM教师，无需把原DDPM进行未经验证的参数化转换。其机制是训练流映射及导数一致性，再用一次流映射生成整段动作；属于新训练目标和一步生成模型，不是把DDIM-20改成DDIM-1。

## 三个同框架目标的真实源码区别

|目标|实际源码|保留的核心|工程风险|本轮选择|
|---|---|---|---|---|
|LSD|`mip/losses.py:lsd_loss`|flow matching + `flow_map.jvp_t`，终点速度无stopgrad|反传穿过导数路径；文档明确只支持可微网络|不并列投入|
|ESD|`mip/losses.py:esd_loss`|flow matching + `jvp_s` + `jvp_x`，终点速度stopgrad|两种JVP及网络算子支持；尚无本项目运行证据|不并列投入|
|MF|`mip/losses.py:mf_loss`|flow matching + 对流映射起始时间的导数约束；JVP切向使用插值路径速度，`jvp_x`在no_grad块内|仍需验证JVP/反向与EMA保存恢复；不能声称训练便宜|唯一备选|

`mip/flow_map.py:forward` 实际调用一次 `self.net(xs,s,t,label)`，返回 `xs+(t-s)*f_xst`。JVP通过`torch.func.jvp`与`vmap`实现；不得改成普通MSE再贴MF名称。

`mip/samplers.py:get_sampler` 将MF送入`flow_map_sampler`；`num_steps=1`时只有一次flow_map/net调用。注意`get_default_step_list`仍列[9,3,1]，默认评估可能同时产生多步结果；最终宣称“一步”时必须选择并instrument实际1步，不把9步成绩当1步。encoder成本应单列，神经网络调用计数不能只报policy主网络而隐去编码器。

## 与当前Push-T最关键的协议门禁

作者已经提供 `examples/configs/task/pusht_keypoint.yaml`，`obs_dim=20`，即9关键点18值+agent_pos2。`examples/train_pusht.py`训练分支`obs_type==keypoint`及评估分支均已支持；评估把18维关键点与2维agent位置分别正常化。

**不能采用默认 `pusht_state.yaml` 后直接声称同观察对照**：该配置是5维agent/block pose，与本项目20维keypoint不同。MF应复用父流程PSD最终验证的keypoint适配、划分、正常器与执行接口，而不是新增第二套读取器。

`pusht_base.yaml` 原配置horizon16、obs_steps2、act_steps8、max_episode_steps300、num_envs20、val_dataset_percentage0。现有项目未来动作首索引1、正式batch10，以及非零训练/验证划分必须逐项对齐；尤其不能继承作者默认无验证划分后，用正式测试选checkpoint。旧DP正常器与作者分字段正常器未证明等价，需要同输入数值核查，不应假定相同。

## 作者默认预算及本项目门槛

来源 `examples/configs/optimization/default.yaml`：**300000 gradient_steps，batch1024，lr1e-4，weight_decay1e-5，warmup_ratio0.2，rampup_ratio0.5，grad_clip10，EMA0.995，loss_scale0.1，discrete_dt0.01，num_steps1，sample_mode=zero**。这些是源码默认值，不等同于每个论文实验最终预算，更不是本项目已获效果。最终成本需实测。

`network/chiunet.yaml`为model_dim128、timestep_embed128、dim_mult[1,2,2]、kernel5、global observation conditioning。`sample_mode=zero`是确定性起点；若换stochastic必须另存配置，不能悄悄归到相同实验。

建议门槛（工程建议，不是已执行）：

1. 父流程PSD先跑通并固定20维keypoint接口；MF只切换官方loss_type，保留JVP。
2. 一次明确预算≤100 updates的真MF目标检查，记录flow_loss/mf_term、有限梯度、时间与峰值显存；保存/加载输出一致，NN hook证实一次主网络前向。
3. 通过后一次短程筛选预算（例如3000 updates或10 GPU分钟，先到为止），EMA checkpoint与验证前缀/整段误差单列，实际样本数与作者300000步差距明确记录。此阶段不能声称完整复现。
4. 在已观察开发场景13600000–13600009、batch10，以同C2及原Fast C8分别比较。未形成质量—实际延迟收益则停止MF，不再同时追加LSD/ESD。
5. 只有质量过关再扩大预算、冻结配置并做独立配对验证。视频和训练曲线保留checkpoint哈希、seed、batch、C、实际NFE；视频batch1不能替代batch10统计。

候选命令仅作配置入口示意，**未执行**：

```bash
uv run examples/train_pusht.py task=pusht_keypoint network=chiunet \
  optimization.loss_type=mf optimization.num_steps=1 \
  optimization.gradient_steps=100 optimization.batch_size=64 \
  optimization.auto_resume=false log.wandb_mode=disabled
```

以上命令仍是作者环境与数据协议；公平接入本项目应以父流程已验证的PSD adapter为准，不能直接拿作者num_envs20、val_ratio0结果与本项目冻结baseline计算改善比例。

## 状态

VERIFIED：源码存在、官方Push-T keypoint分支、三类loss和一步sampler调用结构、默认预算。

PARTIAL：预期复用父流程PSD数据/评估集成；未运行MF JVP与loss。

NOT_STARTED：MF真实训练、闭环、教师调用计数实测、独立验证。

本轮无新实验结果；候选尚未替代Fast DP或证明比PSD更好。
