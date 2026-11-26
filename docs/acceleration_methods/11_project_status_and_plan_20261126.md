# 项目进展与下一步执行规划（2026-11-26）

目标是成熟方法带来的真实速度—质量改进，不要求原创算法。本次只核对已有结果、并行检索和制定计划，没有启动新训练。

## 1. 当前可以交付什么

**Fast DP是当前证据最完整的成果。** 复用原DP EMA，改用DDIM10/20和任务特定C4/C8，不需要新训练、没有周期DP100刷新，但仍在线调用原U-Net。七个低维任务各一组公开权重、每任务50场景独立验证，达到当时工程筛选条件；不等于严格统计非劣性。模型每控制步耗时降低约80%–90%；整回合受仿真占比影响，不能同比例宣称。

|任务|Fast成功数|DP100成功数|冻结Fast配置|
|---|---:|---:|---|
|Push-T|29/50|31/50|DDIM20/C8|
|BlockPush|13/50|6/50|DDIM10/C4|
|Lift|50/50|50/50|DDIM10/C8|
|Can|49/50|48/50|DDIM10/C8|
|Square|49/50|49/50|DDIM10/C8|
|ToolHang|26/50|26/50|DDIM20/C8|
|Transport|43/50|44/50|DDIM20/C8|

来源：`reports/optimization/current_baseline.csv`、`docs/optimization/04_final_conclusion.md`、`07_seven_task_extension.md`。这些计时来自历史运行设备，不与3090的新eager数字直接算加速比。

New12保留为周期刷新对照；原RTI动作分块及后来的RTI复测没有成为更好替代。STEP完成1080→3000更新、轨迹审计、教师分歧与初始化对照，离线误差改善未稳定转成闭环收益；低噪声单因素修改失败，暂停常规训练。3000是训练更新数，STEP4是每次规划的U-Net调用数，两者无关。

最近3090同协议开发组（13600000–13600009、batch10、eager）为DP1007/10、New125/10、Fast20/C8 4/10、Fast20/C2 3/10、STEP4/3000 4/10、RTI/C1 1/10。这10场景已反复观察，不能当新独立验证。CP/OneDP/Flow仍无有效Push-T策略；模块测试不等于算法训练或闭环成功。

## 2. 推荐顺序与阶段门槛

### 阶段0：保护成果、固定素材留存（先做）

核对模型、示范数据、正常器、配置、源码和环境，生成SHA256清单。把既有视频、含内嵌视频的PPT、本地原始日志和服务器checkpoint做两份备份；只把小型索引、脚本和汇总提交Git。检查NFS可用空间与GPU占用，不假定之前空闲状态仍有效。

所有实验先写launch manifest和唯一run_id，失败运行也保存。先保证录像/轨迹采集不改变控制行为，不能事后补一个看起来成功的演示替代统计。

### 阶段1：冻结Fast DP的3090部署复测（第一优先级，无需训练）

保持EMA、DDIM预算、C、正常器不变，先比较eager与现有CUDA Graph入口，单独报告初始化/捕获、首决策、稳态、P50/P95/P99/max和整组墙钟。已有CUDA Graph不是新算法，本轮价值是确认3090上的可部署性能及行为一致性，不把其他设备旧计时挪来当新加速。

首先Push-T，再选择一个仿真较重任务。先固定观察验证，后同batch/seed闭环核验。若输出/状态变化导致质量问题，保留原路径。torch.compile及混合精度仅列备用，一次验证一项；它们不保证行为不变或在当前负载下有收益。

### 阶段2：DPM-Solver++少步求解（第一优先级的新算法候选，无需训练）

优先复用现有epsilon-DDPM checkpoint，比较成熟高阶求解器而非再训练一个新名字的网络。先审计官方实现、固定版本，在独立环境验证beta/时间索引、epsilon参数化、每个子步的inpainting、x0 clipping、动作索引1、C8和真实NFE。多步内部历史必须在一次新规划及episode reset时正确初始化。

本项目尚未实测DPM-Solver++，不能许诺优于DDIM。建议先只用Push-T，开发候选为DPM-Solver++10/20，搭配同C的DDIM10/20与DP100。每配置10个开发场景；先功能检查，累计候选不超过5个，拒绝无边界搜索。记录模型和仿真时间。若没有质量—成本收益，停止这条路径；UniPC作为次选，不同时铺开十几个求解器。

进入下一阶段的候选必须在同C下具备实际质量—成本优势；初步以质量差不超过DP100的5个百分点为筛选参考，但10回合每例即10个百分点，不能据此证明小差异。先扩展开发组，再冻结一个配置与权重，预注册独立50场景配对评价，必要时100；最终测试不得用于调参。

### 阶段3：真实验证与课程交付

如果新求解器有效，先扩展BlockPush，再决定是否扩七任务。若无新收益，继续采用Fast DP，不为了复杂度重开STEP。对现有Fast配置补第二组公开权重，能增强稳健性证据，但需与单权重历史结果分开，不能无记录地换权重制造提升。

Transport/ToolHang复用已有并行仿真实现，优先做交替重复与状态/动作一致性检查；环境创建成本单列。历史Transport首轮与反序结果差异大，不据一次好结果承诺整回合加速。

### 后备：确需在线零原U-Net时，再考虑Consistency

仅在目标明确升级为“独立一步学生”时投入该路线。先恢复官方独立Linux环境和真实EDM/CTM训练loss，再对低维Push-T数据、正常器、动作索引适配。EDM教师先通过小预算和闭环质量门槛，才蒸馏学生，教师成本单列；当前DDPM不能直接假装EDM。

OneDP等待可核实作者代码，FlowPolicy不为迁移而删除核心点云机制后仍声称完整复现。Progressive Distillation虽有作者实现，但其工程迁移/学生训练成本高于训练无关求解器，不作为当前主线。

本计划不自动启动超预算训练。若进入训练后备路线，仍遵守每路线先一次明确预算短程验证，再报告教师/学生成本和必要性。

## 3. 视频与数据必须如何保存

离线训练本身主要保留loss/LR/显存/耗时曲线；机器人视频来自固定checkpoint的闭环评估。不要把训练loss降低剪成控制成功的证据。

建议每run保留：

```text
run_id/
  manifest.json          # 方法、commit、环境、权重/数据/配置哈希、状态
  config.json
  checkpoints/           # initial/periodic/best/last；不覆盖
  training/loss.jsonl    # updates、验证执行前缀误差、LR、时间、显存
  evaluation/episodes.csv
  evaluation/calls.csv   # NFE、原U-Net/学生/完整DP100调用、同步耗时
  traces/                # 原始状态、动作、奖励、done、计划及实际时域
  videos/original_speed/
  videos/comparisons/
  covers/
  media_index.csv
  checksums.sha256
```

训练checkpoint保存模型、optimizer、scheduler、Python/NumPy/torch/CUDA RNG和AMP scaler（若使用）；有条件保存采样器与数据迭代位置。缺失内容必须标明，不声称精确续训。原示范、学生rollout、离线教师标签及聚合数据分开标注。

**正式batch的视频必须来自保持正式batch运行规则的取帧，而不是改成batch1重新控制。** 当前`--video-seed`是batch1演示入口，项目已发现成败翻转。新增正式batch取帧功能前，固定权重/seed/batch做录像开关对照，核对状态、动作、奖励及done；录像器不得多调用策略、重新seed或消耗策略RNG。

性能运行与录像运行分开。含渲染/编码的墙钟不放入模型性能表。若只能做batch1录像，明确标`batch1 demonstration`；若只能依据观察向量画轨迹，不冒充完整物理状态重放。

每个里程碑使用同一组预选开发场景，保留成功、失败、退化和翻转案例；没有成功就如实保留。保存原速MP4、同帧率原速并排MP4及封面PNG；额外加速版标playback_rate，不取代原速文件。视频中可叠加控制步、奖励、NFE及模型时间，但不能混淆控制时间与机器计算墙钟。

media_index至少包含：方法、checkpoint哈希、commit、seed、推理seed、batch和槽位、C/NFE、FPS、取帧间隔、播放倍率、首次成功步、分数/成败、视频/轨迹/episodes/calls路径、视频哈希及录像开关一致性结论。大文件放项目或个人存储，以小索引入Git，并保留第二份备份；公共模型/数据优先复用，不能把GitHub上的无视频PPT当作视频已备份。

## 4. 本轮证据与未验证边界

现有成果依据README、`reports/optimization/current_baseline.csv`、`reports/acceleration_methods/benchmark_metrics.csv`及四轮STEP报告。公开方法检索见[10_next_step_research_20261126.md](10_next_step_research_20261126.md)。

- [DPM-Solver作者代码](https://github.com/LuChengTHU/dpm-solver)：支持离散噪声预测模型的求解路径；不代表本项目机器人闭环已受益。
- [Diffusers求解器文档](https://huggingface.co/docs/diffusers/api/schedulers/multistep_dpm_solver)：需核对项目锁定版本，而非直接套最新API。
- [PyTorch性能指南](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)：部署优化的官方依据；实际收益依赖硬件和负载。
- [Consistency官方训练说明](https://github.com/Aaditya-Prasad/consistency-policy#training)：教师/学生训练路径必须分别验证。

截至本文件生成：进展核对和并行研究已完成；本计划中的新部署比较、新求解器、正式batch录像功能和新独立测试均为NOT_STARTED，不能当作已经完成的改进。
