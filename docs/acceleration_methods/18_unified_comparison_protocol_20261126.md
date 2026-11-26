# 统一比较与操作视频协议（2026-11-26）

状态：VERIFIED 为本地资产核查；PARTIAL 为待执行的统一评测。本文没有运行GPU实验、没有改动评估器或历史结果。已阅读根目录 PROJECT_MEMORY.md；原始150回合RTI研究、七任务50场景开发结果与本轮Push-T batch10不得合并统计。

## 当前可以核实的比较

`reports/acceleration_methods/benchmark_metrics.csv`已有方法汇总、Wilson区间、实际动作摊分耗时、决策P50/P95/P99/最大值、累计模型时间、墙钟、原U-Net调用、完整DP100次数、显存及来源文件。`per_scenario_results.csv`保留逐场景数据；`metric_definitions.json`明确该表为GPU1、eager、batch10、13600000–13600009开发场景。

该组DP100为7/10，不应误用旧STEP试验的5/10；New12为5/10、Fast20/C8为4/10、Fast20/C2为3/10、STEP4/3000为4/10、RTI为1/10。不同批次记录的延迟不同：例如本表Fast/C8 P95为211.30ms，round4为208.30ms，最新GPU0复测为235.675ms；三者都保留来源，不拼成一条“最佳结果”。

最新MIP来源为`docs/acceleration_methods/14_mip_pilot_results_20261126.md`及`reports/acceleration_methods/mip/mip_c8_20261126a/`：同GPU0复测Fast/C8为4/10、0.908329、235.675ms；MIP/C8为1/10、0.645733、24.094ms；DDIM2/C8为0/10；MIP/C2为1/10。只能表述为较低延迟但当前质量下降，尚未形成对Fast的Pareto支配。两者网络参数量不同，同NFE不代表同FLOPs。

## 哪些结果可以复用

|资产|可直接复用的用途|不能复用的用途/需要新跑的情况|
|---|---|---|
|旧70回合：`reports/next_optimization/pilot_compare_20261123a`|历史功能/失败诊断，保留原CPU/GPU、C和种子协议|不能合并为136组配对结果或独立测试；不能与本轮时延算加速比|
|第三轮80回合：`round3_20261123/checkpoint_dev136_20261123a`|相同136开发组的checkpoint质量变化与逐场景翻转|不是80个独立场景；不能与第四轮重复回合叠加样本量|
|第四轮六配置：`round4_20261123/round4_paired136_20261123a`|STEP1080/3000、Fast C2/C8、New12、低噪声负结果的开发质量与轨迹诊断|记录开/关共120回合不是120个独立场景；只用capture_off计时|
|`baselines/baselines_20261123a`|DP100、New12、Fast、STEP、RTI完整136组质量；明确GPU1计时的历史总表|与最新GPU0新模型的直接时延优越性最好同卡复测；并发负载/环境变更时必须重测时延|
|MIP最新GPU0及同轮Fast/DDIM2|目前最直接的C8开发比较|不得称最终独立评测或完整预算收敛结果|

以上复用以checkpoint、正常器、源码、batch槽位与推理seed一致为条件。旧70与80只是运行次数，不能据此推导种子列表；新评测前应从各`episodes.json`、`launch.json`和split manifests生成已使用种子并集。136组已反复观察，仅开发用途。13200000、13200001、13200026、13200040和13000000等已有视频场景亦已观察。

## 下一张统一表的最少字段

使用三个关联表，不将路径和视频信息重复塞入所有决策行。

1. `runs.csv`：run_id、method/version、status、scope、git_commit+dirty_source_hash、official_commit、checkpoint_sha256、normalizer_sha256、data/split_sha256、config_sha256、task、obs/action/prediction_horizon、first_action_index、C、max_steps、success_rule、batch及分组槽位顺序、inference_seed_rule、GPU型号及卡号、Torch/CUDA、dtype、eager/graph、environment_hash、timing_scope、source_directory。
2. `episodes.csv`：run_id、episode_id、scene_seed、batch_slot、success、score、steps、first_success_step、model_ms累计、actual_executed_actions、决策次数、NFE、original_unet_calls、student_calls、full_dp100_plans、trajectory_path/hash。失败机制没有轨迹证据填UNKNOWN。
3. `media.csv`：media_id、run_id、scene_seed、batch_slot、video_path/hash、cover_path、fps、原速/倍速、帧范围和控制步范围、success/score、trajectory_path/hash、capture_run_id、统计run_id、parity_report、行为一致性状态、用途（仿真演示/运行操作）。

汇总由calls和episodes计算成功率+Wilson区间、配对成功Win/Loss、配对得分差、决策P50/P95/P99/最大值、累计模型ms/实际控制数、整组墙钟、峰值显存、训练GPU小时。模型时间包含同步适配IO；`wall-model`只能称其余开销，不能冒充单独测量的仿真时间。决策延迟为整个batch调用，摊分ms/control才除以全批实际动作数。另列first-call，不能为了漂亮结果删掉首次刷新峰值。

## 必须冻结的公平性条件

保持20维关键点输入、历史2、预测16、动作索引1、300控制步、原成功判据、原正常器及环境实现。主表分C8与C2；新模型优先匹配Fast同C，另保留各方法最佳C的跨预算Pareto。保持batch10相同槽位顺序及统一随机性规则，不声称不同算法消耗相同随机轨迹。在线完整DP100、原U-Net和新学生调用分开记；未有效复现方法NOT_AVAILABLE且指标为空。

新模型通过接口测试后先136开发筛选；配置及权重冻结后，审计全部已用种子，再预注册50个新种子，按固定10组batch10运行所有入选方法。新独立组必须新跑所有基线，不能拿旧136成功率替代。不得在看独立组后调参；新模型选择仅用验证/开发。资源允许时同GPU依次评测，记录其他作业负载；视频另跑并证明行为一致，不拿录像时延覆盖无录像统计。

## 已有视频与需要补齐的素材

VERIFIED：本地MIP有13600000成功、13600001失败、13600004低分失败三条10fps原速MP4和封面，位于`runs/acceleration_methods/mip/mip_c8_20261126a_best_eval_b/media/`。`media_index_verified.json`有SHA256、batch10、slot、C8、NFE2和checkpoint哈希；数值审计状态/动作/done完全一致，奖励允许1e-12，原bytewise失败记录保留。可直接展示其对应统计结果。

旧DP/Fast视频存在于`runs/optimization/evaluate/videos_flip*_20261122a/`，场景13200001/26/40；13200000比较视频存在于`video_review_20261121a/`；13000000下有ACT/BC-RNN/SDP和三方法视频。它们可作注明历史协议的说明素材，不能与MIP136组拼成“同场景同时比较”。现有本地MP4清单未发现136组DP/Fast/New12/STEP录像，因此这四者如需与MIP同场景并排，必须在正式batch10中重录相应槽位并做轨迹一致性审计。

建议最终素材选择预先指定的同一成功/失败场景各一组，另外展示完整结果表，避免仅展示各方法最漂亮案例。原速控制时间画面与实际推理耗时图分开：视频10fps不代表真实计算吞吐。成功后冻结末帧并标注结束控制步，不能补动作。现有MP4都是仿真运行结果，未核实存在完整“从终端加载模型到输出结果”的操作录像；如果交付要求操作视频，应另录清楚的命令、checkpoint标识、运行输出与报告打开过程，隐藏私钥/token，不把仿真MP4称操作录屏。

## 一个可执行的后续候选

只推荐同一作者框架的PSD作为MIP之外的受控方法对照，避免又建立一套仿真系统。[官方代码](https://github.com/simchowitzlabpublic/much-ado-about-noising)、[20维Push-T配置](https://github.com/simchowitzlabpublic/much-ado-about-noising/blob/main/examples/configs/task/pusht_keypoint.yaml)、[训练入口](https://github.com/simchowitzlabpublic/much-ado-about-noising/blob/main/examples/train_pusht.py)、[PSD损失](https://github.com/simchowitzlabpublic/much-ado-about-noising/blob/main/mip/losses.py)。源码PSD将flow matching与同网络单跳/两跳自一致性训练结合，不要求独立预训练EDM教师；部署为新flow模型，无原DP U-Net在线调用。它改变训练目标及生成机制，超出修改solver步数。当前DDPM权重不能直接视为兼容初始化，训练成本与闭环效果UNKNOWN；先核查现有train_mip是否真正暴露并正确实现PSD配置，再做独立短预算前反向/保存重载，不把换loss名称等同有效复现。作者原生评估成功口径不同，必须接本项目冻结评估器。此处没有新增训练授权执行或性能主张。

## 交付边界

README最终区分已验证成果、失败探索、未完成路线，并链接真实CSV、协议与视频。训练checkpoint及大型轨迹保持外部存储清单和哈希；Git提交小型代码/配置/报告，不加入半下载checkpoint、私钥或大型无关二进制。当前协议文档是准备工作，不能写成已完成新的统一独立验证。
