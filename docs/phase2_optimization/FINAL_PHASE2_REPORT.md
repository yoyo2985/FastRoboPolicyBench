# 第二阶段研究总结（2026-11-30）

**科学结果状态：VERIFIED合法1200回合；附件验收状态：VERIFIED_ATTACHMENTS。**
本阶段没有新增全任务通用Pareto改进。Push-T DDIM10大幅降低实测计算成本，但未通过预注册质量非劣；Transport固定DDIM10在本轮单权重50环境通过非劣，端到端墙钟减少约7.46%；Lift经验bootstrap退化须限定，其他跨任务未通过。
原F1200加100工程修复共实际1300测试回合，其中旧Block100保留但排除严格配对；合法接受集合为原1100加修复100，不增加独立场景。
图表、视频、九CSV和最终二进制快照仍需主协调代理完成附件验收；不以绘图兼容问题否定已通过的冻结统计，也不提前声称附件完整。

冻结运行源码fa787b7，实际候选与作业清单由主协调代理校验。

## 证据范围与计数

- 开发：恢复快照234个DONE运行、4088个完整回合。
- 特权诊断：E600分支，包含120截断及480完整尾部分支，新增常规完整策略回合0。
- 冻结测试：合法1200已通过多清单collection核验，原1100加Block修复100。旧Block100保留、严格配对拒绝。
- 附件待验收：最终图目录、九CSV、六类媒体与binarysnapshot_B。冻结集合和统计已完成。
- 同步目录副本、训练更新、微基准、录像回放、CPU样例不重复计回合。

来源：[开发清点](../../reports/phase2_optimization/recovered_snapshot_20261130a/census/progress.json)、[开发预算表](../../reports/phase2_optimization/recovered_snapshot_20261130a/census/budget_actual.csv)、[Push科学审查](../../reports/phase2_optimization/F_pusht_local_analysis_20261130a/scientific_review.md)、[cross局部审查](../../reports/phase2_optimization/F_cross_local_analysis_20261130a/scientific_review_first3.md)。

## 1. 本阶段实际完成哪些工作？

完成高阶采样器适配、非均匀时间步更新、自适应NFE与Chunk及联合AFDP。
完成Flow短训、项目渐进蒸馏、学生状态聚合与共同后端对照。
完成GPU后端闭环、真实权重微基准、异步控制原型和batch扩展。
完成候选重播和完整尾部Oracle诊断，按预设门槛停止评分器扩训。
在测试前冻结四方法，学生共同FP32质量gate失败后未替换种子或后端绕过门槛。
历史基线、失败配置、原始日志和二进制产物保留，不覆盖旧结论。
详见[仓库审计](00_repository_audit.md)、[复现入口](08_reproduction_and_artifacts.md)。

## 2. 新增多少闭环评估回合？

| 方向 | 完整开发回合 | 范围 |
| --- | ---: | --- |
| B1 | 660 | 求解器/裁剪筛选 |
| B2 | 320 | 时间步分布 |
| B3 | 600 | 动态NFE及匹配对照 |
| B4 | 760 | Chunk、联合控制及预算匹配 |
| C1 | 340 | ODE筛选与Flow训练评估 |
| C2 | 180 | 蒸馏、训练seed与共同网格检查 |
| C3 | 80 | 匹配初始化及混合比例 |
| D1 | 320 | 后端闭环；微基准不另算 |
| D2 | 440 | 异步、年龄、执行节奏 |
| D3 | 368 | batch与接口补跑 |
| Stage0 | 20 | 基线核验 |
| 合计 | 4088 | 不含E特权分支与F |

原冻结测试1200均已正常执行；严格配对审查拒绝其中旧Block100，额外同配置修复复跑100。
总实际执行为4088开发+1300测试=5388，其中旧Block100保留但配对拒绝，最终接受1200测试回合。修复复跑仍是原50场景，不能称新增独立场景。
原5920为可按门控调整的计划规模；不为凑数扩充明确失败路线。
合法F1200覆盖已通过，方向内实际为5268，对原12方向计划5920少652；另有Stage0核验20，总完整回合为5288，简单总数差632。后者不能称方向预算剩余632，因为Stage0不在原12方向预算内。该计数已由合法collection与训练/开发审计分列核对。

## 3. 哪些方法成功实现，哪些受阻？

B1/B2实现可运行，但原高阶适配多数失败，非均匀网格无稳定优势。
B3/B4可闭环，开发点估计存在差异但匹配预算证据不支持泛化优势。
C1/C2/C3真实训练成功不等于策略质量成功；学生未通过共同FP32门槛。
D1早期Flow接口和Graph失败保留，后续新目录补跑与纯推理审查分列。
D2已实现后台推理与年龄记录，不是硬实时控制器。
E未证明短时代理排序有效，因此没有评分器训练或评分器完整策略成绩。
四项跨任务已完成，Block工程修复集合已接受，最终B统计已统一。

## 4. 哪种求解器适合当前扩散策略？

统一首10开发场景中，DDIM4/6/8/10/15/20成功2/4/4/6/5/4次。
原DPM++六配置均0/10，UniPC/DEIS适配亦未形成质量候选。
DPM++4动作严重超范围是异常证据，不是所有失败唯一根因证明。
额外有界投影6/10/20成功2/2/1次，未匹配DDIM。
积分终点、裁剪与依赖版本不同，不能将速度差全部归因阶数。
当前支持保留DDIM；不宣称理论最优或所有权重/任务普适最优。
来源：[B1报告](B1_high_order_solvers.md)、[实测曲线](../../reports/phase2_optimization/newfinal_readable_B1_20261129a/source.json)。

## 5. 时间步分布优化是否有效？

320开发回合覆盖legacy/full端点、uniform/quadratic/cosine/logSNR、NFE6/10。
legacy uniform10为14/20，full uniform6为11/20，legacy uniform6为10/20。
非均匀网格未显示稳定超过uniform10的证据。
实现使用实际相邻alpha更新，避免历史DDIM固定stride仅换数组的错误。
full同时改变噪声起点范围，不能把结果全部归于网格密度。
尚无完整高质量教师前缀标注支持噪声阶段因果解释。
来源：[B2报告](B2_timestep_optimization.md)。

## 6. 自适应NFE是否优于固定预算？

状态门控对固定19次开发差+7.5pp，环境聚类CI[-10,+25]pp。
提前退出.10平均NFE7.724，对照固定8为8.000。
成功20/40对22/40，P95为128.43对78.91ms。
差−5pp，开发环境聚类CI[-25,+15]pp，不支持等预算综合增益。
收敛检测同步和路径成本进入实际计时，平均NFE下降不保证P95下降。
来源：[B3报告](B3_adaptive_nfe.md)。

## 7. 自适应Chunk是否优于固定长度？

实现状态、计划与中断机制，并比较固定C2/C4/C8。
Chunk改变反馈频率，不能当相同控制条件只比较一项质量数字。
缓存调用NFE0有效；实际终止可能少执行提供动作，offered与executed分开。
现有开发匹配对照不支持稳定的单独Chunk优势。
联合控制需要实际每控制时域预算和独立测试另行判断。
来源：[B4报告](B4_adaptive_chunking.md)。

## 8. 联合AFDP是否形成新Pareto候选？

开发AFDP25/40对固定C4/NFE14为20/40，差+12.5pp，CI[-7.5,+32.5]pp。
NFE/批组控制步3.560对3.500，约多1.71%，是近似而非完全匹配。
P95为183.45对131.51ms，墙钟48.731对48.873s，没有全面Pareto改善。
冻结Push-T AFDP105/200对Fast103/200，差+1pp。
环境CI[-8,+10]pp，block10CI[-7.5,+9.5]pp，预注册非劣失败。
其P95、墙钟及分摊成本也高于Fast，不能称新增综合优化成果。
批共享MAX使控制器决策相关，主判断必须保留批组依赖。
来源：[B4](B4_adaptive_chunking.md)、[Push配对表](../../reports/phase2_optimization/F_pusht_local_analysis_20261130a/vs_fast20/statistical_analysis.csv)。

## 9. Flow优化后闭环质量更好吗？

未加权与前缀4倍各10000更新，开发成功4/20与3/20。
最优验证MSE0.0182109对0.0163167，改善没有变成成功数收益。
记录训练循环608.726s、633.034s；这不是kernel纯时间。
低维Flow适配不是点云FlowPolicy完整复现。
不凭loss下降扩大长训或种子数量；需先有明确闭环机制证据。
来源：[C1报告](C1_flow_optimization.md)。

## 10. 渐进蒸馏继承教师能力吗？

采用有界两步终点匹配，20→10→5各1000更新，是项目适配。
原入口十步10/20、五步5/20；五步压缩gate失败。
训练seed123/2027十步复测8/20、11/20，预先选定42不变。
共同FP32精确网格：十步学生6/20对原权重11/20，五步4/20对6/20。
十步P95为99.97对94.66ms，额外训练未换来稳定闭环质量或延迟收益。
学生未进入F，不用旧默认TF32入口或另一训练seed规避门槛。
来源：[C2报告](C2_progressive_distillation.md)、[训练成本消融](../../reports/phase2_optimization/C2_cost_20261129b/source.json)。

## 11. 学生状态再训练缓解偏移吗？

256开发状态由实际轨迹和历史帧核查，教师Fast20计划与分歧记录可追溯。
匹配同初始化基线8/20，混合.1/.25/.5成功5/5/4。
.1均分0.928820虽高于基线0.871952，不能代替成功率主指标。
教师不是完美恢复Oracle，PCA/最近邻仅描述状态分布，不证明因果。
不支持已解决偏移，也不能据一次失败否定所有数据聚合方法。
来源：[C3报告](C3_student_state_retraining.md)。

## 12. GPU优化实际降低多少延迟？

D1完成320闭环回合，另16项纯推理微基准新增0回合。
每项首预测1次、热身6次、稳态20次，NFE10，输入固定。
Flow graph微基准稳态P95约32.02ms，graph+TF32约15.35ms，不等于闭环表现。
Fast/Flow compile首预测约49.04s/36.52s，必须展示一次性成本。
普通graph动作误差0；混合精度/compile误差须与闭环gate分开。
VERIFIED_INFERENCE_ONLY不等于所有后端数值等价或质量过关。
最终Push共同后端实际延迟见下表，不能与微基准混成一次测量。
来源：[D1报告](D1_gpu_inference_optimization.md)。

## 13. 异步控制是否改善实时性？

D2共440开发回合，记录后台预算、观察年龄、实际wall事件与阻塞兜底。
100ms sleep条件不是严格周期，observe间隔仍含仿真和调度开销。
100ms版本151后台任务/NFE1510，无睡眠76/760，节奏改变计算预算。
close等待和丢弃计划均计后台成本，不只算已发布计划。
每运行origin独立；不能把不同运行wall时间绝对对齐。
没有实体机器人或硬实时截止保证，100ms超阈值只作诊断。
来源：[D2报告](D2_async_control.md)。

## 14. 多候选排序值得额外计算吗？

E600特权分支中480为完整尾部，Fast/Flow各30相关状态×8候选。
K8短8步排序尾部成功比例43.33%/30.00%，随机期望45.83%/33.75%。
差−2.50/−3.75pp，环境聚类CI[-16.67,+11.25]/[-13.75,+5.42]pp。
真正尾部Oracle上界均83.33%，表明Oracle空间不等于短代理有效。
Flow为高斯候选初始化，与原零初始化基线不同；额外分支成本单列。
未过继续门槛，停止评分器扩训，完整策略回合计0。
来源：[E报告](E_multi_candidate_selection.md)、[完整尾部图](../../reports/phase2_optimization/e_fulltail_figures_20261130a/)。

## 15. 新配置能否跨任务迁移？

每任务50新环境、推理42、两个冻结配置；400合法回合已核验。Block表只使用修复后接受数据，旧100不进入配对分析。
BlockPush/Lift为batch10，ToolHang/Transport为batch2；同任务双方batch相同。Block每seed新实例的修复构建成本完整计入墙钟。
不得泛称全cross为batch2，也不与Push-T batch10推断纯算法速度比。

| 任务 | 成功基线→候选 | 差及环境配对CI95% | 软件NI | 整批P95 ms基线→候选 | 墙钟s基线→候选 |
| --- | --- | --- | --- | --- | --- |
| BlockPush | 14/50→17/50 | +6pp [−6,+18] | 失败 | 176.000→109.785 | 173.967→159.481 |
| Lift | 50/50→50/50 | 0pp [0,0]退化 | True，经验条件 | 110.550→68.652 | 405.028→404.520 |
| ToolHang | 37/50→29/50 | −16pp [−32,+2] | 失败 | 206.439→103.568 | 1358.167→1135.404 |
| Transport | 42/50→44/50 | +4pp [−4,+12] | 通过，非退化 | 208.349→106.930 | 2482.965→2297.650 |

Lift经验bootstrap全零来自所有观察成功，软件flag保留但不证明总体零风险。
Lift墙钟仅约少0.125%，不能称端到端同比加速。
ToolHang速度改善伴质量点估计下降；Block下界−6pp未达原−5pp门槛，修复后仍失败。Transport下界−4pp通过非劣，但3赢1输McNemar p=.625不支持质量显著优越。其墙钟约省7.46%，仅限本单权重、50环境、推理42、batch2，不是多任务FWER稳健保证。
来源：[最终指标](../../reports/phase2_optimization/final_metrics_20261130b/frozen_metrics.csv)、[跨任务配对统计](../../reports/phase2_optimization/F_analysis_20261130b/)。

## 16. 哪些结论已有独立测试支持？

Push-T800已核验，四方法各100环境×推理42/123、batch10共同后端。

| 方法 | 成功/200 | 均分 | 整批P95 ms | adapter ms/实际环境步 | 评估墙钟s |
| --- | ---: | ---: | ---: | ---: | ---: |
| DP100 | 119 | 0.901450 | 993.928 | 15.4175 | 751.558 |
| Fast20 | 103 | 0.880751 | 193.937 | 2.9389 | 188.539 |
| DDIM10 | 107 | 0.877853 | 96.545 | 1.4704 | 119.882 |
| AFDP | 105 | 0.893811 | 236.972 | 4.5345 | 267.869 |

DDIM10−Fast为+2pp，环境CI[-5.5,+9.5]pp、blockCI[-6,+12]pp，非劣失败。
AFDP−Fast为+1pp，环境CI[-8,+10]pp、blockCI[-7.5,+9.5]pp，非劣失败。
预注册要求两个下界均≥−5pp，不因差0.5～1pp事后改界限或追加测试。
相对DP100，DDIM−6pp/blockCI[-11,−0.5]，AFDP−7pp/[-17.5,+1.5]，均非劣失败。
整批adapter含IO，分摊不是单机器人等待；DDIM最大调用471.731ms，不支持硬实时。
来源：[Push指标](../../reports/phase2_optimization/F_pusht_local_analysis_20261130a/metrics/frozen_metrics.csv)、[科学审查](../../reports/phase2_optimization/F_pusht_local_analysis_20261130a/scientific_review.md)。

## 17. 哪些结论仍只是开发观察？

全部4088开发回合中的网格、阈值、模型和后端筛选仍属开发证据。
多个推理/训练seed重复环境不能增大独立环境数；E分支也不能充独立回合。
Push推理42/123成功DP61/58、Fast52/51、DDIM60/47、AFDP48/57。
该变化不是训练seed方差；不能选较好的推理seed展示优势。
AFDP个体McNemar只作补充，不能绕过批共享MAX依赖。
Push100环境保留全部推理seed，主CI按10独立batch块抽样并保留环境敏感性区间。
示例四类配对最小seed仅描述，不替代总体推断。

## 18. 当前推荐哪些策略？

保留Fast为原有工程默认参考；DDIM10为Push速度折中而非已证非劣替代。Transport新固定DDIM10在本轮范围可作为通过非劣的候选；跨权重和其他场景仍需新证据。
Push证据支持DDIM10明显降低成本，但质量非劣未获证实，应明确速度—质量折中。
AFDP在Push质量点估计仅略高而P95、墙钟、分摊成本更差，未成全面Pareto改进。
DP100保留高预算质量参照；学生共同gate失败，不推荐以训练成果名义进入最终部署。
四项cross不支持统一更低NFE无代价；仅Transport非退化通过，Lift软件通过需注明经验退化。
异步原型、候选Oracle仍为研究工具，不作硬实时或可部署排序器推荐。

## 19. 相比上一阶段新增哪些技术贡献？

新增成熟采样器兼容审计、真实非均匀DDIM更新和计算匹配自适应对照。
新增有界蒸馏、恢复数据训练、共同FP32网格消融及保留失败的门控流程。
规范来源训练审计确认10项训练、64000更新，总训练循环4708.237799s，即1.307844单卡训练循环GPU小时。原主队列8项4135.303496s；副seed123/2027另303.220222s与269.714081s，不能把queue汇总再次相加。
十步蒸馏232.340s，五步新增214.654s、累计446.994s，不能将累计行重复相加。
训练总量不含教师标注、状态采集、评估、历史训练和部署录像，也不是纯GPU kernel小时。训练总览保留不同cohort/backend，原预训练成本未测，不能视为免费。
新增GPU启动/编译成本、异步实际年龄与丢弃工作量、完整尾部Oracle诊断。
新增冻结双清单、源码资产SHA、环境/批组双统计和真正同seed配对示例。
来源：[完整训练审计](../../reports/phase2_optimization/training_cost_audit_20261130.md)、[训练成本总览](../../reports/phase2_optimization/training_cost_overview_20261130a/training_cost_overview.csv)、[图目录草稿](../../reports/phase2_optimization/figure_catalogue_DRAFT_20261130.md)。

## 20. 第三阶段最值得研究什么？

以最终证据而非开发最高分决定方向，保留已完成工程修复记录，先完成附件交付审查。
固定DDIM10可作为简洁低延迟折中，但需多权重和更多任务质量稳健性研究。
自适应策略应研究单环境与整批共享门控的分离，以及尾延迟和统计效率。
生成模型优先核对教师标签、恢复动作和同网格训练目标，不无目标长训。
候选方法先检验能预测完整尾部成功的代理，再谈评分器训练与在线成本。
系统侧需要真实周期/截止调度，不能把sleep实验或batch分摊值当机器人实时能力。


## 工程纠错、复现及最终附件

原Block两seed初始角度float32差2.38e-7导致严格配对拒绝；CPU复现同实例历史依赖漂移，全新实例50seed×两历史exact。官方restoreState内部机制未知，不宣称唯一底层因果已证实。
冻结源码fa787b7未改；报告侧wrapper提交63a1b5b保留Python/NumPy/TorchCPU/CUDA推理流、每seed新建实例，额外构建成本计墙钟，三项CPU回归通过。修复manifest SHA fe9e5748d0272ed7e54517707fbcb0701ed889119787b41abd3978aa59a8e604。
合法collection显式列出原父清单1100及修复清单100，最终1200接受，旧100保留为pairing rejected而非删除或新增独立场景。
核验收据：[final_collection_verification](../../reports/phase2_optimization/final_collection_verification_20261130b.json)。
最终配对统计：[F_analysis_20261130b](../../reports/phase2_optimization/F_analysis_20261130b/)；统一指标：[frozen_metrics](../../reports/phase2_optimization/final_metrics_20261130b/frozen_metrics.csv)、[推理种子指标](../../reports/phase2_optimization/final_metrics_20261130b/inference_seed_metrics.csv)。

附件状态VERIFIED_ATTACHMENTS：下列为主协调代理计划最终验收位置，不代表本文已核查全部文件存在或内容完整。
- final_figures_20261130b：20语义类别图及PNG/SVG/PDF，可读性、scope、来源SHA待验收。
- figure_catalogue_FINAL_20261130：最终20类目录；草稿仍见[图目录DRAFT](../../reports/phase2_optimization/figure_catalogue_DRAFT_20261130.md)。
- final_consolidated_20261130b：episodes、decision_calls、benchmark_metrics、training_logs、training_costs、paired_results、statistical_analysis、ablation_results、methods_matrix九CSV，范围与pairing_status待核对。
- 六类真实操作视频：原片保留、新命名标注、播放倍率、模型NFE/C/seed/成败、控制播放口径与行为收据待验收，不证明真实推理速度。
- final_snapshot_20261130b：所有权重/数据/视频/原始轨迹二进制SHA和复现清单待全核查。

纯绘图因新版Matplotlib移除labels参数需要报告侧兼容shim恢复附件；不改冻结运行源码、统计点估计或预注册门槛。科学结论已由原始统计支持，附件是否完成由独立最终核查决定。

## 最终附件验收

20类图、六条C版标注视频、九CSV和final_snapshot_20261130c均已本地核验通过；5388实际完整回合中1200为合法独立测试，100旧Block回合保留并拒绝配对。视频完整解码、10fps和无裁切字幕已核查。此前附件待核说明由本节和final_delivery_verification_20261130.json取代。MP4、PDF及大型权重按.gitignore保留本地/服务器；GitHub提供PNG/SVG、报告、CSV和核验索引。
