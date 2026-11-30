# 最终报告独立科学审查（2026-11-30）

结论：**未发现阻断最终科学结论的实质数值或统计解释错误。** 已完成20问覆盖与关键原始统计、统一指标、合法collection及训练成本交叉核查。附件仍为PENDING_ATTACHMENTS是主协调代理明确的独立验收阶段，本审查不将它当科学错误，也不提前改成完成。

审阅版本：`FINAL_PHASE2_REPORT.md` SHA256 `0bc767b45d2d8230407e1621815d22e13388fd3ea896da784fdc2ae6a512bbe2`。仅写本审查文件，未修改FINAL、README、历史文件或任何源码/GPU任务。

## 关键结论逐项核对

|审查项|原始证据核对|判断|
|---|---|---|
|20问|正文实际含1–20共20个编号二级标题，涵盖训练/工程/独立测试/限制与后续建议|通过|
|Transport非退化NI|candidate44/50、baseline42/50，差+4pp，环境与block1 CI均[-4,+12]pp，lower−4pp≥预注册−5pp，degenerate=false|通过；本轮范围非劣，不能等同质量显著优越|
|Transport显著性边界|配对3赢1输、McNemar双侧p=.625；正文明确不支持质量显著优越，保留单权重50环境infer42/batch2及多比较限制|通过|
|Transport成本|P95 208.349→106.930ms，墙钟2482.965→2297.650s，省时约7.46%；正文区分模型/仿真成本|通过|
|Block工程修复|最终B指标14/50→17/50，差+6pp CI[-6,+18]pp，仍未过−5pp；P95为176.000→109.785ms；合法collection拒绝旧100、接受修复100，额外独立场景0|通过；没有把旧延迟约100ms混入正式表|
|Lift退化|50/50双方，经验paired/block区间[0,0]，软件NI=True；正文明确全零经验bootstrap不证明总体无罕见风险|通过，限定充分|
|Push双CI守卫|DDIM10−Fast +2pp，env[-5.5,+9.5]、block10[-6,+12]；AFDP +1pp，env[-8,+10]、block10[-7.5,+9.5]；全部NI=False|通过；未放宽界限或用Wilson重叠替代|
|Push相对DP|DDIM−6pp block[-11,−0.5]、AFDP−7pp block[-17.5,+1.5]，均NI=False|通过|
|Push点估计与计时|统一B表与报告119/103/107/105成功、均分和P95一致；ms/实际环境步与同步整批等待分开，最大471.731ms未冒充硬实时|通过|
|计数|开发4088+实际测试1300=5388；合法测试1200与旧Block100拒绝分列；接受集合4088+1200=5288。排除Stage0后方向内5268，相对5920少652；含Stage0的简单总差632未误称方向余量|通过|
|训练成本|规范10训练项、64000更新，4135.303496+303.220222+269.714081=4708.237799s=1.307844单卡训练循环小时；C2五步累计行不再次加总|通过；非纯kernel、非项目总GPU利用小时的限制明确|
|开发/独立边界|4088开发与600相关诊断分支不混为独立样本；多个推理/训练seed不增加独立环境数量；E未过门槛则不虚构评分器训练|通过|
|来源/版本|fa787b7冻结运行和63a1b5b报告侧工程修复明确分开，旧Block仍保留；初始可观测核查不升级为完整物理状态等价证明|通过|

## 非阻断的文字与链接建议

1. 开头“DDIM10显著降低观测计算成本”可改为“大幅降低本轮实测计算成本”，避免读者把“显著”理解成已经做过多次独立计时的显著性检验。正文实际数据支持较大实测下降，但没有给时间差的统计推断区间。这是表达精确性建议，不影响质量NI失败的结论。
2. 第2节“总完整回合为5288”前建议明确加“合法接受集合”，与同节“总实际执行5388”一眼区分。当前上下文已经解释，未发现算术错误。
3. 前部证据范围仍链接 `F_cross_local_analysis_20261130a/scientific_review_first3.md` 作为初步交叉审查；建议最终交付时将总入口优先指向 `F_analysis_20261130b` 与 `final_collection_verification_20261130b.json`。正文后部已有正确最终B链接，当前不构成缺失来源。
4. Lift表内“软件NI True，经验条件”已准确；最终摘要/图注仍应保留退化限定，不能在附件短标签中简化成“证明无损”。Transport的“通过”也须连同非显著优越和范围限制保留。

## 尚未完成且不由本科学审查代验的附件项

按主协调代理说明，九CSV、最终图/视频和全哈希快照源端已生成，正在同步/验收；本报告保持原文PENDING，不将本地尚未SCP完的路径当作科学缺陷或强迫改数字。正式完成前仍需独立核对：

- 九CSV接受/拒绝pairing_status及旧Block100排除，16微基准0正式回合，不混入1200合法F统计。
- 最终20语义类别图，尤其Transport新结果、修复Block延迟、Push双CI、Lift退化标注、实际AFDP执行C；绘图目录猜标签错误不能进入最终图。
- 六类视频文字、播放与行为收据、原片保留；不得用10Hz播放证明实时推理。
- 全文件二进制SHA、source冻结与环境投影、快照无活动写入和可恢复路径。

以上是附件完成门禁，不是推翻已核对的科学结果。没有发现需要因附件绘图/同步问题重新选择候选、改预注册指标或重跑独立场景的依据。

## 本次实际读取的关键证据SHA

- `docs/phase2_optimization/FINAL_PHASE2_REPORT.md`：`0bc767b45d2d8230407e1621815d22e13388fd3ea896da784fdc2ae6a512bbe2`。
- `reports/phase2_optimization/final_collection_verification_20261130b.json`：`94475093972b2cb608b583372f3d4e698ad92b5610736719627c18c034bc5f13`。
- `reports/phase2_optimization/final_metrics_20261130b/frozen_metrics.csv`：`ffd7e8be5559eef3e641350a0d4ed8ed05a8552e99d2e4eacab8a58a945a0d36`。
- `reports/phase2_optimization/training_cost_audit_20261130.json`：`fd42976ffdd231c86de1f56b1965901c7b3ceb0e36c6f69f442b5b9a84e2dd87`。
- `reports/phase2_optimization/F_analysis_20261130b/blockpush/statistical_analysis.csv`：`55f8a639bfe2cc0c48d6736ca9a7a1c7b22dc83175b0a52e7f946205caf3c6b5`。
- `reports/phase2_optimization/F_analysis_20261130b/lift/statistical_analysis.csv`：`94ed5924f24695432b833ff79e59db1dca6c7aa706bfba1426f81cc9d1cd9062`。
- `reports/phase2_optimization/F_analysis_20261130b/pusht_vs_dp100/statistical_analysis.csv`：`55247731ec104de02265fde7ed7af980f583772bbb7e668673e25e52f44389b9`。
- `reports/phase2_optimization/F_analysis_20261130b/pusht_vs_fast20/statistical_analysis.csv`：`1b67c53cb34f9a3df012505f15e44d19bfa99677c793b9b2972f7ce7e5964989`。
- `reports/phase2_optimization/F_analysis_20261130b/tool_hang/statistical_analysis.csv`：`f087fa76ad8475cf59bbb7029e3264766b2c47e40e0e6d26d3b9ff0dc208b980`。
- `reports/phase2_optimization/F_analysis_20261130b/transport/statistical_analysis.csv`：`96af15c6a57420aafb071f48936cad57f977d8a006167c1f37348403a63abba5`。
- `reports/phase2_optimization/F_analysis_20261130b/transport/mcnemar_by_inference.csv`：`29571648db03a3605891cd20439daa96cda7ebefed177adeca6b51e4428dcc66`。
