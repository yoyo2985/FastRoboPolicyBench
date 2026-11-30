# F 最终冻结策略独立验证

状态：**RUNNING，暂无已完成的最终结果声明**。2026-11-30主协调代理已启动冻结矩阵；恢复开发快照的F计数仍为0，本文件仅记录打开测试前确定的协议、源版本与复现门禁。独立成功率、非劣、Pareto和跨任务结论必须等全部作业完成、下载与核验后另行追加。

## 冻结版本与清单

两份本地清单均记录 `code_commit=fa787b78c32151c4130b02b9ddd69414db73d020`，不得在F期间修改冻结源、阈值、权重、成功规则或后端。实际服务器历史Git HEAD与复制部署源不同，部署映射和源包逐字节证据见 `08_reproduction_and_artifacts.md`；不能用服务器旧HEAD冒充本轮代码版本。

|文件|清单SHA256|矩阵|
|---|---|---|
|reports/phase2_optimization/frozen_pusht_20261130a.json|e5febbd20847e71eac0cb3340f4e058587cc200ed176fa22ea9072ad244a69df|4候选×100环境×2推理种子，8作业800回合|
|reports/phase2_optimization/frozen_cross_20261130a.json|2b3ae96582abb79e6e2e801e4d1f446217021aca83372f0c6f21d6935c1d049b|4任务×2候选×50环境×1推理种子，8作业400回合|

两者绑定相同注册SHA `19f37c6fd3ca2c9c3f15451b3e25a1bf1ac1ea3b2e9f16f19e13eed0dd2bc1d9`。清单内每个source/asset路径均有独立哈希，包含实际环境与部署证据；清单SHA和全部文件哈希都应在每次作业启动前通过。预算为1200正式回合，不把录像、Oracle相关分支或纯推理微基准加进此数。

## Push-T 共同后端与候选

独立环境39112800–39112899，推理种子42、123；环境与推理种子不同，不能混为训练种子。所有候选使用同一runner、batch10、FP32 eager，图/compile/inference_mode均关闭，matmul/cuDNN TF32均为false；实际summary/request/后端收据仍需核对，不能仅从命令默认值推断。

|candidate_id|策略|NFE|提供动作长度|
|---|---|---|---|
|dp100|原冻结EMA完整DP|100|C8|
|fast20|原冻结EMA少步DDIM|20|C8|
|ddim10|原冻结EMA少步DDIM|10|C8|
|afdp_joint|普通观察状态门控＋计划变化门控|6/20，实际逐call记录|计划变化阈值.06，C2或C8|

AF-DP以整批观察变化最大值选预算，计划门控亦共享整批决策；不是每机器人独立自适应。C是提供的动作长度，环境终止时实际执行可更少；最终实际C图应逐行与calls.actions_executed和episodes.steps守恒核验。

学生10步在共同FP32后端20开发场景仅6/20，低于事前8/20条件，且较Fast20的10/20少4次，超过允许最多2次的退化门槛，因此排除。没有为了保留学生改用旧TF32入口10/20结果、另一训练seed或改变主要成功指标。条件式第五候选预算不触发，四候选F仍800 Push-T+400跨任务。

## 跨任务矩阵与版本边界

四任务均用环境39113000–39113049、推理种子42；每任务固定Fast基线和预选固定DDIM候选，同scope官方评估wrapper与依赖覆盖，任务内后端共同一致。candidate_id在各任务内为fast_baseline与candidate_fixed_ddim，分析必须按task分开。

|任务|基线NFE/C|候选NFE/C|batch|
|---|---|---|---:|
|blockpush|10/4|6/4|10|
|lift|10/8|6/8|10|
|tool_hang|20/8|10/8|2|
|transport|20/8|10/8|2|

检查点及数据使用local/phase2_assets/的8项大小/SHA核验资产；跨任务Robosuite1.4.1、MuJoCo3.1.6、PyBullet3.2.7、NumPy1.26.4，与历史版本计时不混算。cross_task_runner的文件描述符上限是原生reset资源保留的有界工作量兼容措施，不改变奖励/动作，不宣称已修复原生资源保留。

## 预先固定的统计守卫

主要指标为配对成功率差，非劣界限−5pp，20000次bootstrap。原有按环境聚类、保留每环境两个推理种子的区间继续报告；因为AF-DP整批门控将10个环境耦合，另将连续实际batch10作为独立聚类块，100环境只有10个批组，块内保留全部环境、推理种子与配对方法。

**环境聚类和批组聚类两个成功率差95%区间下界都至少为−0.05，才允许按本协议称非劣。** 否则报告证据不足，不以Wilson区间重叠替代。批组补充守卫在独立测试前形成，已由两份清单的analysis_protocol_record与SHA绑定；不根据测试结果更改候选或界限。跨任务双方固定NFE/C无共享自适应门控，预设block-size1。

若观察配对差全部为0，经验bootstrap会退化为零宽区间，必须同时报告这种退化；它不证明不存在罕见总体失败。多候选比较、开发筛选和只有10个Push-T批组的统计限制需在最终解释中保留。McNemar按推理种子分别记录，不把200回合视作200个独立环境。

## 复现与完成门禁

1. 使用冻结清单中完整argv和实际scope环境；final_evaluate run每次验证清单SHA、注册SHA、所有source/asset SHA及CLI种子，再启动对应job。不要手工拼接出另一个后端。
2. 每个job输出candidate_id、task、INDEPENDENT_FROZEN_TEST、manifest/registry SHA和frozen_job_receipt；job_id与candidate_id分开，不能把不同推理种子的同一方法当不同策略。
3. 全部16作业完成后，用verify_final_results核查矩阵覆盖、真实episodes种子/推理种子、summary范围、初始观察收据及每seed轨迹边界。初始可观测数组一致仅验证初始可观测，不证明全物理状态相同。
4. 独立统计命令详见 `F_statistics_command_checklist.md`：Push-T分别以fast20、dp100为参照，expected-environments100、inference42/123、cluster-block-size10；跨任务每task50、infer42、block1。只传入相应F目录，不混入开发runs。
5. 全部完成前不得根据已返回作业调整候选或重抽测试场景。最终nineCSV、微基准、图表和视频在新目录归并，快照需全文件二进制SHA且无活动写入。

冻结运行命令格式（只作复现说明，不在本文执行）：

```text
python -m reproductions.phase2_optimization.final_evaluate run --manifest <服务器原冻结清单> --manifest-sha256 <对应上表SHA> --job <清单内唯一job_id> --output <全新结果目录>
python -m reproductions.phase2_optimization.verify_final_results --manifest <服务器原冻结清单> --manifest-sha256 <对应SHA> --results <仅该scope全部F结果根目录> --output <新验证JSON>
```

## 最终结果：待完成和验证后追加

当前不填成功率、不作非劣判断、不声称独立Pareto改善。最终必须补齐1200真实完整回合、双聚类区间、分推理种子McNemar、固定C/NFE差异、批决策P50/P95/P99/max、首轮/稳态、实际执行C与全部计算成本，以及4任务的相同协议配对结果。
