# 持续执行交接（进行中）

用户要求：完成整个第二阶段任务后才提交最终汇报，不再按小批次结束并等待“继续”。保留历史资料、结果和所有失败。最终测试未开始。

## 当前实际状态

- 本地分支 `opt/phase2-adaptive-policy-acceleration`；本地工作区有既存未跟踪Reflow文件，勿混入或覆盖。
- SSH：`ssh -i "$env:USERPROFILE\.ssh\zyzhong_key" -p 8001 zyzhong@10.103.10.151`；远端项目 `/home/zyzhong/storage2/projects/FastRoboPolicyBench_20261123`；解释器 `/home/zyzhong/storage2/frpb_mip_env_20261126/bin/python`。
- 串行阶段 `serial_20261128a` 已全部退出。实测179个完成运行、3088完整回合。B1 500/B2 320/B3 480/B4 480/C1 300/D1 280/D2 360/D3 348/Stage0 20。D1 Flow Graph两配置未实现，D3 Flow Batch1实现错误已修复、尚待20回合补跑。
- C1新训练：`c_training_20261128b`，GPU0。unweighted与prefix4均完成10000更新；各20开发回合，分别4/20与3/20。不会扩大该无改善配置。
- C2：20→10学生1000更新，开发10/20，按>=7/20门槛进入10→5试训；五步闭环还在执行。尚无独立结论。
- 之后该队列自动进行C3教师标注、同初始化原数据续训基线及10/25/50%混合。新C3开发场景28112840–28112859；原学生访问场景不作为独立证据。
- 教师标注代码已修复：捕获真实`action_pred`，排除已结束环境，核对实际当前/上一控制步观察。后续训练/蒸馏/标注保存源码快照；两个早期训练器重建源码与原manifest SHA精确匹配，已追加来源收据。
- `post_training.py` 已后台启动，等待 `c_training_20261128b/results.json` 后串行执行 E候选排序门槛与 D3 Flow Batch1补跑；看 `post_training_status.json`。

## 还需执行（不能仅写报告标为完成）

1. 等C3和蒸馏队列完成，复核真实训练与评估结果。必要时修复实现错误、新目录补跑，失败保留。
2. 执行生成好的 `fairness_plan_20261129a/queue.sh`：真实平均NFE匹配控制及固定C/仅Chunk消融；执行D2墙钟轨迹补充40回合。
3. `distill_seed_queue.py`由training_fix代理准备：若seed42学生通过开发筛选，对最佳合格压缩级别做123/2027训练种子复测；仍选seed42进入F，不挑测试表现好的seed。
4. E由 `e_continuation.py` 按环境聚类门槛决定是否训练评分器；截断Oracle分支不计完整回合。若进入评分器闭环，还需同计算预算与随机候选公平对照。
5. AFDP录像工具 `adaptive_media.py` 和核心策略录像，必须统计/录像数值行为一致。录像不计新增评估回合。
6. 跨任务数据正由SFTP断点续传到 `local/phase2_assets/`。`manifest.json`记录8个文件的本地完整大小/SHA，未通过不得跑。BlockPush/Lift环境reset接口通过；ToolHang/Transport曾因未传完失败，不能算策略失败。
7. 跨任务独立依赖 `third_party/phase2_robo_deps`、`phase2_bullet_deps`。Robosuite1.4.1/MuJoCo3.1.6/NumPy1.26.4/PyBullet3.2.7。原环境不变。`cross_dev_queue.py`待GPU授权，160开发回合，种子28112900–28112919。
8. 所有开发选择结束后冻结候选、源码、权重和环境，再跑F。不得提前使用封存场景。

## 最终测试门禁

封存表：远端 `runs/phase2_optimization/test_registry_20261128.json`。Push-T39112800–39112899，推理42/123；跨任务39113000–39113049，推理42。本地5730、远端621历史文本/种子成员额外审计均零冲突零不可读；范围明确，不宣称任意二进制均被解释。

`final_evaluate.py`哈希冻结、实际CLI种子校验、完整候选×推理矩阵、唯一候选ID/任务/冻结侧车均有CPU夹具。新增条件预算：若合格学生存在，Push-T5候选1000回合（DP100/Fast20/DDIM10/学生/AFDP），加跨任务400，共F1400；预算从C1未使用200调拨，总计划5920不变。变更收据须哈希绑定；没有合格学生则不得假称完成五候选。

Push-T优先同一runner FP32 eager，matmul/cudnn TF32统一关闭，避免官方CLI与自适应入口默认不同造成混淆。统计必须按任务与唯一候选ID分区，环境聚类bootstrap保留全部推理种子，95%差值区间下界>=-5pp才可称非劣。最终数据不得用于调参。

## 本地工具与交付

可用本地Python：`D:/ProgramData/anaconda3/python.exe`，MPLCONFIGDIR设项目local目录。旧venv解释器失效。

本地快照 `reports/phase2_optimization/snapshots_20261129a` 包含已完成文本、CSV和图；原始NPZ/PT仍在服务器。最终需归并所有实际结果CSV、20类图的证据、视频索引、分方向报告、预算调整及20项最终回答。`FINAL_PHASE2_REPORT.md`只有所有方向审查后才生成，不能用模板充当完成。

代码复核P1已指派修复：异步精度上下文必须进入工作线程；最终统计不能按`ddim`名称合并候选。Graph的Python hook NFE可能为0，需保留原值并用明确标注的静态图调度推导旁表，不能冒充观测计数。

## 后续更新：2026-11-29

C训练已全部完成4135.3秒：Flow原目标4/20、前缀3/20；蒸馏10步10/20均分0.8408，5步5/20均分0.8434；C3同初始化原数据基线8/20，混合10%/25%/50%分别5/20、5/20、4/20。E已按环境置信区间[-0.00651,0.05725]未通过门槛停止评分器。D3 Flow Batch1补跑20回合成功完成（需统计实际成功数）。

`remaining_development.py`正在GPU0串行运行：C2_seeds_20261129a（只复测合格十步学生123/2027，不挑部署种子）→fairness_plan_20261129b（B3匹配、B4消融）→D2_wall_20261129a 40回合→media目录下AFDP/DP/Fast/DDIM/学生/Flow录像→B1_cross_dev_20261129a 160回合。资产已全部传完约1.5GB，crossqueue仍须SHA门禁。

`final_development_checks.py`已作为等待进程启动：等remaining finished后执行C2_grid_ablation_20261129a 80回合（同一FP32后端学生10/5及原权重精确学生网格）→D1_microbench_20261129a纯推理微基准，不计闭环。Flow Graph新候选由adaptive代理实现但尚未GPU验证，后续还须flow_graph_queue.sh40回合补跑。最终F仍未开始。

D1实际Graph适配器NFE与静态调度一致（760=10×76），没有发现已运行Graph计数为零的缺陷。新审计旁表graph_counter_audit_20261129b保留原始数据，标签不冒充设备Profiler。

runner已支持--policy distilled --student PATH。最终PushT统一FP32 eager/TF32关闭，学生网格和新权重来源单独记录。早期学生调用字段的继承标签问题仅追加student_accounting_audit.json，不修改成败。最终候选ID/任务分区、CLI种子、5候选预算变更绑定均已有CPU检查。

## 2026-11-29 本轮继续更新

跨任务开发仍在运行：最后成功连接时，ToolHang candidate已到种子28112915，Transport尚未读取到；BlockPush两配置DONE，Lift两配置与ToolHang旧baseline有原生重置失败，将由freeze_preflight中的retry_cross_failed新目录补跑。2026-11-29本轮随后SSH10.103.10.151:8001连续连接超时，已向用户异步确认网络/VPN；后台队列不依赖SSH存活，未擅自判断停止。

本地新增最终执行准备：build_final_selection支持4/5 PushT候选两条分支；final_serial_queue串行执行已经冻结的PushT/cross manifest并分别核验，不自动选择或冻结。最终结果核验现在同时要求真实summary/request为FP32、TF32关闭、Graph/compile关闭、batch10，CPU漂移拒绝夹具通过。尚未上传这些本轮新增文件，恢复连接后必须先同步再冻结。

新增evidence_snapshot.py：仅从runs/phase2_optimization打包文字和图，全文件含二进制SHA清单；中途skip-binary-hashes禁止作为最终快照。consolidate现在生成要求的benchmark_metrics.csv；update_status增加C训练目录C1/C2/C3归类。修正collect_figures的NFE二次差分错误：原calls.csv已经是逐调用增量，最终分布须重绘，旧图保留但不能作为最终依据。

final_missing_figures与annotate_video_manifest已完成：四个待补图类别必须实测数据存在才生成；跨任务仅冻结独立scope、candidate_id两列；视频需显式playback_speed与control_fps，保留原MP4。后续F及最终报告仍未执行，不能声称完成。

## 新增最终开发尾队列（独立测试仍未开始）

网络已恢复，已同步新增全部核验工具。最新中途快照live_snapshot_20261129c下载并SHA通过，217完成运行/3748完整回合（B1 560/B2 320/B3 560/B4 720/C1 340/C2 100/C3 80/D1 280/D2 400/D3 368/Stage0 20；E/F0）。新update_status修复大写B3/B4/C2等目录识别，UNASSIGNED0。

所有12方向实质报告目前B1/B2/B3/B4/C1/C2/C3/D1/D2/D3/E已写（F待实测）。B2B3B4配对分析已本地和远端运行，remote analysis_development_20261129c；完整raw源SHA保留。B3 matched19 diff+7.5pp[-10,+25]pp，B4jointvsfixedC8 +10pp[-7.5,+27.5]pp，均开发范围。报告不得自动模板覆盖。最终缺paired_development.csv纳入归并可手动/更新consolidate。

重要：E原gate仅short8选中vsrandom的64步进展差，不是真正长64Oracle上界。真长Oracle均gain .288408 vsrandom .244330，有潜力；不能写成所有Oracle无价值。故新增oracle_full_tail.py，Fast10/Flow6同源10env×t8/32/64×8候选（每策略最多240特权分支）跑到原300控制步完整尾部，K1/2/4/8。Flow显式Gaussian sample_mode=stochastic（已远端读作者samplers.py确认支持），与零初始化基线不同，必须标注。真实原评分/前缀接回、严格重播，计0正式回合。短8排序完整尾部成功率差envclusterCI下界>0才继续heldout评分器验证；失败不否认真上界潜力。

新final_tail_development.py已后台启动：等待freeze_preflight_20261129a/finished.json → E_fulltail_fast → E_fulltail_flow → D2_actual_age_20261129a fast_aligned/flow_aligned各10回合。所有GPU0串行。F必须额外等待该尾队列finished并审查，不能只看原preflight结束就冻结。

D2遥测复现后修复：旧predict缓存调用年龄默认0、unaligned强制0。async_control/runner新版本只增cache observation tick和actionoffset遥测，CPU fakefuture对照旧/新动作数组完全一致，aligned/unaligned年龄0/2/4/6正确，group_id明确。summary新增后台完整含drained/discarded NFE及真实age统计，不覆盖旧nfe/calls。新20回合补跑已入尾队列，旧400与限制保留。

environment_freeze已远端在两PYTHONPATH下CPU捕获并下载：pusht80包/cross101包，264源码，无sourceerrors，torch2.5.1cu121，diffusers0.11.1，numpy1.26.4，crossrobosuite1.4.1/mujoco3.1.6/pybullet3.2.7。尚需F前新版本重捕获（source之后新增E/遥测等）；CUDA_VISIBLE_DEVICES在新最终捕获设0。远端Git仍10cb2d，本地基准0c1c223；不能冒称相同。实际代码SHA可对齐，缺本地的remote aggregate_results.py已下载保留（不作主统计工具）。

最终候选草稿 reports/phase2_optimization/final_selection_review_DRAFT_20261129.json 明确DRAFT_NOT_REVIEWED，student gate false，不能直接freeze。预定IDs dp100/fast20/ddim10/student10/afdp_joint；cross每task IDs fast_baseline/candidate_fixed_ddim。两scope环境JSON须入frozen sourcefiles。没有提交新Git commit，须代码全部核对后本地commit冻结，保留既存6个Reflow未跟踪文件。

新图目录 final_readable_figures_20261129a 有可读AFDP水平Wilson区间图；原fullpaths轴图不作为最终。new cost_inference_benefit.py需最终F后运行（旧costquality不满足inferbenefit）；async实际sync/worker墙钟图已生成figures_dev_supplement_20261129c。annotate_video_manifest新版本五行黑色padding不遮原画面，显式playback_speed，缺ffmpeg仅本地未渲染，远端core原视频已成功可用其ffmpeg。

## 关键决策更新（必须读取）

本地实现已提交：707cc01577ceb7f93a65744e6b44dbd4d8c23f2d（139文件）。使用git archive导出phase2源码后SCP并解包服务器，代码包SHA8a200e0c2514e94e9c4e733e891fa2453ae6bc5b8198f41c12ef39912a2c0a38；因此远端phase2实际字节与提交payload一致（避免CRLF）。远端旧版本先归档reports/phase2_optimization/source_before_707cc01_20261129.tar.gz。远端GitHEAD仍旧，不能写成707；以本地code_commit+部署源码SHA冻结。4个历史core差异已下载到reproductions/phase2_optimization/deployed_core_20261129/，origin_mapping.json记录原运行路径、本地原版及部署SHA；未覆盖本地原始core，副本已入707并上传。

学生共同FP32门槛失败！C2_grid_ablation_20261129a四配置已完成80回合并下载localreports。student10 seed42为6/20 mean.8487289456 P9599.97ms；original EXACT studentgrid10为11/20 mean.8518537022 P9594.66；student5 4/20 P9547.54 vsoriginalgrid5 6/20 P9550.54。均TF32 matmul/cudnnFalse。相同FP32 Fast20 D3 batch10原件10/20，学生少4>2且6<8。因此正式F必须回原4候选DP100/Fast20/DDIM10/AFDP_joint，800PushT+400cross=1200；不得为保留学生事后换后端。排除记录student_pretest_gate_decision_20261129.json已本地/远端保存，C2doc追加事实。5候选预算为条件方案不触发。FOUR_DRAFT review新文件已上传，仍DRAFT，不能直接freeze。

最后服务器检查：D1 micro16配置已结束；FlowGraph两个20回合已完成，各4/20；普通FlowGraph完整20场景轨迹parity VERIFIED，TF32行为不同但质量4/20。freeze_preflight教师标签audit rc0、student_export rc0，cross_retry随后进行。最终tail等待preflight finished后E_Fast/Flow完整诊断和D2实际年龄20回合；F仍未启动。

新live_snapshot_20261129d已远端生成（3082文件，1818文字/图）SHA2b3060461e8d72a0fef8e006bbc25839b61d0ac9d53e005c6d8b8d1737cde53e，SCP正在下载session85387（需poll后解包新目录/census）。其涵盖D1micro、Graph、teacherlabelaudit、B3matched8及新C2。旧snapshot_c3748，不要再当当前总数。预估所有开发最终4028+F1200=5228，必须以实际census重算，非实际结果。

reports/phase2_optimization/analysis_tools新增纯分析脚本（不改707runtime）：report代理已生成C2_cost_20261129b两阶段成本-延迟图，10步232.34sec后延迟反升5.61%、成功6vs11；5步累计446.99sec延迟降5.94%但成功4vs6。E_full_tail_figures.py待真E目录后绘图，不把64截断当full。b2代理正在写merge_microbench_metrics.py，将16条micro包括失败/timeout/first/warm/steady/memory/error追加final benchmark_metrics新文件，不改原CSV。final cost_inference_benefit可作F算法训练free0补充，C2图才展示真实训练成本。

最终剩余：审查preflight全部补跑、E新完整尾部gate（positive则heldout进一步，negative可停并不否认真Oracle潜力）、新D2年龄；code环境最终重新捕获并核对Gitarchive/corediff映射；FOURreview改REVIEWED并freeze两个manifest；F四策略800+cross400，源码/种子/后端/initialobs验证；按任务stats(已有新paired_results原始逐配对CSV/任务字段/sourceSHA)；final fullhash快照、9CSV含micro、20类图/录像标注、12方向报告F及最终20问、README；最终提交数据/文档。不能在F或交付前停留仅报告进度。

## fa787b7 与最终统计依赖守卫

F尚未打开。发现AFDP批内MAX门控耦合10环境，新增pretest_dependence_guard_20261129.json并通过CPU样例：100环境10独立批次块CI明显比环境bootstrap宽。final_statistics新增--cluster-block-size，PushT必须10，cross1；保留envCI，同时noninferior要求env和batchblock两个下界均>=-5pp；全部inferseed保留。退化区间有标志，不解读零风险。build_final_selection/final_evaluate绑定分析规则文件SHA；篡改规则dryrun被拒CPU夹具已过。新本地提交fa787b78c32151c4130b02b9ddd69414db73d020，phase2 Gitarchive SHA59a02594e9fb001b44338a56a8d9610e4bb6aadef71d03f01fe4c003056f7e40，已校验并部署；707部署先另存source_before_fa787b7_20261129.tar.gz。模型/控制实现不变，仅统计和冻结工具变化。

preflight所有子进程rc0，已进入final_tail的E完整诊断；最后检查Fast240目标已64branches/30states进度，非完成，不报告earlygate。

再补两项预先登记对照：B4总网络计算匹配固定C4/NFE14（40回合），来源AFDP plan.06总4272batchNFE/1200groupcontrolticks，预计固定4200NFE差-1.685%；不是把NFE/每决策当总预算相同。根已写analysis_tools/b4_after_tail.py并远端reports/b4_after_tail_20261129.py后台等待final_tail finished，写B4_compute_match_20261129a.receipt.json；输出fairness_20261129a/B4_compute_matched_nfe14_c4。其后analysis_tools/d2_period_after_b4.py远端等待B4receipt运行Fast/Flow period.1各10，D2_period100_20261129a.receipt.json。这是最终F前新增最后两个regularcontrols，全部GPU0串行。F须等这一最后D2receipt并审查。计划总数更新5288（含F1200），实数必须census；原planned5268和addendum20都保留。

新纯分析工具仅reports/phase2_optimization/analysis_tools，不改fa运行源码：merge_microbench_metrics、plot_c2_cost_ablation、E_full_tail_figures、plot_b1_solver_curves、plot_final_afdp_budgets（真正区分提供C/批组实际C/活跃环境执行C，逐行sum==actions_executed及episode总steps）、plot_final_paired_trajectories（四类成功/失败/双向翻转取最小seed，需真实raw NPZ）、plot_batch_curves。这些sourceSHA单独留存，不用生成数据补真实结果。B1新版两条线图见newfinal_readable_B1_20261129a，D3曲线batch_curves_20261129a；C2cost图C2_cost_20261129b。最后AFDP预算图、配对轨迹、CI/cross图待F。

snapshot_d已本地解包/census：226完成run/3948回合，B1 600/B2 320/B3 600/B4 720/C1 340/C2 180/C3 80/D1 320/D2 400/D3 368/Stage020。B3matched8实际earlyexit20vsfixed22/40，diff-5pp CI[-25,+15]pp，P95128.43vs78.91，不增益；B3doc已更新。D1micro16全VERIFIED_INFERENCE_ONLY，新增csv附录；FlowGraph正式40与eager20完整轨迹parity验证已写D1doc。C3教师40状态shortaudit老师better2/worse7/tie31，完整0正式回合；C3doc已更新，不宣称教师完美。

## 2026-11-30 恢复连接后：开发完成，F已冻结运行

已取回recovered_snapshot_20261130a，234个DONE运行、4088个完整开发回合，invalid/unassigned均0；B1 660/B2 320/B3 600/B4 760/C1 340/C2 180/C3 80/D1 320/D2 440/D3 368/Stage0 20。E为600个特权分支诊断，不加入正式回合，完整尾段两策略均STOP，评分器不扩训。

F在GPU0串行运行，输出runs/phase2_optimization/F_frozen_20261130a，16任务共1200回合。实际源码fa787b7 Git archive部署已验证，严禁改动任何冻结reproductions源码/权重/门控/评价规则。Push清单SHA e5febbd20847e71eac0cb3340f4e058587cc200ed176fa22ea9072ad244a69df；cross清单SHA 2b3ae96582abb79e6e2e801e4d1f446217021aca83372f0c6f21d6935c1d049b；二者和selection已下载本地。当前前两项DP100各100回合已退出0，Fast20开始；尚未完成F全量核验。不要把目标5288写成实数。

后台纯分析reports/phase2_optimization/post_frozen_tests_20261130.py等待F finished，再运行统计（Push环境聚类+10场景batchblock双CI，cross环境聚类）、census、九表、全二进制SHA证据快照。最终仍须人工科学审查。主F PID3222930，后处理PID3233670；nohup/disown持久化，不依赖SSH会话。CPU辅助脚本放reports/phase2_optimization/analysis_tools，不能修改冻结源码。

学生部署权重261043002字节已完整下载至local/phase2_recovered_models_20261130/student10/student10.pt，SHA daf665d0c25eb83f6c6b1f43a318786cdf01a86c20f6b607a38a44ec9b15b624，与导出receipt一致；这不代表所有权重和NPZ均已备份。Flow unweighted下载进行中。最终视频应在F计时结束后CPU标注，避免争用；20类图仍有F预算/CI/cross/轨迹待生成。主历史报告已补入BC-RNN/ACT/SDP与CPU并行历史实测，更新4088开发证据与F运行状态。GitHub此前已推b6b9897；新修改尚未推送。
