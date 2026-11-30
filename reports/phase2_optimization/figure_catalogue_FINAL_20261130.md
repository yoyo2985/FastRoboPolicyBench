# 第二阶段最终20类图目录

**状态：20个语义类别、20张独立主图均存在并逐文件核对SHA256。** 图表范围分别为冻结测试、开发与特权诊断，不是所有图同cohort或所有方法独立胜出的声明。类别5/6现各有独立主图，原三面板合图保留作伴随附件。

实际执行5388完整回合；合法接受5288，其中1200独立F。旧Block100保留为配对拒绝，修复不新增独立场景。合法索引：[collection](../../reports/phase2_optimization/final_collection_verification_20261130b.json)。

|类别|主图|范围|解释与边界|
|---|---|---|---|
|1. Success–latency Pareto|[independent_quality_latency.png](../../reports/phase2_optimization/F_analysis_20261130b/pusht_vs_fast20/independent_quality_latency.png)|VERIFIED_FROZEN_PUSH_T|Four frozen methods,100env×2inference; whole-batch P95, no quality-noninferiority claim for DDIM10/AFDP. All-strategies companion combines protocols and cannot directly rank methods.|
|2. Solver NFE–success|[solver_nfe_success.png](../../reports/phase2_optimization/newfinal_readable_B1_20261129a/solver_nfe_success.png)|DEVELOPMENT_ONLY|Same first10 development environments; zero-overlap curves retained.|
|3. Solver NFE–latency|[solver_nfe_latency.png](../../reports/phase2_optimization/newfinal_readable_B1_20261129a/solver_nfe_latency.png)|DEVELOPMENT_ONLY|Measured calls; dependency cohorts differ, not pure solver causal timing.|
|4. Actual timestep grids|[timestep_arrays.png](../../reports/phase2_optimization/newfigures_20261129b/timestep_arrays.png)|DEVELOPMENT_ONLY|Actual stored timestep arrays; endpoint changes separately identified.|
|5. Actual adaptive NFE distribution|[adaptive_nfe_distribution.png](../../reports/phase2_optimization/final_afdp_budget_panels_20261130/adaptive_nfe_distribution.png)|VERIFIED_FROZEN_DESCRIPTIVE|1212 measured batch decisions; NFE is recorded delta, not per robot or redifferenced. Independent distribution primary; original combined three-panel figure and source CSV retained.|
|6. Provided/actual chunk distribution|[adaptive_chunk_distribution.png](../../reports/phase2_optimization/final_afdp_budget_panels_20261130/adaptive_chunk_distribution.png)|VERIFIED_FROZEN_DESCRIPTIVE|Independent two-panel primary separates providedC/actual groupC and active-environment deliveries;47827 executed environment actions verified. Original combined three-panel figure, CSV and execution invariants retained.|
|7. AF-DP ablation|[B4_ablation_correct_labels.png](../../reports/phase2_optimization/final_B4_ablation_20261130a/B4_ablation_correct_labels.png)|DEVELOPMENT_ONLY|Explicit six labels. FixedC4/NFE14 is20/40, NOT JointAFDP; Wilson descriptive only. PairedCI in B4 report.|
|8. Flow training and closed-loop|[flow_training_closedloop.png](../../reports/phase2_optimization/newfigures_20261129b/flow_training_closedloop.png)|DEVELOPMENT_ONLY|Training loss curves with final20scene evaluation bars; not checkpoint-by-checkpoint closed-loop evidence.|
|9. Progressive distillation|[distillation_stages.png](../../reports/phase2_optimization/newfigures_20261129b/distillation_stages.png)|DEVELOPMENT_ONLY|Original development path; common-FP32 same-grid gate subsequently failed and student excluded. Companion preserves failed training benefit.|
|10. Expert/student state distribution|[expert_student_states.png](../../reports/phase2_optimization/newfigures_20261129b/state_distribution_20261129a/expert_student_states.png)|DEVELOPMENT_ONLY|PCA of training expert split and256 actual development student states; descriptive, not causal or test data.|
|11. Student-state retraining|[student_retraining.png](../../reports/phase2_optimization/newfigures_20261129b/student_retraining.png)|DEVELOPMENT_ONLY|Matched-init baseline8/20, aggregation ratios5/5/4; no independent quality claim.|
|12. GPU latency boxplots|[gpu_latency_box.png](../../reports/phase2_optimization/final_figures_20261130b/all_measured_compat/gpu_latency_box.png)|DEVELOPMENT_ONLY|Actual D1 calls; backend/precision/cold-start scopes differ. Pure inference16configs are separately0formal episodes.|
|13. Batch throughput|[batch_throughput.png](../../reports/phase2_optimization/batch_curves_20261129a/batch_throughput.png)|DEVELOPMENT_ONLY|Actual configured and tail batch sizes; throughput is not single-robot response time.|
|14. Batch allocated memory|[batch_memory.png](../../reports/phase2_optimization/batch_curves_20261129a/batch_memory.png)|DEVELOPMENT_ONLY|Peak allocated bytes, not total physical-card occupancy or maximum capacity.|
|15. Synchronous/asynchronous timing|[async_timing.png](../../reports/phase2_optimization/final_readable_figures_20261129a/async_timing.png)|DEVELOPMENT_ONLY|Measured per-run relative wall events, different origins cannot be absolutely aligned; no hard-real-time claim.|
|16. Candidate short-proxy/full-tail ranking|[short_proxy_fulltail_success_ci.png](../../reports/phase2_optimization/e_fulltail_figures_20261130a/short_proxy_fulltail_success_ci.png)|PRIVILEGED_DIAGNOSTIC|Fast/Flow K1/2/4/8 full-tail diagnostic,600total relatedbranches including earlier120short; formal policy episodes0. Gate fails, not proof all multicandidate methods useless.|
|17. Frozen paired confidence intervals|[independent_paired_ci.png](../../reports/phase2_optimization/F_analysis_20261130b/pusht_vs_fast20/independent_paired_ci.png)|VERIFIED_FROZEN_PUSH_T|Primary batch10-block95%CI with both inference seeds retained;10independent batch blocks. DDIM10/AFDP noninferiority fails. DP100-reference companion retained.|
|18. Frozen cross-task heatmap|[cross_task_heatmap.png](../../reports/phase2_optimization/final_cross_readable_20261130/cross_task_heatmap.png)|VERIFIED_FROZEN_CROSS_TASK|Final accepted Block repair only; baseline/candidate columns explicit. Transport NI nondegenerate, not significant superiority; Lift empirical degenerate caveat retained.|
|19. Training cost/inference benefit|[training_cost_overview.png](../../reports/phase2_optimization/training_cost_overview_20261130a/training_cost_overview.png)|DEVELOPMENT_ONLY|Figure shows8main configurations, NOT all10trainings. Full audit adds seed123/2027:10runs64000updates4708.237799s=1.307844single-GPU training-loop hours. Distinct cohorts/backends not causal; original pretrainedcost unmeasured, not free.|
|20. Success/failure paired observed trajectories|[final_paired_observed_trajectories.png](../../reports/phase2_optimization/final_figures_20261130b/paired_trajectories/final_paired_observed_trajectories.png)|VERIFIED_FROZEN_DESCRIPTIVE|All4paired categories from transparent min-seed examples, inference42; same-seedFast20/AFDP, not population inference.|

## 每项实际附件与SHA

所有路径均为仓库根目录相对路径；JSON保留字节数、角色与完整SHA。PNG以外SVG/PDF仅在实际存在时列出，不声称每图均有所有格式。

### 1. Success–latency Pareto

- primary：[reports/phase2_optimization/F_analysis_20261130b/pusht_vs_fast20/independent_quality_latency.png](../../reports/phase2_optimization/F_analysis_20261130b/pusht_vs_fast20/independent_quality_latency.png)，57282字节，SHA256 `54dfeea2229cd52d0715c7e445a57e67efff2a287d28a14cd4d4a55a86823a49`。
- companion：[reports/phase2_optimization/final_figures_20261130b/all_measured_compat/quality_latency_pareto.png](../../reports/phase2_optimization/final_figures_20261130b/all_measured_compat/quality_latency_pareto.png)，130090字节，SHA256 `3bcb5917597626e149bc682dc89945cb288ea2ab5973e3375a79faf3b535d4fe`。
- source_receipt_or_data：[reports/phase2_optimization/F_analysis_20261130b/pusht_vs_fast20/analysis_manifest.json](../../reports/phase2_optimization/F_analysis_20261130b/pusht_vs_fast20/analysis_manifest.json)，4907字节，SHA256 `a72068c595e86e31b0fd5c0bcf346197e1dd02f12da6abf1d5ea5d81ad5565d5`。
- source_receipt_or_data：[reports/phase2_optimization/F_analysis_20261130b/pusht_vs_fast20/statistical_analysis.csv](../../reports/phase2_optimization/F_analysis_20261130b/pusht_vs_fast20/statistical_analysis.csv)，1750字节，SHA256 `1b67c53cb34f9a3df012505f15e44d19bfa99677c793b9b2972f7ce7e5964989`。

### 2. Solver NFE–success

- primary：[reports/phase2_optimization/newfinal_readable_B1_20261129a/solver_nfe_success.png](../../reports/phase2_optimization/newfinal_readable_B1_20261129a/solver_nfe_success.png)，156255字节，SHA256 `000e65caf2153c4725a399663acda4272b2378cd120a8738a8ae4d5b41f18674`。
- same_figure_format：[reports/phase2_optimization/newfinal_readable_B1_20261129a/solver_nfe_success.svg](../../reports/phase2_optimization/newfinal_readable_B1_20261129a/solver_nfe_success.svg)，77245字节，SHA256 `fd13eef3e8fb0d69e85c73af7135ded52831b42cb506f5d5de546837298a26a5`。
- same_figure_format：[reports/phase2_optimization/newfinal_readable_B1_20261129a/solver_nfe_success.pdf](../../reports/phase2_optimization/newfinal_readable_B1_20261129a/solver_nfe_success.pdf)，21972字节，SHA256 `0eb72fc99dc25a27337eeef97faae1a5afb9ec63e49f81d37d03b7f73dc0f330`。
- source_receipt_or_data：[reports/phase2_optimization/newfinal_readable_B1_20261129a/source.json](../../reports/phase2_optimization/newfinal_readable_B1_20261129a/source.json)，25590字节，SHA256 `c5afca8ba4c80ce118411745defdd5f35deea49b923f8f970694c584cf9ce254`。

### 3. Solver NFE–latency

- primary：[reports/phase2_optimization/newfinal_readable_B1_20261129a/solver_nfe_latency.png](../../reports/phase2_optimization/newfinal_readable_B1_20261129a/solver_nfe_latency.png)，223852字节，SHA256 `a3cf2420c0cab6af27af9dac7ff43237c80b57ccf6c492f9592879d5dca887de`。
- same_figure_format：[reports/phase2_optimization/newfinal_readable_B1_20261129a/solver_nfe_latency.svg](../../reports/phase2_optimization/newfinal_readable_B1_20261129a/solver_nfe_latency.svg)，80009字节，SHA256 `6817c4989277316e9f1f7851597f3b026d0484ea4664e27f403de77f12f281c9`。
- same_figure_format：[reports/phase2_optimization/newfinal_readable_B1_20261129a/solver_nfe_latency.pdf](../../reports/phase2_optimization/newfinal_readable_B1_20261129a/solver_nfe_latency.pdf)，22592字节，SHA256 `53a6c58b409ab149c91798f45af43670cb0528b66ad000c83e75b4786db13eef`。
- source_receipt_or_data：[reports/phase2_optimization/newfinal_readable_B1_20261129a/source.json](../../reports/phase2_optimization/newfinal_readable_B1_20261129a/source.json)，25590字节，SHA256 `c5afca8ba4c80ce118411745defdd5f35deea49b923f8f970694c584cf9ce254`。

### 4. Actual timestep grids

- primary：[reports/phase2_optimization/newfigures_20261129b/timestep_arrays.png](../../reports/phase2_optimization/newfigures_20261129b/timestep_arrays.png)，311030字节，SHA256 `caf348d9b95b86c10b3b4012f68b6aa5e377f2a7fa1101ca301e4d4bbced8c69`。
- same_figure_format：[reports/phase2_optimization/newfigures_20261129b/timestep_arrays.svg](../../reports/phase2_optimization/newfigures_20261129b/timestep_arrays.svg)，121130字节，SHA256 `5755b07d0253675f6feb5cec7a8624c6a8addfffafdd7fb1b2dac6db40576a8b`。
- source_receipt_or_data：[reports/phase2_optimization/newfigures_20261129b/diagnostic_source_hashes.json](../../reports/phase2_optimization/newfigures_20261129b/diagnostic_source_hashes.json)，769字节，SHA256 `5001d1ddb46d1337d7c867cce3dfe07c2fab701a164f48cd61491e4daefdf8f0`。

### 5. Actual adaptive NFE distribution

- primary：[reports/phase2_optimization/final_afdp_budget_panels_20261130/adaptive_nfe_distribution.png](../../reports/phase2_optimization/final_afdp_budget_panels_20261130/adaptive_nfe_distribution.png)，43461字节，SHA256 `ae9878ae8bc7aaf0cc0bb8756b98518e0227601c7a71039c67bdfdc8e532ae64`。
- same_figure_format：[reports/phase2_optimization/final_afdp_budget_panels_20261130/adaptive_nfe_distribution.svg](../../reports/phase2_optimization/final_afdp_budget_panels_20261130/adaptive_nfe_distribution.svg)，32957字节，SHA256 `405253c89da60407ae008f92aaf097dfe8cfb62b105c2f75a935e8bdc626c023`。
- same_figure_format：[reports/phase2_optimization/final_afdp_budget_panels_20261130/adaptive_nfe_distribution.pdf](../../reports/phase2_optimization/final_afdp_budget_panels_20261130/adaptive_nfe_distribution.pdf)，15327字节，SHA256 `5bae91f091da711700e2c882f0736487f184fb4c46a7e1fc710477a884a8dbb0`。
- source_receipt_or_data：[reports/phase2_optimization/final_afdp_budget_panels_20261130/source.json](../../reports/phase2_optimization/final_afdp_budget_panels_20261130/source.json)，840字节，SHA256 `d08771dce1dde99b62ead237c8a631b3c4f223ec65a8eb8a4b73098c1cee8390`。
- companion：[reports/phase2_optimization/final_figures_20261130b/afdp_actual/afdp_actual_budgets.png](../../reports/phase2_optimization/final_figures_20261130b/afdp_actual/afdp_actual_budgets.png)，86928字节，SHA256 `a2669ca5234f0a6e4e53cc0bdf3d2bf19e0cf19579d0c30cc2464fcd4a3cf2e7`。
- companion：[reports/phase2_optimization/final_figures_20261130b/afdp_actual/afdp_actual_budgets.svg](../../reports/phase2_optimization/final_figures_20261130b/afdp_actual/afdp_actual_budgets.svg)，60284字节，SHA256 `8417285a40723aa0955128cdf0b3ef89a8832c71650c6459df1695d2133acd1c`。
- companion：[reports/phase2_optimization/final_figures_20261130b/afdp_actual/afdp_actual_budgets.pdf](../../reports/phase2_optimization/final_figures_20261130b/afdp_actual/afdp_actual_budgets.pdf)，18872字节，SHA256 `7e014c3fd5d01d7a4f53f3742a2fa0f336182abb126862d3a43870a91d035fe9`。
- source_receipt_or_data：[reports/phase2_optimization/final_figures_20261130b/afdp_actual/derived_batch_calls.csv](../../reports/phase2_optimization/final_figures_20261130b/afdp_actual/derived_batch_calls.csv)，185851字节，SHA256 `e4f17adf2b604090ed7042ad3a48b50e9351f95bbf846a9ffdd9a5d9ece1dd37`。
- source_receipt_or_data：[reports/phase2_optimization/final_figures_20261130b/afdp_actual/source_receipt.json](../../reports/phase2_optimization/final_figures_20261130b/afdp_actual/source_receipt.json)，2031字节，SHA256 `e88fa67e1c058c67af036c3f8424996d0cc7f935eaadb8af94884b80945d3405`。

### 6. Provided/actual chunk distribution

- primary：[reports/phase2_optimization/final_afdp_budget_panels_20261130/adaptive_chunk_distribution.png](../../reports/phase2_optimization/final_afdp_budget_panels_20261130/adaptive_chunk_distribution.png)，81664字节，SHA256 `3b2a076fd9c7047e37e0f2a915ad0b2ad596a6420b988c5ae1b6fb58ea30288a`。
- same_figure_format：[reports/phase2_optimization/final_afdp_budget_panels_20261130/adaptive_chunk_distribution.svg](../../reports/phase2_optimization/final_afdp_budget_panels_20261130/adaptive_chunk_distribution.svg)，56997字节，SHA256 `c8ee839113edd90193fa45c0ee185ee990199f2e1bb17de01067bd1be47b08d7`。
- same_figure_format：[reports/phase2_optimization/final_afdp_budget_panels_20261130/adaptive_chunk_distribution.pdf](../../reports/phase2_optimization/final_afdp_budget_panels_20261130/adaptive_chunk_distribution.pdf)，17466字节，SHA256 `984c98e83385762f636412dd95e826b7b9a6cb16411ffc862a9adb6911817ace`。
- source_receipt_or_data：[reports/phase2_optimization/final_afdp_budget_panels_20261130/source.json](../../reports/phase2_optimization/final_afdp_budget_panels_20261130/source.json)，840字节，SHA256 `d08771dce1dde99b62ead237c8a631b3c4f223ec65a8eb8a4b73098c1cee8390`。
- companion：[reports/phase2_optimization/final_figures_20261130b/afdp_actual/afdp_actual_budgets.png](../../reports/phase2_optimization/final_figures_20261130b/afdp_actual/afdp_actual_budgets.png)，86928字节，SHA256 `a2669ca5234f0a6e4e53cc0bdf3d2bf19e0cf19579d0c30cc2464fcd4a3cf2e7`。
- companion：[reports/phase2_optimization/final_figures_20261130b/afdp_actual/afdp_actual_budgets.svg](../../reports/phase2_optimization/final_figures_20261130b/afdp_actual/afdp_actual_budgets.svg)，60284字节，SHA256 `8417285a40723aa0955128cdf0b3ef89a8832c71650c6459df1695d2133acd1c`。
- companion：[reports/phase2_optimization/final_figures_20261130b/afdp_actual/afdp_actual_budgets.pdf](../../reports/phase2_optimization/final_figures_20261130b/afdp_actual/afdp_actual_budgets.pdf)，18872字节，SHA256 `7e014c3fd5d01d7a4f53f3742a2fa0f336182abb126862d3a43870a91d035fe9`。
- source_receipt_or_data：[reports/phase2_optimization/final_figures_20261130b/afdp_actual/derived_batch_calls.csv](../../reports/phase2_optimization/final_figures_20261130b/afdp_actual/derived_batch_calls.csv)，185851字节，SHA256 `e4f17adf2b604090ed7042ad3a48b50e9351f95bbf846a9ffdd9a5d9ece1dd37`。
- source_receipt_or_data：[reports/phase2_optimization/final_figures_20261130b/afdp_actual/derived_active_environment_deliveries.csv](../../reports/phase2_optimization/final_figures_20261130b/afdp_actual/derived_active_environment_deliveries.csv)，1462814字节，SHA256 `77e8ed921ce87853a91f6ba6706e76418f6a1d96db96fdbf8f293116ccd7511c`。
- source_receipt_or_data：[reports/phase2_optimization/final_figures_20261130b/afdp_actual/source_receipt.json](../../reports/phase2_optimization/final_figures_20261130b/afdp_actual/source_receipt.json)，2031字节，SHA256 `e88fa67e1c058c67af036c3f8424996d0cc7f935eaadb8af94884b80945d3405`。

### 7. AF-DP ablation

- primary：[reports/phase2_optimization/final_B4_ablation_20261130a/B4_ablation_correct_labels.png](../../reports/phase2_optimization/final_B4_ablation_20261130a/B4_ablation_correct_labels.png)，152926字节，SHA256 `eaab92915286c25d544b8ea5451001823a35405d43a7355d7a32a1923c4522b6`。
- same_figure_format：[reports/phase2_optimization/final_B4_ablation_20261130a/B4_ablation_correct_labels.svg](../../reports/phase2_optimization/final_B4_ablation_20261130a/B4_ablation_correct_labels.svg)，103838字节，SHA256 `d6635f565f60c2905add713fe925d6b2d00b52720d736b390adb5cd0c5151906`。
- same_figure_format：[reports/phase2_optimization/final_B4_ablation_20261130a/B4_ablation_correct_labels.pdf](../../reports/phase2_optimization/final_B4_ablation_20261130a/B4_ablation_correct_labels.pdf)，21173字节，SHA256 `55c5089e5955729298fa6f5fd6704ad9f4a507721f83b315a2ad2d00a187b9d2`。
- source_receipt_or_data：[reports/phase2_optimization/final_B4_ablation_20261130a/b4_ablation_metrics.csv](../../reports/phase2_optimization/final_B4_ablation_20261130a/b4_ablation_metrics.csv)，1611字节，SHA256 `12ce37327ae180f38cf1ae453938b143d35bc5d30b73ea9a54db11d0b45a3edb`。
- source_receipt_or_data：[reports/phase2_optimization/final_B4_ablation_20261130a/source_receipt.json](../../reports/phase2_optimization/final_B4_ablation_20261130a/source_receipt.json)，7064字节，SHA256 `5f6e38ceb88e6d900e2a7d208b4aa34e4caa0d5d7beeb6005f40e4ad453ee937`。

### 8. Flow training and closed-loop

- primary：[reports/phase2_optimization/newfigures_20261129b/flow_training_closedloop.png](../../reports/phase2_optimization/newfigures_20261129b/flow_training_closedloop.png)，94714字节，SHA256 `b15bb83063b3432f4ad28850f86d8532aab5362daf4c224167750fbf67d2bc31`。
- same_figure_format：[reports/phase2_optimization/newfigures_20261129b/flow_training_closedloop.svg](../../reports/phase2_optimization/newfigures_20261129b/flow_training_closedloop.svg)，65921字节，SHA256 `b98fc250eef74e684ba093b1e00687f5d8be9ea9f45d7592440955a816f00f1f`。
- source_receipt_or_data：[reports/phase2_optimization/newfigures_20261129b/training_figure_catalogue.json](../../reports/phase2_optimization/newfigures_20261129b/training_figure_catalogue.json)，958字节，SHA256 `96a65c65a25c137e957fa51e3f028e3a158ea0fe634bebde8f0d3b57125a7baf`。

### 9. Progressive distillation

- primary：[reports/phase2_optimization/newfigures_20261129b/distillation_stages.png](../../reports/phase2_optimization/newfigures_20261129b/distillation_stages.png)，63011字节，SHA256 `938d6a8e056c36052b7f15ed4c966649867e328c8d6589af252d1acdba34d548`。
- same_figure_format：[reports/phase2_optimization/newfigures_20261129b/distillation_stages.svg](../../reports/phase2_optimization/newfigures_20261129b/distillation_stages.svg)，33974字节，SHA256 `63270c9e5984344cbffaf4f21341bfa9291ee52e0d2dcc908c8e90317e9eeef2`。
- companion：[reports/phase2_optimization/C2_cost_20261129b/C2_training_inference_cost.png](../../reports/phase2_optimization/C2_cost_20261129b/C2_training_inference_cost.png)，128035字节，SHA256 `cc3e62d9a246d60fe320aeb923e98a5790e47488a35000147b8eeeeb494e0467`。
- source_receipt_or_data：[reports/phase2_optimization/C2_cost_20261129b/source.json](../../reports/phase2_optimization/C2_cost_20261129b/source.json)，1803字节，SHA256 `ddae79bdce2873a90433eb95660ea98a7fbe231275da8fbee3f0dfd5eec35fa3`。

### 10. Expert/student state distribution

- primary：[reports/phase2_optimization/newfigures_20261129b/state_distribution_20261129a/expert_student_states.png](../../reports/phase2_optimization/newfigures_20261129b/state_distribution_20261129a/expert_student_states.png)，241401字节，SHA256 `d10d6fb4a3419d091512440e1f18e9c40580a6643d11e43d3d2d9337d31ad020`。
- same_figure_format：[reports/phase2_optimization/newfigures_20261129b/state_distribution_20261129a/expert_student_states.svg](../../reports/phase2_optimization/newfigures_20261129b/state_distribution_20261129a/expert_student_states.svg)，820157字节，SHA256 `750e9f9ea416a5e59cd3781497f1218f92315fe771fbd63517c23e401b5e88df`。
- source_receipt_or_data：[reports/phase2_optimization/newfigures_20261129b/state_distribution_20261129a/source.json](../../reports/phase2_optimization/newfigures_20261129b/state_distribution_20261129a/source.json)，2043字节，SHA256 `645cb23332555ee2ab09ebeb1f6bc74fd3a1df70e6703e8184c70a088130aac5`。

### 11. Student-state retraining

- primary：[reports/phase2_optimization/newfigures_20261129b/student_retraining.png](../../reports/phase2_optimization/newfigures_20261129b/student_retraining.png)，79433字节，SHA256 `5cc67d08fe03266969427621e5b093e1de8bce3582e3809ab89527c1f49e15a5`。
- same_figure_format：[reports/phase2_optimization/newfigures_20261129b/student_retraining.svg](../../reports/phase2_optimization/newfigures_20261129b/student_retraining.svg)，41439字节，SHA256 `29278850aa53dd39f9e17e10512610716e42dbda99e7a60b86dfee41431c1ff7`。
- source_receipt_or_data：[reports/phase2_optimization/newfigures_20261129b/training_figure_catalogue.json](../../reports/phase2_optimization/newfigures_20261129b/training_figure_catalogue.json)，958字节，SHA256 `96a65c65a25c137e957fa51e3f028e3a158ea0fe634bebde8f0d3b57125a7baf`。

### 12. GPU latency boxplots

- primary：[reports/phase2_optimization/final_figures_20261130b/all_measured_compat/gpu_latency_box.png](../../reports/phase2_optimization/final_figures_20261130b/all_measured_compat/gpu_latency_box.png)，98938字节，SHA256 `6c46054b8ffa322edf40ed04846dec8ec6702d459450a01d467c005f0c4a0068`。
- source_receipt_or_data：[reports/phase2_optimization/final_figures_20261130b/all_measured_compat/figure_catalogue.json](../../reports/phase2_optimization/final_figures_20261130b/all_measured_compat/figure_catalogue.json)，23638字节，SHA256 `18c48124b7ce705340b5fcf21d8f164fd587628975822a94cd53f7f2b19b3430`。

### 13. Batch throughput

- primary：[reports/phase2_optimization/batch_curves_20261129a/batch_throughput.png](../../reports/phase2_optimization/batch_curves_20261129a/batch_throughput.png)，149059字节，SHA256 `896145ce33c9b9a760ff3b07d64f06abb651972f9071ddebee975d8c0dd723ff`。
- same_figure_format：[reports/phase2_optimization/batch_curves_20261129a/batch_throughput.svg](../../reports/phase2_optimization/batch_curves_20261129a/batch_throughput.svg)，58101字节，SHA256 `b5865e25c3bba615dfae5f49112b61180e74fefbaff89c7d27b2828038e1d4aa`。
- same_figure_format：[reports/phase2_optimization/batch_curves_20261129a/batch_throughput.pdf](../../reports/phase2_optimization/batch_curves_20261129a/batch_throughput.pdf)，19464字节，SHA256 `c62add6bac768b735924e92ec93c55726745041accc6d3875e629a3e252c43ea`。

### 14. Batch allocated memory

- primary：[reports/phase2_optimization/batch_curves_20261129a/batch_memory.png](../../reports/phase2_optimization/batch_curves_20261129a/batch_memory.png)，107832字节，SHA256 `a104a1f961c5fe5e0de7e43f45217356b0b32f157bb8c590233a32113093d09d`。
- same_figure_format：[reports/phase2_optimization/batch_curves_20261129a/batch_memory.svg](../../reports/phase2_optimization/batch_curves_20261129a/batch_memory.svg)，58501字节，SHA256 `3e79f8998913fd9ac5f1559982c44492c73264ce4159c561a9a9d05fe70cd6a6`。
- same_figure_format：[reports/phase2_optimization/batch_curves_20261129a/batch_memory.pdf](../../reports/phase2_optimization/batch_curves_20261129a/batch_memory.pdf)，20127字节，SHA256 `2639ca5f3d7fe80bf1a4c7704b1b50fd23a3f3bc9f94c843002b8b2c6c07c292`。

### 15. Synchronous/asynchronous timing

- primary：[reports/phase2_optimization/final_readable_figures_20261129a/async_timing.png](../../reports/phase2_optimization/final_readable_figures_20261129a/async_timing.png)，211460字节，SHA256 `11388c9a6128e7723135e865a05bb637466bd6f6d3f682f8b67c70234d517dc5`。
- same_figure_format：[reports/phase2_optimization/final_readable_figures_20261129a/async_timing.svg](../../reports/phase2_optimization/final_readable_figures_20261129a/async_timing.svg)，159495字节，SHA256 `3c8ac9c437751a087a4be3f887ac752d8af7c0105c6221ca4e1bf29f9fa0d2f0`。
- source_receipt_or_data：[reports/phase2_optimization/final_readable_figures_20261129a/final_missing_catalogue.json](../../reports/phase2_optimization/final_readable_figures_20261129a/final_missing_catalogue.json)，3033字节，SHA256 `b47574c1af1f62c1fbaefee271e95f34d411ce4b31a7c1f91a6f3412ff3ff47a`。

### 16. Candidate short-proxy/full-tail ranking

- primary：[reports/phase2_optimization/e_fulltail_figures_20261130a/short_proxy_fulltail_success_ci.png](../../reports/phase2_optimization/e_fulltail_figures_20261130a/short_proxy_fulltail_success_ci.png)，53609字节，SHA256 `93401ae13578b5c63f487da3bc750427b5d23aaf90dd74e61258354e0531ffa5`。
- same_figure_format：[reports/phase2_optimization/e_fulltail_figures_20261130a/short_proxy_fulltail_success_ci.svg](../../reports/phase2_optimization/e_fulltail_figures_20261130a/short_proxy_fulltail_success_ci.svg)，44049字节，SHA256 `39296b1a06c3fe08b3872cadd2783172ae720ce519daa5dc25ef5f62596f7151`。
- companion：[reports/phase2_optimization/e_fulltail_figures_20261130a/nested_candidates_fulltail_success.png](../../reports/phase2_optimization/e_fulltail_figures_20261130a/nested_candidates_fulltail_success.png)，112368字节，SHA256 `18b5bd9e0e16d27fe5c7ed28f0add2a5f76f30d396ab06c6508cc9f417b3de06`。
- source_receipt_or_data：[reports/phase2_optimization/e_fulltail_figures_20261130a/aggregates.csv](../../reports/phase2_optimization/e_fulltail_figures_20261130a/aggregates.csv)，1807字节，SHA256 `60969bc04f00e6b53a0eb16df04cbd1350643b1743c7211e0b1fd676002a9374`。
- source_receipt_or_data：[reports/phase2_optimization/e_fulltail_figures_20261130a/source_receipt.json](../../reports/phase2_optimization/e_fulltail_figures_20261130a/source_receipt.json)，2216字节，SHA256 `bcc74a7bedafdb34f5098dc6bcd24b72f8310e7b37553295654d7d5ddc39e38e`。

### 17. Frozen paired confidence intervals

- primary：[reports/phase2_optimization/F_analysis_20261130b/pusht_vs_fast20/independent_paired_ci.png](../../reports/phase2_optimization/F_analysis_20261130b/pusht_vs_fast20/independent_paired_ci.png)，52331字节，SHA256 `1ae55b51442f336c5ae0c78a78e4826dd78de4c0e3a3034d517f133d06c7b0d5`。
- companion：[reports/phase2_optimization/F_analysis_20261130b/pusht_vs_dp100/independent_paired_ci.png](../../reports/phase2_optimization/F_analysis_20261130b/pusht_vs_dp100/independent_paired_ci.png)，57197字节，SHA256 `af2a8bb2a9f98cd12e765010f599e3faadcf664ab7eeb911b47d0cebda4c6804`。
- source_receipt_or_data：[reports/phase2_optimization/F_analysis_20261130b/pusht_vs_fast20/analysis_manifest.json](../../reports/phase2_optimization/F_analysis_20261130b/pusht_vs_fast20/analysis_manifest.json)，4907字节，SHA256 `a72068c595e86e31b0fd5c0bcf346197e1dd02f12da6abf1d5ea5d81ad5565d5`。
- source_receipt_or_data：[reports/phase2_optimization/F_analysis_20261130b/pusht_vs_fast20/statistical_analysis.csv](../../reports/phase2_optimization/F_analysis_20261130b/pusht_vs_fast20/statistical_analysis.csv)，1750字节，SHA256 `1b67c53cb34f9a3df012505f15e44d19bfa99677c793b9b2972f7ce7e5964989`。
- source_receipt_or_data：[reports/phase2_optimization/F_analysis_20261130b/pusht_vs_dp100/statistical_analysis.csv](../../reports/phase2_optimization/F_analysis_20261130b/pusht_vs_dp100/statistical_analysis.csv)，1749字节，SHA256 `55247731ec104de02265fde7ed7af980f583772bbb7e668673e25e52f44389b9`。

### 18. Frozen cross-task heatmap

- primary：[reports/phase2_optimization/final_cross_readable_20261130/cross_task_heatmap.png](../../reports/phase2_optimization/final_cross_readable_20261130/cross_task_heatmap.png)，116250字节，SHA256 `e36de7f1dc36e7b5797c708a9f35e30ab5866d292ae564d7ca4e9179e21e83be`。
- same_figure_format：[reports/phase2_optimization/final_cross_readable_20261130/cross_task_heatmap.svg](../../reports/phase2_optimization/final_cross_readable_20261130/cross_task_heatmap.svg)，71104字节，SHA256 `26a470df4808e30783b365224d3843c90c4bbbd69134d011cd41a6a75ed470c3`。
- same_figure_format：[reports/phase2_optimization/final_cross_readable_20261130/cross_task_heatmap.pdf](../../reports/phase2_optimization/final_cross_readable_20261130/cross_task_heatmap.pdf)，22114字节，SHA256 `3be3db3b67e5c7d5ee956498663f9b7acaeb21643affd478ec664796ec6fc5d9`。
- source_receipt_or_data：[reports/phase2_optimization/final_cross_readable_20261130/source.json](../../reports/phase2_optimization/final_cross_readable_20261130/source.json)，5718字节，SHA256 `42c6abe7f9adc8c3e52a4c11d046e93acc13a810ec56ce05ec89008d860f7141`。

### 19. Training cost/inference benefit

- primary：[reports/phase2_optimization/training_cost_overview_20261130a/training_cost_overview.png](../../reports/phase2_optimization/training_cost_overview_20261130a/training_cost_overview.png)，126398字节，SHA256 `acba08c1502c56f79d8a001030e63f996426939f06d8c79c2864500e0639e541`。
- same_figure_format：[reports/phase2_optimization/training_cost_overview_20261130a/training_cost_overview.svg](../../reports/phase2_optimization/training_cost_overview_20261130a/training_cost_overview.svg)，78156字节，SHA256 `17ab6449ac6b941b206fdff91080f237afd6a33174ded046a466b3993a3b1890`。
- same_figure_format：[reports/phase2_optimization/training_cost_overview_20261130a/training_cost_overview.pdf](../../reports/phase2_optimization/training_cost_overview_20261130a/training_cost_overview.pdf)，17424字节，SHA256 `e37f0b43367520784cea4a484eb975e7d13814f37a51d1035710fdcf65b0ba58`。
- companion：[reports/phase2_optimization/C2_cost_20261129b/C2_training_inference_cost.png](../../reports/phase2_optimization/C2_cost_20261129b/C2_training_inference_cost.png)，128035字节，SHA256 `cc3e62d9a246d60fe320aeb923e98a5790e47488a35000147b8eeeeb494e0467`。
- source_receipt_or_data：[reports/phase2_optimization/training_cost_overview_20261130a/training_cost_overview.csv](../../reports/phase2_optimization/training_cost_overview_20261130a/training_cost_overview.csv)，1428字节，SHA256 `9f03d3fc78e5d4e5fbd8f3ef973b3cc83f20e1aaa36870879d4b180eef8d760d`。
- source_receipt_or_data：[reports/phase2_optimization/training_cost_audit_20261130.json](../../reports/phase2_optimization/training_cost_audit_20261130.json)，20395字节，SHA256 `fd42976ffdd231c86de1f56b1965901c7b3ceb0e36c6f69f442b5b9a84e2dd87`。
- source_receipt_or_data：[reports/phase2_optimization/training_cost_audit_20261130.md](../../reports/phase2_optimization/training_cost_audit_20261130.md)，2977字节，SHA256 `630a132bc8c5432962d9a9a809e18950afde2da72c60bc95893d239b4b1c1494`。

### 20. Success/failure paired observed trajectories

- primary：[reports/phase2_optimization/final_figures_20261130b/paired_trajectories/final_paired_observed_trajectories.png](../../reports/phase2_optimization/final_figures_20261130b/paired_trajectories/final_paired_observed_trajectories.png)，619268字节，SHA256 `0bf5abd8994500d4469a41c095db03ca22acfb7dc8979d8b9100492016ce8102`。
- same_figure_format：[reports/phase2_optimization/final_figures_20261130b/paired_trajectories/final_paired_observed_trajectories.svg](../../reports/phase2_optimization/final_figures_20261130b/paired_trajectories/final_paired_observed_trajectories.svg)，191373字节，SHA256 `b68ab3435e5aed0f8f7d1d40cf962c66829a490eef04ab2ede5a472d67bba217`。
- same_figure_format：[reports/phase2_optimization/final_figures_20261130b/paired_trajectories/final_paired_observed_trajectories.pdf](../../reports/phase2_optimization/final_figures_20261130b/paired_trajectories/final_paired_observed_trajectories.pdf)，48270字节，SHA256 `8b6499ffd52a72764da25ac46300ef2bf8aa2439877efe58edc946a8fdc7a956`。
- companion：[reports/phase2_optimization/final_figures_20261130b/paired_trajectories/final_paired_recorded_rewards.png](../../reports/phase2_optimization/final_figures_20261130b/paired_trajectories/final_paired_recorded_rewards.png)，294606字节，SHA256 `69129a10ea4994e0361cd933c6fba9b4d4f3a2fbb2360dc05e0e5a7de2fb94e6`。
- source_receipt_or_data：[reports/phase2_optimization/final_figures_20261130b/paired_trajectories/selected_examples.csv](../../reports/phase2_optimization/final_figures_20261130b/paired_trajectories/selected_examples.csv)，367字节，SHA256 `33a3b83628e1c6e5905a005869d6162f5ee1953fa040f3cee9b907cb2f2549b0`。

## 范围守卫

- Frozen图使用合法B统计和修复Block集合；不得恢复旧100、混入开发表或隐藏Lift退化NI限定。
- 开发scatter补充图跨后端/任务/批次，不能直接推断纯算法优劣。
- 训练图为主要8配置，完整10项64000更新、1.307844循环GPU小时见审计伴随文件。
- 本目录不引用B版本视频，视频C解码、文字与全文件SHA快照另由主协调代理验收。