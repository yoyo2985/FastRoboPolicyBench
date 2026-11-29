# D1：GPU 推理优化开发报告

状态：**DEVELOPMENT_ONLY**。完成320个闭环回合及16项真实权重纯推理微基准；共同协议F仍待完成。

证据冻结于 `reports/phase2_optimization/live_snapshot_20261129d/runs/phase2_optimization/`。硬件为 NVIDIA GeForce RTX 3090，PyTorch 2.5.1+cu121。所有质量指标为 PushT state 仿真的开发场景结果；共同协议 F 尚未完成，本文不能作为最终五方法同协议胜负结论。历史快照不改写，失败记录保留。

表中 P95 是 summary 的 `prediction_ms_all_calls.p95`：带同步、含适配器输入输出的整批 predict 调用耗时，包含首调用；不是纯 CUDA kernel 时间。墙钟为 `evaluation_wall_seconds`，不是 P95 的另一种表示。峰值是 `peak_cuda_allocated_bytes`，不是设备全部占用或 reserved。不能将整批延迟除以 batch 并宣称单机器人响应时间。

## 已完成的比较

主证据 `d1_full_20261128a/<配置>/request.json, summary.json, episodes.json, calls.csv`。Fast 和 Flow 均为 NFE=10、C=8、batch=10，每项20个相同开发场景（28112800–28112819），推理种子42。Fast 8项×20=160，Flow 6项×20=120，合计280；原 Flow graph / graph_tf32 两项不可用，不计为40个完成回合。新增Flow graph两项各20回合完成，当前闭环总数280+40=320。

|配置|回合|成功|平均分|批量调用P95/ms|评估墙钟/s|峰值allocated/MiB|
|---|---:|---:|---:|---:|---:|---:|
|fast_bf16|20|12|0.7789|121.86|17.18|395.3|
|fast_compile|20|10|0.8074|71.03|80.10|507.1|
|fast_fp16|20|9|0.7615|116.11|18.65|395.3|
|fast_fp32|20|9|0.8056|91.65|11.78|261.7|
|fast_graph|20|9|0.8056|63.74|9.54|276.2|
|fast_graph_tf32|20|9|0.8087|36.31|8.34|276.2|
|fast_inference|20|9|0.8056|88.29|11.47|261.7|
|fast_tf32|20|9|0.8087|135.91|15.74|282.8|
|flow_bf16|20|6|0.7415|172.13|19.09|126.4|
|flow_compile|20|4|0.7098|54.37|34.79|331.9|
|flow_fp16|20|5|0.7105|138.53|16.00|126.4|
|flow_fp32|20|4|0.7095|98.37|13.48|241.5|
|flow_inference|20|4|0.7095|115.06|14.93|241.5|
|flow_tf32|20|4|0.7117|104.55|13.77|91.0|

Fast **graph+TF32** 的36.31ms对应 `fast_graph_tf32`，普通 graph 为63.74ms，FP32 eager 为91.65ms；整批P95分别下降60.38%和30.45%。前两项与FP32均成功9/20，普通graph平均分也一致；graph+TF32平均分0.8087较0.8056微变，不能宣称逐位等价或最终质量改善。graph+TF32墙钟8.34s对11.78s，约降低29.2%，该比例与调用P95比例不同。

Fast compile 的稳态候选P95为70.84ms（原记录排除每组前6次调用），但首调用分组P95达66418.51ms，整体墙钟80.10s，明显高于FP32的11.78s。FP32首调用P95为431.89ms；graph为72.45ms，graph+TF32为41.69ms。Graph初始化/捕获可能位于闭环计时外，不能仅凭这些数值声称完整冷启动更快。Flow compile同样是P95 54.37ms而墙钟34.79s。必须将初始化、首预测、热身和稳定段分开报告。

BF16的12/20成功不能视为已证实优于FP32的9/20：这是小样本开发筛选，且平均分从0.8056降到0.7789。精度改变也可能改变后续闭环轨迹；不能用只比较相同初始输入的微小数值误差替代闭环验证。

## 计数审计与剩余工作

`graph_counter_audit_20261129b/graph_nfe_derived.json` 将原适配器计数与调度推导旁表对照：Fast两个graph配置记录NFE均760，等于76次预测×10。该证据是 recorded_adapter_nfe / derived_schedule_nfe 对照，**不是GPU profiler逐层hook实测**。保留早期审计及原summary；发现metadata计数问题时用旁表解释，不能以修正计数新增实验回合。

## 复现入口

服务端项目根目录下，使用该项目固定Python与检查点，设置 `PY`、新的 `OUTPUT`、`FLOW_CHECKPOINT` 后运行 `bash reproductions/phase2_optimization/d1_queue.sh`。入口 `runner.py` 实施同步计时与实际后端字段；`flow_graph.py` / `flow_graph_followup.py` 为Flow补充，`microbench.py` / `microbench_queue.sh` 为隔离微基准。必须使用新输出目录，按每项request与source_provenance固定版本复现，当前源码不能自动代表快照中的历史版本。

## Flow Graph补充：40回合

`D1_flow_graph_followup_20261129a` 为batch10、NFE10、C8、相同20开发场景。两项各20回合；原不可用占位保留、不计完成。以下为闭环适配器整批计时。

|配置|成功/回合|平均分|全调用P95/ms|组首调用P95/ms|排除前6次P95/ms|评估墙钟/s|startup/s|
|---|---:|---:|---:|---:|---:|---:|---:|
|Flow graph FP32|4/20|0.709469|35.108|36.028|35.105|8.204|6.614|
|Flow graph+TF32|4/20|0.711657|16.287|16.459|16.284|6.899|4.344|

相对原Flow FP32 eager 98.37ms，全调用P95分别约下降64.3%和83.4%；这是开发运行的实测比值，跨运行时序存在变化，不能作为重复试验的确定常数。两项allocated峰值均100.94MiB。普通graph内部warmup/capture/verification分别0.646/0.209/0.126秒；TF32分别0.672/0.225/0.118秒，startup还包括加载及其他设置，不能只报告capture成本。

`full_trajectory_parity.json` 为 VERIFIED：20场景80个保存数组同键；state、action、termination逐元素完全相同，reward按绝对1e-12、rtol0验收（存在浮点末位差异）。这验证普通FP32 graph与eager的保存轨迹，不代表TF32全轨迹逐位一致。TF32 helper的max_abs_error=0对应相同TF32设置下graph/eager比较，对FP32动作误差见下面微基准。

Flow graph记录NFE760=76次replay×10，来源为 `STATIC_GRAPH_VALIDATED_SCHEDULE`，不是重放时Python hook或GPU profiler逐层实测。summary中的通用Actual adapter counter文字不覆盖该专门声明。不同batch/device/dtype回退eager，固定形状验证不能推广到尾批。

## 16项独立真实权重微基准

逐一审查 `D1_microbench_20261129a/*/microbenchmark.json`：16项均VERIFIED_INFERENCE_ONLY，无failure；每项首预测1次、热身6次、稳定20次，稳定NFE全部10。闭环episodes0，不新增320回合计数。以下为固定真实初始观察、batch10的整批同步耗时；误差为返回动作对FP32的最大绝对差，不是成功率或归一化全计划误差。

|配置|backend设置/s|进程首预测/ms|稳态P50/ms|稳态P95/ms|稳态P99/ms|最大动作绝对误差|
|---|---:|---:|---:|---:|---:|---:|
|fast_bf16|0.000|207.82|117.55|121.76|122.47|0.86580658|
|fast_compile|1.988|49043.11|69.38|70.22|72.40|6.1035156e-05|
|fast_fp16|0.000|289.34|143.75|148.91|149.34|0.099273682|
|fast_fp32|0.000|98.72|92.44|101.92|104.87|0|
|fast_graph|0.336|64.23|62.56|63.06|64.30|0|
|fast_graph_tf32|0.362|35.01|31.22|31.39|31.40|0.061569214|
|fast_inference|0.000|91.03|83.35|86.08|88.24|0|
|fast_tf32|0.000|150.32|99.97|102.29|102.88|0.061569214|
|flow_bf16|0.000|239.40|131.04|135.64|136.52|1.0587769|
|flow_compile|1.812|36523.27|48.06|48.73|50.28|3.0517578e-05|
|flow_fp16|0.000|260.91|134.31|142.10|145.00|0.085494995|
|flow_fp32|0.000|118.17|112.93|116.27|116.73|0|
|flow_graph|0.619|35.10|32.01|32.02|32.03|0|
|flow_graph_tf32|0.679|16.27|14.11|15.35|15.97|0.036384583|
|flow_inference|0.000|98.82|90.70|134.31|135.67|0|
|flow_tf32|0.000|151.71|100.85|104.49|104.52|0.036384583|

完整可读附录 `reports/phase2_optimization/D1_microbenchmark_review_20261129d.csv` 包含16项状态、参考/候选权重加载、首预测及稳态误差、P50/P95/P99/max、实际TF32标记和峰值显存。参考模型先于候选加载，文件缓存可能已热，候选加载更快不能视为优化收益。固定输入微基准不推导闭环质量，亦不与闭环P95混为同一次测量。

compile backend设置只是lazy torch.compile包装构建：Fast1.988s、Flow1.812s；真正编译落在首预测49043.11ms与36523.27ms内。原JSON另有compiler_reported_compile_times_table，阶段可能重叠，不相加作为总耗时。每个compile子进程使用新私有Inductor/Triton缓存路径，驱动缓存未清理、GPU未冷启动，应称“私有编译缓存下进程首预测”，不能称完整冷GPU启动。Graph设置包含helper热身、capture和验证，首预测发生在这些初始化之后；应把一次性设置与稳态收益同时报告。

普通Fast/Flow graph对FP32动作误差均0；TF32分别0.06157/0.03638，BF16分别0.86581/1.05878，FP16分别0.09927/0.08549，compile分别6.10e-5/3.05e-5。非零误差不自动等于任务失败；VERIFIED_INFERENCE_ONLY表示流程记录有效，不能理解为后端数值等价或闭环质量过关。共同F仍pending。D2实际年龄补跑不在本更新内，仍保留已完成400回合口径。
