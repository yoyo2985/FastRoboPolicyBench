# D1：GPU 推理优化开发报告

状态：**DEVELOPMENT_ONLY / PARTIAL**。完成 280 个闭环回合；Flow CUDA Graph 补跑与隔离微基准待结果。

证据冻结于 `reports/phase2_optimization/live_snapshot_20261129c/runs/phase2_optimization/`。硬件为 NVIDIA GeForce RTX 3090，PyTorch 2.5.1+cu121。所有质量指标为 PushT state 仿真的开发场景结果；共同协议 F 尚未完成，本文不能作为最终五方法同协议胜负结论。历史快照不改写，失败记录保留。

表中 P95 是 summary 的 `prediction_ms_all_calls.p95`：带同步、含适配器输入输出的整批 predict 调用耗时，包含首调用；不是纯 CUDA kernel 时间。墙钟为 `evaluation_wall_seconds`，不是 P95 的另一种表示。峰值是 `peak_cuda_allocated_bytes`，不是设备全部占用或 reserved。不能将整批延迟除以 batch 并宣称单机器人响应时间。

## 已完成的比较

主证据 `d1_full_20261128a/<配置>/request.json, summary.json, episodes.json, calls.csv`。Fast 和 Flow 均为 NFE=10、C=8、batch=10，每项20个相同开发场景（28112800–28112819），推理种子42。Fast 8项×20=160，Flow 6项×20=120，合计280；原 Flow graph / graph_tf32 两项不可用，不计为40个完成回合。后续实现代码存在不能代替实际结果。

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

Flow graph闭环结果、独立纯推理微基准均待完成。微基准需要分别记录权重加载、后端建立、进程首预测、6次热身、20次稳定调用；compile使用独立Inductor/Triton缓存，驱动缓存未清理必须声明。它衡量固定观察输入性能，不新增闭环成功率样本，也不替代本表。

## 复现入口

服务端项目根目录下，使用该项目固定Python与检查点，设置 `PY`、新的 `OUTPUT`、`FLOW_CHECKPOINT` 后运行 `bash reproductions/phase2_optimization/d1_queue.sh`。入口 `runner.py` 实施同步计时与实际后端字段；`flow_graph.py` / `flow_graph_followup.py` 为Flow补充，`microbench.py` / `microbench_queue.sh` 为隔离微基准。必须使用新输出目录，按每项request与source_provenance固定版本复现，当前源码不能自动代表快照中的历史版本。
