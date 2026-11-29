# D3：批量推理与实时性开发报告

状态：**DEVELOPMENT_ONLY**；完成368回合。批量容量与吞吐趋势已测，单机器人硬实时及最终F比较未成立。

证据冻结于 `reports/phase2_optimization/live_snapshot_20261129c/runs/phase2_optimization/`。硬件为 NVIDIA GeForce RTX 3090，PyTorch 2.5.1+cu121。所有质量指标为 PushT state 仿真的开发场景结果；共同协议 F 尚未完成，本文不能作为最终五方法同协议胜负结论。历史快照不改写，失败记录保留。

表中 P95 是 summary 的 `prediction_ms_all_calls.p95`：带同步、含适配器输入输出的整批 predict 调用耗时，包含首调用；不是纯 CUDA kernel 时间。墙钟为 `evaluation_wall_seconds`，不是 P95 的另一种表示。峰值是 `peak_cuda_allocated_bytes`，不是设备全部占用或 reserved。不能将整批延迟除以 batch 并宣称单机器人响应时间。

## 实际批量与样本核算

`d3_full_20261128a` 包含DP100、Fast20、Flow10、adaptive(state NFE10/low6)，均C8、FP32 eager。B=1/4/10每配置20回合，B32每配置实际32回合。四个B32配置较20回合各增加12，所以设计实际为368而非名义320。原Flow B1观察形状错误未完成，主目录实际348回合；`d3_flow_batch1_retry_20261128a` 修正后独立20回合，合计368。失败原目录和log保留，不将失败占位计为成功完成。

|配置|回合|成功|平均分|批量调用P95/ms|评估墙钟/s|峰值allocated/MiB|
|---|---:|---:|---:|---:|---:|---:|
|adaptive_batch1|20|12|0.8814|125.63|76.77|294.0|
|adaptive_batch10|20|14|0.8131|94.58|11.47|261.7|
|adaptive_batch32|32|19|0.8785|94.06|11.68|264.0|
|adaptive_batch4|20|7|0.7513|116.47|27.46|261.1|
|dp_batch1|20|10|0.8888|980.91|589.69|294.0|
|dp_batch10|20|11|0.8613|900.76|72.12|261.7|
|dp_batch32|32|18|0.8780|928.88|42.09|264.0|
|dp_batch4|20|14|0.8957|912.89|166.53|261.1|
|fast_batch1|20|12|0.9149|192.69|114.61|294.0|
|fast_batch10|20|10|0.8512|189.93|19.15|261.7|
|fast_batch32|32|17|0.9051|200.48|15.49|264.0|
|fast_batch4|20|8|0.8517|183.41|38.99|261.1|
|flow_batch10|20|4|0.7095|94.75|12.84|241.5|
|flow_batch32|32|7|0.8035|94.42|12.99|267.8|
|flow_batch4|20|4|0.7088|92.97|23.23|234.8|

Flow B1重跑的20回合：成功5/20，平均分0.7116，整批P95 95.97ms，评估墙钟69.48s，峰值allocated118.9MiB，batch确为1。原 `flow_batch1` 失败不进入表中完成回合分母。

## 吞吐与反馈延迟是不同结论

DP100整批P95从B1的980.91ms到B32的928.88ms，批量吞吐提高并未把单次反馈等待降至约29ms；一批环境仍共同等待约929ms。Fast20从B1 192.69ms到B32 200.48ms，亦不支持按batch除法声称单机器人约6ms响应。Flow10在B1重跑95.97ms、B32 94.42ms，说明本配置整批成本近似不变，但不同样本数/控制轨迹下的评估墙钟不能直接当作同工作量加速比。

B1/4/10的开发场景为28112800–28112819；B32还包含28112820–28112831。若要解释batch对成功率的影响，需要先取共同前20场景逐回合配对。直接比较adaptive B10的14/20与B32的19/32或Fast12/20与17/32会混入场景组成差异。adaptive门控按批内最大状态变化/全批条件决定预算，batch改变会改变决策；其差异不只是同一计算的并行化。这里的adaptive state阈值默认0.03，与后续AFDP联合配置不同。

## 容量、尾批与失败证据

已完成B1/B4/B10/B32均有实际rollout_batch、episodes和逐回合记录；最大实测B32未发生CUDA OOM。不能据此声称3090不存在更大batch的OOM，也没有探测最大容量。峰值allocated如DP B1 294.0MiB、B32 264.0MiB不单调，受分配器/首次执行等影响，不能解释为B32模型权重更小。reserved、设备总显存和其他进程用量没有在该表测量。

本轮20可被4和10整除，B32直接运行32，未产生不足一整批的尾批；因此尚无“尾批也保持同样性能”的实测证据。需要专门用非整除回合数验证实际小尾批、静态graph形状兼容与峰值显存。已知失败是Flow B1观察维度兼容问题，证据为主目录failures.log/flow_batch1日志及独立重跑，不是OOM。不能将失败归因改写为显存不足。

## 复现入口

设置PY、全新OUTPUT、FLOW_CHECKPOINT，运行 `bash reproductions/phase2_optimization/d3_queue.sh`；脚本明确B32使用episodes32，其余20。Flow B1使用修正后的观察适配器并写入新目录，可用runner显式 `--policy flow --nfe 10 --batch 1 --episodes 20 --seed-start 28112800` 和固定checkpoint复现。核对 `request.json` 的policy/nfe/chunk/batch，`summary.json`的rollout_batch与timing_scope，`episodes.json`逐场景完整性，`calls.csv`实际动作数。冻结的source_provenance决定历史实现，当前源码变更需要新结果目录。最终五方法质量与延迟判断等待F同协议证据。
