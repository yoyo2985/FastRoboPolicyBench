# D2：异步控制开发报告

状态：**DEVELOPMENT_ONLY / PARTIAL**。完成原比较360回合、墙钟轨迹补充40回合、真实年龄20回合及100ms睡眠20回合，共440；未获得实体机器人硬实时保证。

证据冻结于 `reports/phase2_optimization/live_snapshot_20261129c/runs/phase2_optimization/`。硬件为 NVIDIA GeForce RTX 3090，PyTorch 2.5.1+cu121。所有质量指标为 PushT state 仿真的开发场景结果；共同协议 F 尚未完成，本文不能作为最终五方法同协议胜负结论。历史快照不改写，失败记录保留。

表中 P95 是 summary 的 `prediction_ms_all_calls.p95`：带同步、含适配器输入输出的整批 predict 调用耗时，包含首调用；不是纯 CUDA kernel 时间。墙钟为 `evaluation_wall_seconds`，不是 P95 的另一种表示。峰值是 `peak_cuda_allocated_bytes`，不是设备全部占用或 reserved。不能将整批延迟除以 batch 并宣称单机器人响应时间。

## 原比较：360回合

证据 `d2_full_20261128a`。Fast/Flow各有sync、unaligned、aligned、gated四项×40回合，加period、delay两项×10回合，即每模型180、合计360。batch10、NFE10。实际request显示sync C8；异步模型规划C8但每次交付2步。因此原sync/async比较包含反馈频率变化，不能全部解释为线程重叠收益。

|配置|回合|成功|平均分|批量调用P95/ms|评估墙钟/s|峰值allocated/MiB|
|---|---:|---:|---:|---:|---:|---:|
|fast_aligned|40|23|0.9233|155.49|41.18|261.7|
|fast_delay|10|5|0.8790|311.92|16.07|261.7|
|fast_gated|40|23|0.9233|159.82|40.82|261.7|
|fast_period|10|2|0.6372|39.29|15.26|261.7|
|fast_sync|40|21|0.8631|99.62|24.51|261.7|
|fast_unaligned|40|6|0.6523|55.76|26.95|261.7|
|flow_aligned|40|9|0.8136|161.48|43.38|241.5|
|flow_delay|10|1|0.8096|303.01|16.12|241.5|
|flow_gated|40|9|0.8136|194.38|44.57|241.5|
|flow_period|10|2|0.6106|17.68|15.08|241.5|
|flow_sync|40|9|0.8136|96.71|25.61|241.5|
|flow_unaligned|40|7|0.7006|62.11|27.29|241.5|

Fast aligned的23/40相对sync21/40、unaligned6/40说明前缀对齐在本开发条件下值得保留；但aligned墙钟41.18s高于sync24.51s，P95也较高，不能报告为普遍端到端提速。Flow aligned与sync均9/40。gated在这组场景没有改变aligned的质量结果。period每观察步睡眠20ms，delay每后台任务额外睡眠50ms，两者模拟不同因素，不能作为真实设备负载或时限保证。

## 同反馈频率与真实墙钟补充：40回合

`D2_wall_20261129a` 每模型sync/aligned各10回合，sync C2、async规划8但交付2。补充场景与原开发场景重叠，不作为独立重复测量合并提高成功率置信度。

|配置|回合|成功|平均分|批量调用P95/ms|评估墙钟/s|峰值allocated/MiB|
|---|---:|---:|---:|---:|---:|---:|
|fast_aligned|10|5|0.8790|159.53|10.62|261.7|
|fast_sync|10|3|0.9370|95.95|17.48|261.7|
|flow_aligned|10|1|0.8096|194.87|12.19|241.5|
|flow_sync|10|0|0.2071|92.48|17.00|241.5|

`async_jobs.json` 中两项aligned均记录76个后台任务、总NFE760；发布到calls/summary的NFE为750，末尾未用于控制的任务也消耗计算。因此总预算必须用 `total_nfe_including_discarded`，不能只累计已交付调用。每项150次交付事件，其中38次blocking_fallback。记录的observation_age_steps均0；该字段只在接收新计划时计算，其余缓存交付默认0，不能解读为全部动作均使用零年龄观察。需要结合job的observation_tick、控制tick和动作前缀索引分析缓存老化。

现有墙钟轨迹不是待补模板：任务有submit_wall、start_wall、gpu_done_wall、after_delay_wall；事件有predict_start/end，wall_trace有observe时间。Fast首后台任务463.39ms、Flow513.69ms；二者第一项submit至worker启动的排队时间分别可从原JSON直接计算。adapter_inference_ms自提交开始并同步CUDA，含队列/CPU/设备等待，不能叫纯GPU执行时间。原360回合缺这些绝对时间戳，不能事后用tick伪造真实墙钟时间线。

## 线程与实时边界

当前 `async_control.py` 把 torch.inference_mode 与 autocast 放在真正执行base.predict的工作线程中，并记录worker_precision、worker_autocast_enabled、worker_actual_inference_mode。主线程上下文不会自动传入线程；早期仅包裹主线程的低精度配置不能视为有效低精度验证。墙钟补充记录实际worker FP32、autocast关闭、inference_mode关闭；autocast_dtype显示bfloat16但enabled=false，不意味着BF16正在使用。

观察在提交时复制；后台单线程独占策略推理，缓存前缀按延迟步数裁剪，耗尽/过旧/门控拒绝时显式阻塞，reset/close等待旧任务完成。默认period=0只是尽快运行的仿真。100ms调用阈值或period下两步执行预算只用于该协议的违约分析；不能用吞吐均摊值证明单机器人满足硬实时。

## 复现入口与待完成

原比较入口 `d2_queue.sh`，同C2反馈频率、真实时间戳补充入口 `d2_timeline_queue.sh`；实现为 `async_runner.py` 与 `async_control.py`。设置固定PY/检查点和全新OUTPUT运行对应脚本，并保留request/source_provenance、async_jobs、calls与episodes。剩余工作是共同F协议以及对动作持续期间实际观察年龄/时限违约的明确统计；不得把开发收益写成最终质量保证。

## 2026-11-30恢复证据：真实年龄与100ms睡眠补充40回合

证据根为 `reports/phase2_optimization/recovered_snapshot_20261130a/runs/phase2_optimization/`。`D2_actual_age_20261129a` 与 `D2_period100_20261129a` 每项10回合，共40；当前正式完成回合440。场景重复用于开发诊断，不是440个独立场景。修复前400回合的零年龄不能追溯改写。

真实年龄是每次交付时control_tick−cache_observation_tick；plan_action_offset为当前交付在原计划中的位置，alignment_offset为接收计划时丢弃前缀长度，temporal_misalignment_steps=年龄−动作偏移。CPU确定性夹具证明遥测修复前后动作数组不变；新增实际GPU运行仍受异步时序影响。

|运行|成功/10|平均分|墙钟/s|年龄mean/P95/max步|blocking/交付|完整任务/NFE|发布NFE|observe间隔P50/P95/max ms|
|---|---:|---:|---:|---|---:|---:|---:|---|
|D2_actual_age_20261129a/fast_aligned|5|0.8790|10.29|2.973/6/6|38/150|76/760|750|14.40/165.88/187.26|
|D2_actual_age_20261129a/flow_aligned|1|0.8096|11.09|2.973/6/6|38/150|76/760|750|15.07/168.16/208.71|
|D2_period100_20261129a/fast|3|0.6528|38.83|1.987/2/2|1/150|151/1510|1500|129.11/135.36/152.44|
|D2_period100_20261129a/flow|2|0.3922|38.80|1.987/2/2|1/150|151/1510|1500|127.40/132.83/135.47|


按表中运行顺序的偏移记录：
- 该运行alignment_offset取值[0]，plan_action_offset取值[0, 2, 4, 6]，temporal_misalignment_steps取值[0]。
- 该运行alignment_offset取值[0]，plan_action_offset取值[0, 2, 4, 6]，temporal_misalignment_steps取值[0]。
- 该运行alignment_offset取值[0, 2]，plan_action_offset取值[0, 2]，temporal_misalignment_steps取值[0]。
- 该运行alignment_offset取值[0, 2]，plan_action_offset取值[0, 2]，temporal_misalignment_steps取值[0]。

所有完整预算均在close等待末尾任务后累计，包含未用于交付/丢弃计划；保留原summary nfe与calls发布语义，不以小计替代后台实际工作量。100ms版本后台151任务/NFE1510，远高于无睡眠76/760，说明执行节奏改变了调度与预算，不能只把等待减少视为免费提速。

observe时间戳位于sleep之前，间隔包含100ms睡眠、仿真推进及调度开销；它不是严格100ms周期调度器。predict_start/end反映主线程等待，submit/start/gpu_done/after_delay对应后台生命周期；真实observe间隔和blocking表明不能以100ms sleep宣称硬周期或硬实时。新补充仍是FP32、batch10、NFE10、规划8/交付2的仿真开发证据。复现使用async_runner，两个模型各 `--episodes 10 --batch 10 --seed-start 28112800 --nfe 10 --chunk 8 --precision fp32`；period实验额外 `--period 0.1`，各输出写全新目录。
