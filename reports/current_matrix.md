# 本机复跑进度

## 完整训练

| 任务 | BC-RNN 轮数 | ACT 轮数 | SDP 轮数 |
| --- | ---: | ---: | ---: |
| pusht | 80 | 42 | 50 |
| blockpush | 25 | 25 | 25 |
| lift | 25 | 22 | 25 |
| can | 25 | 25 | 25 |
| square | 25 | 25 | 25 |
| tool_hang | 25 | 25 | 25 |
| transport | 25 | 25 | 25 |

## 仿真质量

每格为成功回合数。破折号表示当前没有该方法的完整 50 回合结果。
历史开发种子和固定独立种子分列。独立结果不用于选权重。

### 历史开发种子 13000000–13000049

| 任务 | bc-rnn | bc-rnn-c2 | act | sdp | sdp-c2 | dp | rti | old10 | new12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pusht | 0/50 | 0/50 | 0/50 | 12/50 | 12/50 | 32/50 | 8/50 | 33/50 | 34/50 |
| blockpush | 0/50 | — | — | — | — | — | — | — | — |
| lift | 50/50 | — | 46/50 | — | — | — | — | — | — |
| can | 25/50 | — | — | — | — | — | — | — | — |
| square | 14/50 | — | 2/50 | — | — | — | — | — | — |
| tool_hang | 0/50 | — | — | — | — | — | — | — | — |
| transport | — | — | — | — | — | — | — | — | — |

### 独立种子 13100000–13100049

| 任务 | bc-rnn | bc-rnn-c2 | act | sdp | sdp-c2 | dp | rti | old10 | new12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pusht | 0/50 | 0/50 | 0/50 | 9/50 | 16/50 | 31/50 | 16/50 | 28/50 | 28/50 |
| blockpush | 0/50 | — | 0/50 | 0/50 | — | 11/50 | 9/50 | — | 11/50 |
| lift | 50/50 | — | 47/50 | 37/50 | — | 50/50 | 50/50 | — | 50/50 |
| can | 27/50 | — | 16/50 | 2/50 | — | 49/50 | 49/50 | — | 49/50 |
| square | 8/50 | — | 3/50 | 0/50 | — | 50/50 | 44/50 | — | 50/50 |
| tool_hang | 0/50 | — | 0/50 | 0/50 | — | 31/50 | 18/50 | — | 27/50 |
| transport | 0/50 | — | 0/50 | 0/50 | — | 44/50 | 31/50 | — | 42/50 |

逐回合与置信区间见 episode_details.csv 和 metrics.csv。配对翻转只纳入同任务同一套种子上的本机复跑。
timing.csv 保留全部口径和来源。历史 RTX 4060 的计时和本机批处理计时应各自引用。

## 本机分开计时

每个任务的单环境模型测试使用相同的预载状态序列，首决策包含策略缓冲初始化。
十场景墙钟采用独立种子 13100000–13100009。仅内存不足导致的实测中断标为内存不足。

| 任务 | 方法 | C | 首次 ms | 均值 ms | 中位数 ms | P95 ms | 每控制步 ms | 首次 NFE | 后续 NFE | 十场景秒 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pusht | [bc-rnn](../runs/cps_repro/bc-rnn_pusht_holdout10_isolated_timing_20261120_a/model_trace.json) | 1 | 1.822 | 1.106 | 1.019 | 1.775 | 1.106 | 0 | 0 | 3.210 |
| pusht | [bc-rnn-c2](../runs/cps_repro/bc-rnn-c2_pusht_holdout10_isolated_timing_20261120_a/model_trace.json) | 2 | 1.543 | 1.409 | 1.319 | 2.132 | 0.705 | 0 | 0 | 2.433 |
| pusht | [act](../runs/cps_repro/act_pusht_holdout10_isolated_timing_20261120_a/model_trace.json) | 2 | 9.641 | 7.005 | 6.810 | 9.566 | 3.503 | 0 | 0 | 3.536 |
| pusht | [sdp](../runs/cps_repro/sdp_pusht_holdout10_isolated_timing_20261120_a/model_trace.json) | 8 | 105.527 | 120.331 | 107.517 | 153.642 | 15.041 | 50 | 50 | 7.132 |
| pusht | [sdp-c2](../runs/cps_repro/sdp-c2_pusht_holdout10_sdp_c2_timing_20261120_a/model_trace.json) | 2 | 22.252 | 21.568 | 21.408 | 23.237 | 10.784 | 11 | 11, 12 | 5.123 |
| pusht | [dp](../runs/cps_repro/dp_pusht_holdout10_isolated_timing_20261120_a/model_trace.json) | 8 | 493.697 | 528.832 | 529.461 | 559.368 | 66.104 | 100 | 100 | 21.168 |
| pusht | [rti](../runs/cps_repro/rti_pusht_holdout10_isolated_timing_20261120_a/model_trace.json) | 1 | 523.991 | 23.370 | 19.946 | 23.174 | 23.370 | 100 | 3 | 8.730 |
| pusht | [old10](../runs/cps_repro/old10_pusht_holdout10_isolated_timing_20261120_a/model_trace.json) | 2 | 557.185 | 106.622 | 1.581 | 541.106 | 53.311 | 100 | 0, 100 | 17.666 |
| pusht | [new12](../runs/cps_repro/new12_pusht_holdout10_isolated_timing_20261120_a/model_trace.json) | 2 | 499.216 | 93.313 | 6.925 | 501.872 | 46.656 | 100 | 1, 100 | 15.748 |
| square | [bc-rnn](../runs/cps_repro/bc-rnn_square_holdout10_extension_timing_20261120_a/model_trace.json) | 1 | 0.977 | 0.524 | 0.475 | 0.720 | 0.524 | 0 | 0 | 38.532 |
