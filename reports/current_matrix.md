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
| blockpush | [bc-rnn](../runs/cps_repro/bc-rnn_blockpush_holdout10_extension_timing_20261120_a/model_trace.json) | 1 | 1.259 | 0.516 | 0.474 | 0.701 | 0.516 | 0 | 0 | 13.104 |
| blockpush | [act](../runs/cps_repro/act_blockpush_holdout10_extension_timing_20261120_a/model_trace.json) | 2 | 3.606 | 3.546 | 3.468 | 4.085 | 1.773 | 0 | 0 | 13.245 |
| blockpush | [sdp](../runs/cps_repro/sdp_blockpush_holdout10_extension_timing_20261120_a/model_trace.json) | 8 | 94.623 | 95.817 | 94.929 | 100.362 | 11.977 | 50 | 50 | 17.830 |
| blockpush | [dp](../runs/cps_repro/dp_blockpush_holdout10_extension_timing_20261120_a/model_trace.json) | 8 | 486.149 | 487.039 | 486.778 | 488.348 | 60.880 | 100 | 100 | 34.916 |
| blockpush | [rti](../runs/cps_repro/rti_blockpush_holdout10_extension_timing_20261120_a/model_trace.json) | 1 | 512.329 | 21.048 | 17.944 | 18.584 | 21.048 | 100 | 3 | 19.205 |
| blockpush | [new12](../runs/cps_repro/new12_blockpush_holdout10_extension_timing_20261120_a/model_trace.json) | 2 | 484.384 | 90.544 | 6.520 | 487.373 | 45.272 | 100 | 1, 100 | 28.793 |
| lift | [bc-rnn](../runs/cps_repro/bc-rnn_lift_holdout10_extension_timing_20261120_a/model_trace.json) | 1 | 0.940 | 0.537 | 0.483 | 0.834 | 0.537 | 0 | 0 | 28.874 |
| lift | [act](../runs/cps_repro/act_lift_holdout10_extension_timing_20261120_a/model_trace.json) | 2 | 3.776 | 3.918 | 3.775 | 4.838 | 1.959 | 0 | 0 | 29.744 |
| lift | [sdp](../runs/cps_repro/sdp_lift_holdout10_extension_timing_20261120_a/model_trace.json) | 8 | 92.641 | 93.766 | 93.687 | 95.989 | 11.721 | 50 | 50 | 32.686 |
| lift | [dp](../runs/cps_repro/dp_lift_holdout10_extension_timing_20261120_a/model_trace.json) | 8 | 489.728 | 485.762 | 485.286 | 489.083 | 60.720 | 100 | 100 | 54.290 |
| lift | [rti](../runs/cps_repro/rti_lift_holdout10_extension_timing_20261120_a/model_trace.json) | 1 | 487.229 | 70.603 | 63.869 | 65.702 | 70.603 | 100 | 11 | 55.207 |
| lift | [new12](../runs/cps_repro/new12_lift_holdout10_extension_timing_20261120_a/model_trace.json) | 2 | 485.555 | 96.412 | 6.639 | 486.216 | 48.206 | 100 | 1, 100 | 46.999 |
| can | [bc-rnn](../runs/cps_repro/bc-rnn_can_holdout10_extension_timing_20261120_a/model_trace.json) | 1 | 0.891 | 0.513 | 0.474 | 0.672 | 0.513 | 0 | 0 | 33.578 |
| can | [act](../runs/cps_repro/act_can_holdout10_extension_timing_20261120_a/model_trace.json) | 2 | 3.727 | 3.583 | 3.509 | 4.332 | 1.803 | 0 | 0 | 33.930 |
| can | [sdp](../runs/cps_repro/sdp_can_holdout10_extension_timing_20261120_a/model_trace.json) | 8 | 94.052 | 93.163 | 92.639 | 95.524 | 11.723 | 50 | 50 | 37.940 |
| can | [dp](../runs/cps_repro/dp_can_holdout10_extension_timing_20261120_a/model_trace.json) | 8 | 488.731 | 486.903 | 486.847 | 488.886 | 61.266 | 100 | 100 | 57.525 |
| can | [rti](../runs/cps_repro/rti_can_holdout10_extension_timing_20261120_a/model_trace.json) | 1 | 490.089 | 89.793 | 86.966 | 89.133 | 89.793 | 100 | 15 | 68.296 |
| can | [new12](../runs/cps_repro/new12_can_holdout10_extension_timing_20261120_a/model_trace.json) | 2 | 484.340 | 88.572 | 6.627 | 486.212 | 44.579 | 100 | 1, 100 | 51.272 |
| square | [bc-rnn](../runs/cps_repro/bc-rnn_square_holdout10_extension_timing_20261120_a/model_trace.json) | 1 | 0.977 | 0.524 | 0.475 | 0.720 | 0.524 | 0 | 0 | 38.532 |
| square | [act](../runs/cps_repro/act_square_holdout10_extension_timing_20261120_a/model_trace.json) | 2 | 4.424 | 3.719 | 3.693 | 4.458 | 1.859 | 0 | 0 | 38.944 |
| square | [sdp](../runs/cps_repro/sdp_square_holdout10_extension_timing_20261120_a/model_trace.json) | 8 | 91.167 | 93.503 | 93.122 | 96.384 | 11.688 | 50 | 50 | 43.278 |
| square | [dp](../runs/cps_repro/dp_square_holdout10_extension_timing_20261120_a/model_trace.json) | 8 | 488.311 | 487.206 | 486.942 | 488.911 | 60.901 | 100 | 100 | 61.495 |
| square | [rti](../runs/cps_repro/rti_square_holdout10_extension_timing_20261120_a/model_trace.json) | 1 | 487.057 | 94.897 | 92.374 | 93.742 | 94.897 | 100 | 16 | 76.404 |
| square | [new12](../runs/cps_repro/new12_square_holdout10_extension_timing_20261120_a/model_trace.json) | 2 | 484.419 | 90.497 | 6.711 | 486.170 | 45.249 | 100 | 1, 100 | 54.955 |
| tool_hang | [bc-rnn](../runs/cps_repro/bc-rnn_tool_hang_holdout10_extension_timing_20261120_a/model_trace.json) | 1 | 1.048 | 0.493 | 0.466 | 0.708 | 0.493 | 0 | 0 | 63.705 |
| tool_hang | [act](../runs/cps_repro/act_tool_hang_holdout10_extension_timing_20261120_a/model_trace.json) | 2 | 3.761 | 3.590 | 3.464 | 4.330 | 1.795 | 0 | 0 | 65.773 |
| tool_hang | [sdp](../runs/cps_repro/sdp_tool_hang_holdout10_extension_timing_20261120_a/model_trace.json) | 8 | 93.080 | 93.316 | 93.238 | 95.099 | 11.665 | 50 | 50 | 71.312 |
| tool_hang | [dp](../runs/cps_repro/dp_tool_hang_holdout10_extension_timing_20261120_a/model_trace.json) | 8 | 486.176 | 487.069 | 487.123 | 488.413 | 60.884 | 100 | 100 | 117.299 |
| tool_hang | [rti](../runs/cps_repro/rti_tool_hang_holdout10_extension_timing_20261120_a/model_trace.json) | 1 | 492.589 | 101.017 | 98.230 | 101.512 | 101.017 | 100 | 17 | 140.371 |
| tool_hang | [new12](../runs/cps_repro/new12_tool_hang_holdout10_extension_timing_20261120_a/model_trace.json) | 2 | 485.474 | 90.820 | 6.663 | 488.251 | 45.410 | 100 | 1, 100 | 105.944 |
| transport | [bc-rnn](../runs/cps_repro/bc-rnn_transport_holdout10_extension_timing_20261120_a/model_trace.json) | 1 | 0.921 | 0.503 | 0.469 | 0.731 | 0.503 | 0 | 0 | 165.387 |
| transport | [act](../runs/cps_repro/act_transport_holdout10_extension_timing_20261120_a/model_trace.json) | 2 | 3.772 | 3.572 | 3.457 | 4.403 | 1.786 | 0 | 0 | 167.557 |
| transport | [sdp](../runs/cps_repro/sdp_transport_holdout10_extension_timing_20261120_a/model_trace.json) | 8 | 93.579 | 93.667 | 93.490 | 97.434 | 11.708 | 50 | 50 | 182.695 |
| transport | [dp](../runs/cps_repro/dp_transport_holdout10_extension_timing_20261120_a/model_trace.json) | 8 | 486.017 | 487.077 | 487.115 | 488.984 | 60.885 | 100 | 100 | 206.306 |
| transport | [rti](../runs/cps_repro/rti_transport_holdout10_extension_timing_20261120_a/model_trace.json) | 1 | 487.884 | 112.246 | 109.758 | 111.562 | 112.246 | 100 | 19 | 242.405 |
| transport | [new12](../runs/cps_repro/new12_transport_holdout10_extension_timing_20261120_a/model_trace.json) | 2 | 488.119 | 90.648 | 6.731 | 486.657 | 45.324 | 100 | 1, 100 | 194.825 |
