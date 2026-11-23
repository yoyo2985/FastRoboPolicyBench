# 状态分布诊断 — PARTIAL

使用原EMA正常器，将实际20维观察与专家训练回合构建的cKDTree比较。专家留出样本NN距离P95=0.5588456708248022。距离不是动作正确性判据，只有两个旧开发场景、batch2。

```json
{
  "expert_validation_nn_median": 0.1545911132183741,
  "expert_validation_nn_p95": 0.5588456708248022,
  "scenarios": [
    {
      "method": "step2",
      "seed": 13000000,
      "score": 0.0,
      "nn_median": 0.6088445821620352,
      "nn_p95": 0.6629922488567489,
      "nn_first50_mean": 0.5296647897498278,
      "nn_last50_mean": 0.6078082000619722,
      "action_change_median": 12.73134994506836,
      "action_change_p95": 28.67012844085692,
      "action_change_below1px_fraction": 0.0033444816053511705,
      "fraction_above_expert_p95": 0.8504983388704319
    },
    {
      "method": "step2",
      "seed": 13000001,
      "score": 0.6660038460518688,
      "nn_median": 0.31320034365237354,
      "nn_p95": 0.7220362046196683,
      "nn_first50_mean": 0.42566666828440775,
      "nn_last50_mean": 0.6999440360699124,
      "action_change_median": 6.020592212677002,
      "action_change_p95": 20.462878799438442,
      "action_change_below1px_fraction": 0.016722408026755852,
      "fraction_above_expert_p95": 0.2159468438538206
    },
    {
      "method": "step4",
      "seed": 13000000,
      "score": 0.0,
      "nn_median": 1.5539161017599148,
      "nn_p95": 1.6544844657629223,
      "nn_first50_mean": 1.1460018813865593,
      "nn_last50_mean": 1.6480973151156808,
      "action_change_median": 9.627938270568848,
      "action_change_p95": 27.30304832458492,
      "action_change_below1px_fraction": 0.0033444816053511705,
      "fraction_above_expert_p95": 0.9634551495016611
    },
    {
      "method": "step4",
      "seed": 13000001,
      "score": 0.39975240223172315,
      "nn_median": 0.6335737654071536,
      "nn_p95": 0.7020303053313791,
      "nn_first50_mean": 0.6166674311897603,
      "nn_last50_mean": 0.14554046919915894,
      "action_change_median": 5.344412803649902,
      "action_change_p95": 16.74194145202636,
      "action_change_below1px_fraction": 0.030100334448160536,
      "fraction_above_expert_p95": 0.6877076411960132
    },
    {
      "method": "fast20_c8",
      "seed": 13000000,
      "score": 0.9841748690537314,
      "nn_median": 0.07664860025611961,
      "nn_p95": 0.30970810540633287,
      "nn_first50_mean": 0.23678178569941,
      "nn_last50_mean": 0.08762387993514417,
      "action_change_median": 6.262377738952637,
      "action_change_p95": 22.02636547088623,
      "action_change_below1px_fraction": 0.026755852842809364,
      "fraction_above_expert_p95": 0.0
    },
    {
      "method": "fast20_c8",
      "seed": 13000001,
      "score": 0.995629455588179,
      "nn_median": 0.11803741716293414,
      "nn_p95": 0.600153446211125,
      "nn_first50_mean": 0.5052239218218991,
      "nn_last50_mean": 0.07344840397310161,
      "action_change_median": 7.675845146179199,
      "action_change_p95": 23.413509750366185,
      "action_change_below1px_fraction": 0.020066889632107024,
      "fraction_above_expert_p95": 0.09634551495016612
    }
  ]
}
```

STEP2/4在多个时段比Fast20访问离专家更远的区域，为分布偏移提供描述性证据；不证明它是闭环失败唯一或主要原因。尚未在这些学生状态上进行离线教师候选查询。
