# 选择性重新规划

## 进入条件

离线信号诊断 **VERIFIED**。在线门控 **NOT_STARTED**，两类信号均未达到进入门槛。Push-T 的 DDIM-20/C8 缩短了开发组墙钟，也有 12 个 A0 成功、A3 失败的场景，因此进入离线信号诊断。

Diffusion Policy 每轮用最新观察生成未来动作序列，再执行开环前缀。RTI-DP 在连续决策间复用动作计划。STEP 给扩散策略加了训练得到的热启动预测模块。三者为固定反馈频率、缓存和热启动的参照，本项目的触发器若进入验证，会限定为基于现有低维状态、无需新训练的最小对照。 [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) · [RTI-DP](https://github.com/RTI-DP/rti-dp) · [STEP](https://arxiv.org/abs/2602.08245)

## 触发信号的验证办法

在开发场景收集动作块边界处的两类信号。第一类是按 checkpoint 输入归一化计算的连续状态变化。第二类是上一轮首动作与它之前一块尾端的归一化动作变化。两类信号只从决策当时可见的状态和历史动作计算。固定观察前八轮，取第 3–8 轮信号均值。先排除在该窗口内就终止或成功的场景，再按总体失败、相对 A0 的成功转失败两种标签分组。后者只使用 A0 成功的场景。场景 seed 是统计单位。Push-T 以完整 batch10 分组，前 20 个开发场景用于校准，后 30 个用于复核。

进入在线测试的最低依据是两个开发子集分别至少有 5 个正样本和 5 个负样本，且同向 AUC 在两组都达到 0.65。在线对照采用相同动作块 C 的固定 DDIM-10/20/50、周期性提高去噪预算、及按信号提高去噪预算。正式种子只用于锁定配置后的评价。

## Push-T 开发组实测

用 A3 重放全部 50 个开发场景。与原 A3 运行逐场景比较，成败、结束步和首次成功步均一致，逐步奖励最大绝对差为 `7.77e-16`。两组各有 10/10、12/18 个总体失败/成功场景。限定在 A0 成功的场景后，各有 4/6、8/14 个 A3 失败/成功场景。表内 AUC 方向固定为信号值越高越可能失败。

| 信号 | 标签 | 校准 AUC | 复核 AUC |
| --- | --- | ---: | ---: |
| 观测变化 | 总体失败 | 0.330 | 0.519 |
| 动作块边界变化 | 总体失败 | 0.410 | 0.574 |
| 观测变化 | A0 成功时 A3 失败 | 0.292 | 0.616 |
| 动作块边界变化 | A0 成功时 A3 失败 | 0.417 | 0.563 |

总体失败的两项信号方向均在复核组变化。相对 A0 退化的校准组只有四个正样本，方向也无法跨两组保持。没有证据支持用这两项信号提高在线去噪预算。本轮因此保留固定少步策略，以及既有固定周期新12作为配对参考。 [实测信号与逐场景数据](../../reports/optimization/adaptive_signal_results.json)

原始运行保存于 `runs/optimization/trigger_probe_20261121a/`。使用与优化入口相同的 `PYTHONPATH` 和 `HF_HOME`，从仓库根目录运行以下命令。

```powershell
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.probe_replanning --task pusht --config A3 --reference runs/optimization/dev50_20261121a/dev50_pusht_A0 --output runs/optimization/new_trigger_probe
```
