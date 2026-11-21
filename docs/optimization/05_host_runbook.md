# 主机会话执行手册：完成少步采样优化闭环

## 执行状态（2026-11-21，主机完成）

本页第 1–6 步已由 Windows 主机会话（RTX 5060）按序执行完毕，全部通过校验门禁：

- 预检通过；`dev50_20261121b` 四个配置 VERIFIED → 冻结 `reports/optimization/selections/transport.json`（提交 1128141，先于任何独立结果）。
- 独立验证 `independent_20261121a` 12 组 VERIFIED；计时 `timing_20261121a` 12 组 VERIFIED；报表与图已重新生成。
- 旧标签 `dev50_20261121a` 的中断 A0 记录（launch、log、30 条 partial_episodes）已整体存档到 `runs/optimization_archive/dev50_20261121a_transport_A0_interrupted/`，不参与任何报表。
- 结果与结论写在 [最终结论](04_final_conclusion.md) 和 [DDIM 与动作块分析](01_ddim_chunk_analysis.md)。

下面保留交接时定下的执行清单原文，作为本轮实验的执行记录。

本页是交接给 **有 Windows + RTX 5060 主机会话** 的执行清单。当前文档整理会话运行在无 GPU 的 Linux 沙箱中，无法调用 `.venv/cps-sdp`，因此这里只固定顺序、命令和判据，不包含新结果。

预计 GPU 墙钟 3.5—4.5 小时，全部串行。最长的两步是 Transport 的 50 场景开发组和 Transport 的 50 场景独立验证，各约 1.5—1.7 小时。

## 硬约束（先读，违反会让后续阶段直接报错）

1. **不要修改评估源码。** 两份已冻结的 selection 记录了 8 个文件的 SHA-256：`reproductions/adapters/fast_diffusion.py`、`reproductions/adapters/baselines.py`、`reproductions/evaluation/pusht.py`、`reproductions/evaluation/rollout.py`、`reproductions/evaluation/task_envs.py`、`reproductions/datasets/cps_tasks.py`、`scripts/archive/cuda_graph_execution.py`、`scripts/archive/dp_rollout_execution.py`。任一文件变化，`--phase independent/timing` 会抛出 `Evaluation sources or assets changed`。
2. **不要修改或重建 `reports/optimization/selections/pusht.json`、`blockpush.json`。** `transport.json` 目前不存在，必须在 Transport 开发组结束后用 `--freeze` 新建，不能手写。
3. **tag 只能用一次。** 运行目录已存在时 `run.py` 直接 `FileExistsError`。中断后用新 tag 重跑该任务的**全部候选配置**，不要只补一部分；配对分析按场景 seed 逐条对齐，混用批次或场景数会报错。
4. **批大小固定。** pusht、blockpush 用 10，transport 用 2。为提速改 batch 会改变配对条件，结果不能与开发组比较。
5. **GPU 串行。** 8 GB 显存，`--rollout-batch 10` 已是上限，不要并行起两个进程。
6. **先确认代码状态。** 开始前 `git status --short` 应为空（`runs/optimization/` 被忽略，`runs/` 下的新产物不会出现在 status 里）。

## 0. 预检

```powershell
cd E:\CPS\rti-dp-reproduction
$py = '.venv\cps-sdp\Scripts\python.exe'
git status --short
git log -1 --oneline
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
& $py tools\verify_optimization.py --allow-incomplete
```

期望：`torch 2.11.0+cu128 True NVIDIA GeForce RTX 5060 Laptop GPU`；校验输出 `OK`，只报告 `dev50_transport_A0 PARTIAL`。若出现 `source changed`，停止并回到本分支的提交版本，不要继续。

## 1. Transport 开发组（约 1.6—1.8 小时）

旧的 `dev50_20261121a` 中 A0 最后一条日志为 seed 13000033（完成 34/50 个场景，`partial_episodes.json` 只保留到 13000029），且 A3、A5、B0 从未开始。**用新标签重跑四个配置**，保证同一批次、同一 50 场景。

```powershell
& $py -m reproductions.optimization.run --phase dev50 --tasks transport --configs A0 B0 A3 A5 --tag dev50_20261121b
```

四个候选的含义：A0 = DP-100/C8 严格基线；B0 = 新 12 步复用控制器；A3 = DDIM-20/C8；A5 = DDIM-20/C4。选择依据见 [DDIM 与动作执行长度](01_ddim_chunk_analysis.md)：十场景筛选中 A3 成功 8/10，A5 成功 9/10，A5 反馈更频繁，A3 更省时。

完成后检查：

```powershell
& $py tools\verify_optimization.py --tag dev50_20261121b
```

四个 `*.launch.json` 都应为 `VERIFIED`。若某个是 `PARTIAL`/`BLOCKED`，换新标签（如 `dev50_20261121c`）重跑该任务全部四个配置。

用 `summary.json` 记录成功数与整组墙钟；这些数字要写进第 2 步的冻结理由。

## 2. 冻结 Transport 候选（不占 GPU）

把上一步的真实数字填进 reason，再执行。文件不存在才能创建；不要用编辑器手写。

```powershell
& $py -m reproductions.optimization.run --freeze reports/optimization/selections/transport.json --tasks transport --configs A0 B0 A3 A5 --selection-reason "dev50_20261121b: A0 <x>/50 with <s> s, B0 <y>/50 with <s> s, A3 <z>/50 with <s> s, A5 <w>/50 with <s> s. Retain the DDIM-20 pair spanning feedback frequency and cost."
```

之后 `& $py tools\verify_optimization.py` 应列出三份 selection 且无错误。冻结发生在任何 13200000–13200049 场景运行之前，这是独立验证成立的前提，不要在看到独立结果后回头改候选。

## 3. 三任务独立验证（约 1.8—2 小时）

每个任务使用自己的 selection 文件，种子 13200000–13200049，共 50 场景；A0 和 B0 作为同批对照。

```powershell
& $py -m reproductions.optimization.run --phase independent --selection reports/optimization/selections/pusht.json --tasks pusht --tag independent_20261121a
& $py -m reproductions.optimization.run --phase independent --selection reports/optimization/selections/blockpush.json --tasks blockpush --tag independent_20261121a
& $py -m reproductions.optimization.run --phase independent --selection reports/optimization/selections/transport.json --tasks transport --tag independent_20261121a
```

注意：同一 tag 下三条命令不会互相覆盖，因为输出目录带任务名。全部 `VERIFIED` 后再继续。

## 4. 计时（约 40 分钟）

计时阶段同时产出整批 batch10 墙钟和 batch1 同步模型轨迹，只用已冻结候选，10 个场景。

```powershell
& $py -m reproductions.optimization.run --phase timing --selection reports/optimization/selections/pusht.json --tasks pusht --tag timing_20261121a
& $py -m reproductions.optimization.run --phase timing --selection reports/optimization/selections/blockpush.json --tasks blockpush --tag timing_20261121a
& $py -m reproductions.optimization.run --phase timing --selection reports/optimization/selections/transport.json --tasks transport --tag timing_20261121a
```

## 5. 重新生成报表与图

```powershell
& $py -m reproductions.optimization.report
& $py -m reproductions.optimization.plot
```

输出：`reports/optimization/` 下的 `quality_results.csv`、`episode_details.csv`、`timing_results.csv`、`paired_flips.csv`、`pareto_comparison.csv`、`chunk_ablation.csv`、`failures.md`，以及 `pareto_independent.svg/.pdf/.png`。

`report.py` 依赖 numpy，只能在本机 venv 里跑。它按 phase、场景数、资产哈希和推理条件分组做配对翻转，缺一个候选不会污染其他任务。

## 6. 更新文档并提交

需要改的位置：

- [最终结论](04_final_conclusion.md) 的阶段状态表：Transport 开发组改为 VERIFIED，独立验证与计时改为 VERIFIED，并补一行结果摘要。
- [DDIM 与动作执行长度](01_ddim_chunk_analysis.md)：新增 Transport 50 场景表，与 Push-T、BlockPush 同格式。
- 本手册不记录结果；结果写入上面两页后，本页只保留执行状态。

```powershell
git add reports/optimization docs/optimization tools/verify_optimization.py
git commit -m "Complete Transport development group and independent few-step validation"
git push origin opt/few-step-dp
```

## 7. 预注册判据（看结果前先确认）

本节保留执行前的工程筛选规则。后验核查发现，这里把原 Prompt 的“整组减少至少 30%”放宽成“明显低于 A0”。因此最终目标达成情况须同时报告原始阈值。Wilson 区间重叠只属于此处的描述性筛选规则，不能据此证明非劣或等效。实际 50 场景的配对差异、不确定性和原始速度目标见 [最终结论](04_final_conclusion.md)。

质量以同任务、同 50 场景的配对比率为准，速度以 batch10 整组墙钟和 `model_ms_per_control` 为准。

| 判据 | 可接受 | 需降级表述 |
| --- | --- | --- |
| 相对 A0 的成功数差 | ≥ −5 个百分点，且 Wilson 区间与 A0 重叠 | 低于 −5 个百分点 |
| 相对 B0 的成功数差 | 不低于 B0 的 5 个百分点 | 明显低于 B0 |
| 速度 | batch10 明显低于 A0，NFE/控制步与配置一致 | 只有单次调用变快、整组不变 |
| 样本 | 50 个新场景、无重复 seed | 少于 50 或复用开发 seed |

三种可能结局都要如实写：少步采样全面成立；只在部分任务成立；独立组不复现开发组。第三种不是失败，但必须撤销“可替代 DP-100”的表述，只保留开发组观察。

## 8. 本手册范围外

- SDP 缓冲区历史槽未接收 `add_noise` 返回值的实现差异，需要新增轨迹记录才能量化，仍为 NOT_STARTED（见[模仿策略失败诊断](02_failure_diagnosis.md)）。不要把它混进本轮 DDIM 结论。
- 自适应重规划已按门槛关闭，不需要再跑在线对照。
- 七任务全量 DDIM 筛选未排期；本轮只覆盖 Push-T、BlockPush、Transport。
