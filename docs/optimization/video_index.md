# 演示视频索引

三类演示视频的元数据与本地路径。视频统一为 Push-T、10 fps 原速、公开 train0 EMA 权重、推理种子 42。视频为 batch1 单环境录制（评估器的视频入口限定），正式质量评估采用 batch10/batch2，两者的关系见下文"batch1 与 batch10 的分歧"。视频文件按项目约定保存在本地 `runs/` 下，不入库。

| 类型 | 文件 | 方法 | 任务 | 场景种子 | 控制步 | 成功 | 说明 |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| 成功案例 | `runs/optimization/evaluate/videos_flip3_20261122a/pusht_fast_dp/seed_13200026.mp4` | Fast DP（DDIM-20/C8） | Push-T | 13200026 | 201 | 是 | 快速策略 201 步完成整局 |
| 配对翻转 | `runs/optimization/video_review_20261122a/comparison_seed13200026.mp4` | DP-100 / Fast DP 并排 | Push-T | 13200026 | 300 / 201 | 否 / 是 | 同一场景 DP-100 得分 0.9978 差 0.2% 未达成功阈值，Fast DP 成功 |
| 失败案例 | `runs/optimization/video_review_20261121a/comparison_seed13200000.mp4` | DP-100 / DDIM-20/C8 / 新12 并排 | Push-T | 13200000 | 300 | 否×3 | 三者均失败，最大任务得分 0.006787 / 0 / 0.000185；核验见 [video_review.json](../../reports/optimization/video_review.json) |

成功与失败状态、控制步以各录制目录下的 `video_episode.json` 为准。翻转案例的配对方向来自独立验证的逐场景记录（`paired_flips.csv` 中 A0→A3 的 gain 种子），并经过 batch1 复现筛选（见下）。

## batch1 与 batch10 的分歧

正式质量评估用 batch10 同时推进 10 个场景，视频入口是 batch1 单环境。两者在同一种子上的动作存在批次规模级的微小数值差（CPU 预检实测物理动作最大绝对差 7.6e-5），Push-T 的接触动力学在成败边界场景上会把这个差异放大成结果翻转。因此视频不能逐场景替代正式配对记录，只能作为演示。

在 10 个正式翻转种子（batch10 下 A0 失败、A3 成功）上逐个做 batch1 复现探针，结果：

| 种子 | batch10 DP-100 | batch10 Fast | batch1 DP-100 | batch1 Fast | batch1 是否复现翻转 |
| --- | --- | --- | --- | --- | --- |
| 13200001 | 失败 0.9935 | 成功 73 步 | **成功 74 步** | **失败 0.9861** | 否（双向反转） |
| 13200015 | 失败 0.9922 | 成功 | 失败 0.9715 | 失败 0.7761 | 否 |
| 13200018 | 失败 0.9750 | 成功 | 失败 0.9983 | 失败 0.9727 | 否 |
| 13200020 | 失败 0.9898 | 成功 | 成功 1.0 | 失败 0.9100 | 否 |
| 13200023 | 失败 0.8532 | 成功 | 成功 1.0 | 失败 0.9912 | 否 |
| 13200026 | 失败 0.9930 | 成功 | 失败 0.9978 | 成功 1.0 | **是** |
| 13200032 | 失败 0.9730 | 成功 | 成功 1.0 | 成功 1.0 | 否（同成功） |
| 13200033 | 失败 0.9982 | 成功 | 失败 0.9435 | 失败 0.9742 | 否 |
| 13200040 | 失败 0.0 | 成功 255 步 | 失败 0.9868 | **失败 0.0** | 否（fast 反转） |
| 13200045 | 失败 0.9787 | 成功 | 成功 1.0 | 失败 0.9837 | 否 |

13200001 与 13200040 的 batch1 录像保留在 `runs/optimization/evaluate/videos_flip_20261122a/` 与 `videos_flip2_20261122a/`，作为该分歧的直接证据。10 个种子中只有 13200026 在 batch1 下保持翻转方向，本页的翻转视频选用它。这一分歧同时提醒：引用视频成败时须注明 batch1 口径；正式结论一律以 batch10/batch2 的配对记录为准。

## 录制方式

单场景视频用统一入口录制（当前仅支持 Push-T）：

```powershell
& .venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.evaluate --task pusht --policy fast_dp --video-seed 13200026 --tag videos_flip3_20261122a
```

并排合成用 [compare_video.py](../../reproductions/evaluation/compare_video.py)，保持原速与同帧率：

```powershell
& .venv/cps-sdp/Scripts/python.exe reproductions/evaluation/compare_video.py --output runs/optimization/video_review_20261122a/comparison_seed13200026.mp4 "DP-100=runs/optimization/evaluate/videos_flip3_20261122a/pusht_dp100/seed_13200026.mp4" "Fast DP=runs/optimization/evaluate/videos_flip3_20261122a/pusht_fast_dp/seed_13200026.mp4"
```
