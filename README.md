# RTI-DP 复现与 12 步计划复用

这是接手的 RTI-DP 实验工程。项目在机器人仿真中对比完整扩散规划、RTI 和缓存计划修正，目标是在保持控制表现的同时减少重复规划。论文方法来自 [RTI-DP](https://github.com/RTI-DP/rti-dp)，基础策略来自 [Diffusion Policy](https://github.com/real-stanford/diffusion_policy)。项目继承的代码和实验记录保留来源，贡献归属待交接确认。

| 位置 | 用途 |
| --- | --- |
| `scripts/archive/` | 交接包里的 25 个原始 Python 脚本，保持原始字节，包含历史绝对路径 |
| `records/` | 公开权重索引、原始实验协议、最终结果对比表和交接核查摘要 |
| `docs/` | 环境恢复说明和本地资源索引 |
| `tools/` | 标准库工具，用于核验和展开归档，以及检查复跑所需文件 |
| `local/archives/` | 本地归档索引、完整实验、模型和视频 |

第一次接手，先看 [环境与复跑入口](docs/environment.md)。下面的命令可在 Windows 文件夹中直接运行，需要 Python 3.10 或更新版本，使用已有的交接压缩包。

```powershell
python tools/inspect_handoff.py unpack "..\RTI原论文Chunking与新旧12步探索_完整资料包.zip" "..\PPT用视频与封面.zip"
python tools/inspect_handoff.py check --task pusht
```

新 12 步方案每 12 个控制步完整规划一次，中间每 2 步通过一次冻结扩散模型前向与小网络修正旧计划。七任务最终质量结果是每任务一组权重、50 个开发验证场景。计时对照采用相同 10 场景、batch10。新方案在该计时口径下比 DP-100 少用时 14.5%–27.9%，Transport 成功数仍低于 DP-100。
