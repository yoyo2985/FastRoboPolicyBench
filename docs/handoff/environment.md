# 历史交接环境与复跑入口

本页记录交接时的原 WSL 布局。已验证的 Windows 复现入口见 [环境配置与复跑命令](../04_reproduce_commands.md)。

交接设备的 Windows Git、Python 3.12.7 和 NVIDIA GeForce RTX 5060 Laptop GPU 已识别。原 `D:\CPS-runtime` 和 Ubuntu 运行环境缺失。因此可以先在 Windows 查归档、看结果、核对文件。仿真复跑需要恢复 Linux/WSL2、上游代码及对应资源。

原实验记录为 WSL2 `CPS-Ubuntu`、PyTorch `2.1.2+cu121`、RTX 4060、FP32，使用已验证的 CUDA Graph 等执行优化。恢复前先向交接方索取原依赖锁定文件与上游提交哈希。当前显卡与原实验硬件不同，CUDA/PyTorch 组合需在新环境中实际验证，毫秒数也需单独测量。

1. 恢复 Linux/WSL2 和可用 CUDA。在 Linux 的 Python 环境验证 `torch.cuda.is_available()`。依赖入口参考 [RTI-DP reproduce 分支](https://github.com/RTI-DP/rti-dp/tree/reproduce)。上游分支是定位入口，精确提交由交接方确认。仿真依赖随任务变化，包含 Hydra/OmegaConf、NumPy、Diffusers、MuJoCo、Robomimic/Robosuite 等。
2. 根据下表恢复原布局。用 `records/public-model-sources.json` 定位公开权重和配置，用 `records/selected-protocol.json` 核对最终小模型哈希。Robomimic 任务需要原 `low_dim_abs.hdf5` 数据及环境元信息，原始低维数据与绝对动作版是否等效需核对。
3. 运行 `python tools/inspect_handoff.py check --task pusht --runtime-root /mnt/d/CPS-runtime` 并解决缺项。恢复后先运行一回合，验证观察、动作和结果落盘，再扩大评估。

| 原始位置（WSL） | 内容 |
| --- | --- |
| `/mnt/d/CPS-runtime/project/scripts/` | `scripts/archive/` 中的同名脚本 |
| `/mnt/d/CPS-runtime/project/third_party/rti-dp-paper/` | 上游 RTI-DP 复现版 |
| `/mnt/d/CPS-runtime/project/records/paper_alignment/manifest.json` | 原实验清单，参考 `records/original-protocol.json` |
| `/mnt/d/CPS-runtime/checkpoints/` | 公开 DP 权重，文件名见权重索引 |
| `/mnt/d/CPS-runtime/exports/RTI-DP_Reproduction_20261029_124703/02_RAW_RESULTS/<task>_state_dp_train0/` | `metadata.json` 与供 CUDA Graph/性能分析对照使用的 `first_observation.npz`；Push-T 的这两项可在本地归档的 `01_RTI_action_chunking/baselines/` 找到 |
| `/mnt/d/CPS-runtime/runs/horizon_gated_adapter12_20261111/<task>/train0/student.pt` | 本地归档 `03_新12步最终结果/models/<task>/student.pt` |
| `/mnt/d/CPS-runtime/datasets/multibench/<task>_ph_low_dim_abs.hdf5` | Lift、Can、Square、ToolHang、Transport 的评估数据 |

原脚本包含硬编码绝对路径。把检查命令换一个 `--runtime-root` 只会改变检查位置。选择其他运行根目录时，需要同步迁移代码与配置中的路径。恢复训练还需要教师数据缓存和历史运行产物，建议和原环境一起接收。

以下是原环境恢复后的冒烟命令示例，输出目录名称必须是新名称。

```bash
cd /mnt/d/CPS-runtime/project/scripts
/opt/cps/venv_multitask/bin/python evaluate_horizon_safe12_20261111.py \
  --task pusht --method new12 --label handoff_pusht_smoke --n 1 --batch 1 --seed 13000000
```

统一入口支持 `dp`、`rti`、`old10`、`new12`。原旧 12 步的结果保留在归档中。冒烟运行用于确认流程，正式对照采用项目协议的种子、批大小和完整场景。
