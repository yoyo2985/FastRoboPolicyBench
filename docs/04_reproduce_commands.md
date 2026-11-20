# 本轮复跑命令

在 `E:\CPS\rti-dp-reproduction` 下使用 PowerShell。以下环境命令假定基础 Python 3.12 已装有适配本机的 CUDA PyTorch 以及 torchvision。当前机器已验证 torch 2.11.0+cu128；现成的隔离环境在 `.venv/cps-bc-rnn`。 [PyTorch 安装页](https://pytorch.org/get-started/locally/)

首次恢复环境和数据时运行下面的命令。已配置的本机可从下一段开始。

```powershell
python -m venv --system-site-packages .venv/cps-bc-rnn
$p = '.venv/cps-bc-rnn/Scripts/python.exe'
$release = curl.exe -fsSL 'https://pypi.org/pypi/wrapt/1.17.3/json' | ConvertFrom-Json
$wrapt = $release.urls | Where-Object filename -Like '*cp312-cp312-win_amd64.whl'
& $p -m pip install --no-deps 'zarr==2.18.7' 'numcodecs==0.15.2' 'asciitree==1.0.0' 'fasteners==0.20' 'deprecated==3.0.1' 'termcolor==3.1.0' ($wrapt.url + '#sha256=' + $wrapt.digests.sha256)

New-Item -ItemType Directory -Force third_party, datasets/cps_repro | Out-Null
$release = curl.exe -fsSL 'https://pypi.org/pypi/robomimic/0.3.0/json' | ConvertFrom-Json
$source = $release.urls | Where-Object packagetype -eq 'sdist'
$archive = 'third_party/robomimic-0.3.0.tar.gz'
curl.exe -fSL --retry 2 --output $archive $source.url
if ((Get-FileHash $archive).Hash -ne 'B60C1A196469F898A807258EA7943ADCB52C6521777ABAE7FCCF92B509F6490A') {
    throw 'robomimic 源码包 SHA-256 不匹配'
}
tar.exe -xf $archive -C third_party

$demo = 'datasets/cps_repro/pusht-official.zip'
curl.exe -fSL --retry 2 --output $demo https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip
if ((Get-FileHash $demo).Hash -ne '63D52A114A3F010861F0181309D165B7D69133CCAE426ECE2FC94CAED147BDF9') {
    throw 'Push-T 演示 SHA-256 不匹配'
}
```

运行一次新冒烟并核对测试。输出名称每次另取。

```powershell
$p = '.venv/cps-bc-rnn/Scripts/python.exe'
$env:PYTHONPATH = (Resolve-Path third_party/robomimic-0.3.0).Path
& $p -c "import torch; print(torch.__version__, torch.cuda.get_device_name(), torch.ones(1,device='cuda').item())"
& $p -m unittest discover -s reproductions/tests -v
$run = 'runs/cps_repro/bc_rnn_pusht_smoke_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
& $p -m reproductions.train.bc_rnn_smoke --archive datasets/cps_repro/pusht-official.zip --config reproductions/configs/bc_rnn/pusht_smoke.json --output $run --device cuda
```

## 恢复上游、训练和评估

三组程序在 `.venv/cps-bc-rnn`、`.venv/cps-act`、`.venv/cps-sdp` 执行，共用本机 CUDA PyTorch。运行命令针对当前已配置工程，七任务公开原数据下载和校验如下。

```powershell
# 新机器先完成本节上方的基础 Python、PyTorch 和 robomimic 安装。
./reproductions/setup_windows.ps1
python -m reproductions.fetch_upstream rti
python -m reproductions.fetch_upstream act
python -m reproductions.fetch_upstream sdp
curl.exe -fSL --output datasets/cps_repro/block-pushing-official.zip https://diffusion-policy.cs.columbia.edu/data/training/block_pushing.zip
python -m reproductions.fetch_assets --output datasets/cps_repro/multibench --chunk-bytes 2097152 demos
foreach ($task in 'pusht','square','lift','can','blockpush','tool_hang','transport') {
    python -m reproductions.recover_public_ema --task $task --output "checkpoints/cps_repro/$task-train0-ema.ckpt"
}
```

运行旧10和新12需要本地交接归档。原工程的 `local/archives/experiments/` 已就绪。新检出中应先按根目录 README 恢复该归档，校验七个最终小模型的哈希。DP-100、RTI、旧10和新12共享各任务的公开 EMA。

下面是按完成配置复跑的命令。标签取新名字，检查点标签引用对应训练目录。

```powershell
./reproductions/run_suite.ps1 -Task pusht -Method bc-rnn,act,sdp -Tag pusht_retrain -Train
./reproductions/run_suite.ps1 -Task pusht -Method bc-rnn,bc-rnn-c2,act,sdp,dp,rti,old10,new12 -Tag pusht_quality_replay -CheckpointTag pusht_retrain -Evaluate

$extensionTasks = 'square','lift','can','blockpush','tool_hang','transport'
./reproductions/run_suite.ps1 -Task $extensionTasks -Method bc-rnn,act,sdp -Tag extension_retrain -Train -Evaluate
./reproductions/run_suite.ps1 -Task $extensionTasks -Method dp,rti,new12 -Tag extension_baseline_replay -Evaluate -DevelopmentEpisodes 0

./reproductions/run_suite.ps1 -Task pusht -Method bc-rnn,bc-rnn-c2,act,sdp,dp,rti,old10,new12 -Tag timing_replay -CheckpointTag pusht_retrain -Evaluate -DevelopmentEpisodes 0 -HoldoutEpisodes 10 -Batch10
./reproductions/run_suite.ps1 -Task $extensionTasks -Method bc-rnn,act,sdp,dp,rti,new12 -Tag extension_timing_replay -CheckpointTag extension_retrain -Evaluate -DevelopmentEpisodes 0 -HoldoutEpisodes 10 -Batch10

& .venv/cps-bc-rnn/Scripts/python.exe -m reproductions.update_reports
& .venv/cps-bc-rnn/Scripts/python.exe -m reproductions.verify_runs
```

计时命令在 GPU 空闲时单独运行。`-Batch10` 同时测量固定观察的 CUDA 同步单环境推理和十个场景的仿真墙钟。若仿真器实际报告内存不足，会生成对应 `batch10_error.json` 并继续测单环境推理。

Push-T SDP 用 `reproductions.train.sdp_pusht --smoke` 时按原宽度执行两样本的前反向、两次缓冲推进和 reset 确定性验证。同样用 `reproductions.train.act_pusht --smoke` 启动 ACT 首批检查；`--task`、`--archive`、`--config` 与对应 `--output` 和训练入口一致。完成的命令、环境和数据见相应运行的 JSON 或批处理日志。

修复 BlockPush 的 ACT 输入后，实际将 BlockPush、ToolHang、Transport 的 ACT 训练使用新标签 `extension_20261120_b`，其余扩展权重保存在 `extension_20261120_a`。对应评估命令用 `-CheckpointTag` 指定训练标签。为保留失败日志，同标签目录已存在时换用新标签。

SDP 两动作配置的最小复现使用 `reproductions/configs/sdp/pusht_c2.json`，并传 `--smoke --compact-smoke`。该运行只测原生训练和缓冲推进。完整两动作复现使用 `run_suite.ps1 -Task pusht -Method sdp-c2 -Tag sdp_c2_20261120_a -Train -Evaluate`，保持完整 C=8 结果的原标签。

原生 SDP 缓冲区与共享仿真适配器的测试命令如下。在 ACT 隔离环境使用同一测试入口可以额外运行 LeRobot 的状态映射检查。

```powershell
$env:HF_HOME = (Resolve-Path local/cps_repro).Path + '\hf-cache'
$shared = (Resolve-Path .venv/cps-bc-rnn/Lib/site-packages).Path
$sdp = (Resolve-Path third_party/sdp-c4e78d6401a7972eddaf3ea89c36a6ff0cdeba29).Path
$rb = (Resolve-Path third_party/robomimic-0.3.0).Path
$env:PYTHONPATH = "$sdp;$rb;$shared"
& .venv/cps-sdp/Scripts/python.exe -m unittest discover -s reproductions/tests -v
$env:PYTHONPATH = $shared
& .venv/cps-act/Scripts/python.exe -m unittest discover -s reproductions/tests -v
```
