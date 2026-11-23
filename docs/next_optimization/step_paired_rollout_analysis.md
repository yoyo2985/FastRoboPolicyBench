# 配对闭环轨迹 — VERIFIED（开发诊断）

|方法|成功/10|均分|模型ms/控制步|P95 ms|整组秒|NFE峰值|
|---|---:|---:|---:|---:|---:|---:|
|fast20_c2|3|0.9836|11.229|203.08|32.64|20|
|fast20_c8|4|0.9083|3.245|208.30|10.52|20|
|low_noise4_3000|0|0.2236|2.470|49.13|10.31|4|
|new12|5|0.9224|12.240|990.68|28.66|100|
|step4_1080|4|0.8115|2.970|49.40|9.97|4|
|step4_3000|4|0.8133|2.956|48.25|9.77|4|


协议：GPU1 RTX3090，torch2.5.1+cu121，eager，batch10；诊断种子13600000–13600009已观察过，不作为独立测试。控制时域300步，推理seed42。计时只用capture_off；同步TimedPolicy包含适配IO。ms/控制步分母为整批实际动作总数，不是batch1延迟。C2与C8分列，不把反馈频率收益归给算法。全部6配置记录开关审计中状态、动作、终止完全一致，奖励最大浮点差不超过1e-14；保留exact_behavior_equal字段，不称全部位级一致。

本轮6配置×10场景×记录开关两次，共120个回合；其中10场景不是新的独立验证。完整逐场景表见scenarios.csv。训练学习率审计：原续训实际峰值1e-4，与本轮提出的此前批准3e-5不一致；原始记录不改写。本轮没有训练，不能将这些模型称作3e-5续训产物。


复算：
```powershell
.venv/cps-sdp/Scripts/python.exe -m reproductions.optimization.analyze_round4 --root reports/next_optimization/round4_20261123/round4_paired136_20261123a --teacher checkpoints/cps_repro/pusht-train0-ema.ckpt --archive datasets/cps_repro/pusht-official.zip
```
需要与既有环境相同的RTI及共享site-packages PYTHONPATH。原始轨迹JSON/NPZ保留于同目录和服务器runs/next_optimization/round4_paired136_20261123a；大型轨迹不加入Git。模型原路径及哈希不变。
