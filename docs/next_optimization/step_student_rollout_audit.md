# 学生轨迹审计 — VERIFIED（限定范围）

1080权重哈希复核一致，旧70回合不改写。新增独立AuditEnv封装和predictor/scheduler hooks，未改冻结评估器。batch2、旧开发种子13000000/1，STEP2、STEP4、Fast20均执行记录开关配对。记录原始状态、动作、奖励、终止、两帧观察、归一化动作历史、Predictor输出、加噪joint计划、修正物理计划、计数与同步耗时。无可靠接触语义的字段未猜测。

最初严格哈希检查FAILED：奖励差2.22e-16，状态/动作/终止完全一致。off/off控制复现同样微差；保留失败包，并声明奖励绝对容差1e-14。之后三类on/off重测均逐值完全一致。中间采集时间不用于性能结论。最小验证数组在两种模式都保留，不把off称为完全零记录。

测试：test_rollout_audit两项通过；完整轨迹在reports/next_optimization/round3_20261123下，NPZ与JSON均保留。PARTIAL：尚未为所有checkpoint及batch10证明同样一致性。
