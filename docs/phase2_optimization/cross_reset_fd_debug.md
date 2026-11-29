# 原生仿真重复重置的文件句柄耗尽

状态：DONE_WITH_CONCERNS，2026-11-29。使用awesome-bug-fix最小复现流程；未改变历史评估代码、模型、成功标准或已有结果。

症状：Lift首批10个开发场景成功运行，第二批reset出现MuJoCo资源provider读不到实际存在的OBJ文件；退出清理同时报OSError24。

环境：Python3.12.16、robosuite1.4.1、MuJoCo3.1.6、Linux继承RLIMIT_NOFILE soft1024/hard1048576。文件实际存在，路径缺失假设被否定。

复现：`fd_reset_probe.py`仅构造10个Lift环境并重复reset，不加载策略、不执行GPU。句柄从4增到构造后的474，每次reset增加50；第11次reset达到1024并复现相同资源读取错误。原始日志为`runs/phase2_optimization/fd_probe_original.log`；耗尽后连结果JSON都无法创建，该失败本身保留在日志中。

单变量验证：相同脚本只将自身进程soft上限设为65536，执行60次reset，全部通过，结束计数3474。证据`fd_probe_raised.json`及同名日志。此结果定位到原生模型重载期间的描述符保留与默认容量冲突，并不证明已修复底层库的保留行为。

修复范围：仅phase2 `cross_task_runner.py`在该进程内提高soft上限，不超过hard上限；记录原值和实际值。未修改系统限制或历史`task_envs.py`。50场景有界评估的资源消耗可容纳，但长期无限reset仍不建议使用该绕行。

回归：相同CPU重置复现在原上限失败、提高单进程上限通过。策略失败目录不覆盖；`retry_cross_failed.py`只在原8作业队列完整结束后，选择非零返回码作业，全部20场景写新目录。完整正式回合仍须由真实summary核查，CPU reset不计评估回合。

预防：环境初次reset冒烟不足以暴露按reset累积的资源问题；跨任务预检应包含多批重置和句柄增长记录。底层绑定资源释放问题应作为独立后续，不在本修复中混入版本升级或物理参数改动。
