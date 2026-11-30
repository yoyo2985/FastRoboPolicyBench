# 第二阶段复现与产物约定

本文记录执行入口，不替代完成收据或实验结论。以下命令在服务器项目根目录运行，`PY`指已记录的第二阶段解释器。新运行必须使用新的输出名；历史目录、权重和失败记录保留。

## 开发与训练

|方向|执行入口|原始证据|
|---|---|---|
|B1 采样器|`evaluate.py`、`modern_sweep.sh`、`cross_dev_queue.py`|request、summary、episodes、calls、数值/轨迹一致性检查|
|B2 时间步|`spacing_sweep.sh`|实际保存的时间步数组及端点、更新公式、相同权重对照|
|B3 自适应NFE|`b3_queue.sh`、`matched_budget_queue.py`|实际逐调用NFE与匹配固定预算闭环|
|B4 动作长度|`b4_queue.sh`、`matched_budget_queue.py`|联合、仅Chunk与固定C对照；实际执行长度|
|C1 Flow|`flow_queue.sh`、`train_flow_phase2.py`|求解器真实NFE、训练目标/更新、闭环与停止门槛|
|C2 蒸馏|`distill.py`、`distill_seed_queue.py`、`distill_grid_ablation_queue.py`|教师/学生精确网格、训练种子、相同网格原权重及部署后端对照|
|C3 状态聚合|`student_state_labels.py`、`train_student_states.py`、`teacher_label_audit.py`|真实学生状态、标签来源、同初始化续训基线、短时标签诊断|
|D1 GPU|`d1_queue.sh`、`microbench_queue.sh`、`flow_graph_queue.sh`|初始化与稳态、精度误差、完整轨迹、图回放NFE来源|
|D2 异步|`d2_queue.sh`、`d2_timeline_queue.sh`|工作线程和控制线程真实时戳、观察年龄、闭环与同步对照|
|D3 Batch|`d3_queue.sh`|batch1/4/10/32，显存、吞吐、策略延迟、失败与补跑|
|E 候选选择|`e_continuation.py`|确定性重播门禁、特权截断Oracle、继续/停止决策|

所有入口位于`reproductions/phase2_optimization`。shell队列内部保存了实际参数；每次运行的request、launch、queue_receipts和源码快照比本表更精确。

## 独立测试顺序

1. 审查全部开发队列完成收据及必要补跑，确认学生是否通过事前共同后端门槛。
2. 在Push-T与跨任务各自实际依赖路径下调用`environment_freeze.py`，记录版本、驱动、源码SHA。默认后端标志仅为环境信息，实际runner结果仍须单独核验。
3. 主代理填写`REVIEWED_FOR_FREEZE`审查记录。学生不合格则四候选；合格且预算收据绑定才使用五候选。训练复测种子不用于挑选部署权重。
4. 调用`build_final_selection.py`生成两份选择清单，再调用`final_evaluate.py freeze`。清单必须绑定实际源码、所有权重/数据、注册表及预算收据SHA。
5. 使用`final_serial_queue.py`执行两份已冻结清单。该入口不执行候选选择或自动冻结；失败后保留原始launch、日志和结果，停止并审查原因。
6. `verify_final_results.py`核对完整候选×环境×推理种子、实际FP32后端、初始可观测数组和逐场景轨迹边界。初始观察相同不等于完整物理状态序列化已验证。
7. `final_statistics.py`按任务分别比较，Push-T分别以Fast20及DP100为参照；跨任务以同任务Fast基线为参照。环境聚类bootstrap保留该环境全部推理种子；不能把两次推理视为两倍独立场景。

非劣界限为成功率差值95%区间下界不低于-5个百分点。没有达到该条件时，不用点估计或重叠区间替代非劣判定。测试结果不用于重新调参。

## 原始数据与统计交付

`evidence_snapshot.py`只从服务器`runs/phase2_optimization`建立快照，避免将本地同一证据的多次拷贝重复统计。文字和图表进入归档；PT、NPZ、MP4等大文件保留在原位置并进入全文件SHA清单。最终快照必须停止写入且不使用`--skip-binary-hashes`。

`update_status.py`要求DONE summary、真实episodes及calls一致才计完整回合。录像、模块夹具、训练更新、截断分支和未完成原生仿真作业不计完整回合。

`consolidate.py`输出episodes、decision_calls、benchmark_metrics、training_logs、training_costs、paired_results、statistical_analysis、ablation_results、methods_matrix九张CSV。未记录的指标留空；恢复训练的累计耗时不能重复相加。

图表来源清单保留文件SHA。所有图只使用可核查数据；开发曲线与冻结测试分别标注。视频保留原片并生成带方法、场景、NFE、C、成功状态和播放倍率的副本；10Hz仿真播放不证明在线推理速度。

## 计时与范围

本阶段为state仿真，无实体机器人结论。同步GPU批量决策延迟、模型分摊每控制步成本、完整仿真墙钟、工作线程年龄与播放速度是不同指标。C是动作执行长度，NFE是网络评估次数，R是完整规划刷新间隔；不能互换。

训练秒数按记录的训练循环墙钟报告，不是纯GPU kernel时间，也不包括全部标注、资产传输与最终评估。跨任务独立依赖版本与历史部署不同，不以跨版本延迟比声称纯算法加速。

## 实际部署与本地提交的对应

运行与主要统计实现提交为`fa787b78c32151c4130b02b9ddd69414db73d020`，由先前实现提交`707cc01`增加批次相关性统计守卫。服务器的历史Git HEAD保留为`10cb2d3`，没有将复制源码后的目录误标为已经切换Git版本。阶段源码使用Git archive的规范字节部署，包SHA为`59a02594e9fb001b44338a56a8d9610e4bb6aadef71d03f01fe4c003056f7e40`；部署前源码另存归档。

有四个服务器历史文件与本地原件不同：`run_family_queue.py`、`step_windows.py`、`evaluate_student.py`、`step_policy.py`。实际运行副本保存在`reproductions/phase2_optimization/deployed_core_20261129/`，`origin_mapping.json`给出完整原运行路径、保留路径与双方SHA。复现到新的工作副本时按映射装配；不覆盖本地历史原件。最终部署对应检查同时核对阶段包逐字节、四个映射副本、其他核心文件及上游独立哈希，不把两个不同HEAD说成同一提交。

实测环境为PyTorch2.5.1+cu121、CUDA12.1、历史Diffusers0.11.1；现代UniPC/DEIS隔离使用0.24。跨任务覆盖依赖为Robosuite1.4.1、MuJoCo3.1.6、PyBullet3.2.7、NumPy1.26.4。实际包列表与导入路径以两份最终环境JSON为准。固定代码版本不等于冻结整个操作系统镜像，环境证据的范围保留在原件中。
