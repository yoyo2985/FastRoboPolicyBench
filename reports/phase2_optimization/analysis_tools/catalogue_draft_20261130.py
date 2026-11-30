import json,hashlib
from pathlib import Path
root=Path('reports/phase2_optimization')
items=[
(1,'成功率—延迟Pareto','figures_corrected_nfe_20261129c/quality_latency_pareto.png','DEVELOPMENT_ONLY','现图为开发配置散点；F完成后补冻结候选与同协议P95。'),
(2,'求解器NFE—成功率','newfinal_readable_B1_20261129a/solver_nfe_success.png','DEVELOPMENT_ONLY','同首10开发环境；高阶零曲线重合保留。'),
(3,'求解器NFE—延迟','newfinal_readable_B1_20261129a/solver_nfe_latency.png','DEVELOPMENT_ONLY','真实calls合并P95；跨依赖版本不能归因纯算法加速。'),
(4,'时间步分布','newfigures_20261129b/timestep_arrays.png','DEVELOPMENT_ONLY','来自实际保存数组；不是按名称推断。'),
(5,'自适应NFE分布','figures_corrected_nfe_20261129c/adaptive_nfe_distribution.png','DEVELOPMENT_ONLY','使用修正版；calls中NFE为单次增量，不再二次diff；零值缓存有效。F另有plot_final_afdp_budgets.py。'),
(6,'Chunk长度分布','figures_corrected_nfe_20261129c/chunk_distribution.png','PARTIAL','现图actions offered口径，不等于实际执行；不可lastgroup冒充全批。F实际trace统计待补。'),
(7,'AF-DP联合消融','final_readable_figures_20261129a/afdp_ablation.png','DEVELOPMENT_ONLY','已目视检查水平点图；B3独立面板，Wilson描述区间不是配对优势证明。'),
(8,'Flow训练与闭环','newfigures_20261129b/flow_training_closedloop.png','DEVELOPMENT_ONLY','训练loss曲线配最终20环境闭环柱，不是逐checkpoint闭环曲线。'),
(9,'渐进蒸馏压缩','newfigures_20261129b/distillation_stages.png','DEVELOPMENT_ONLY','原开发阶段；共同FP32同网格gate失败必须同时引用C2_cost图，不以旧优势误导。'),
(10,'专家—学生状态分布','newfigures_20261129b/state_distribution_20261129a/expert_student_states.png','DEVELOPMENT_ONLY','仅专家训练拆分与256开发学生状态；PCA不证明失败因果。'),
(11,'学生状态再训练','newfigures_20261129b/student_retraining.png','DEVELOPMENT_ONLY','匹配同初始化对照8/20，三比例5/5/4；非独立测试。'),
(12,'GPU后端延迟箱线','figures_corrected_nfe_20261129c/gpu_latency_box.png','DEVELOPMENT_ONLY','真实calls；检查图含首次调用与具体精度，不把backend差异归为策略质量。'),
(13,'Batch—吞吐量','batch_curves_20261129a/batch_throughput.png','DEVELOPMENT_ONLY','真实batch配置，尾批实际size需伴随原始表。'),
(14,'Batch—显存','batch_curves_20261129a/batch_memory.png','DEVELOPMENT_ONLY','峰值allocated口径，不是物理整卡全部占用。'),
(15,'同步—异步时序','final_readable_figures_20261129a/async_timing.png','DEVELOPMENT_ONLY','真实wall起止；每运行origin独立，不能跨运行绝对对齐。'),
(16,'候选排序','e_fulltail_figures_20261130a/short_proxy_fulltail_success_ci.png','PRIVILEGED_DIAGNOSTIC','完整尾程新图优先，配nested_candidates_fulltail_success.png；不使用旧long64冒充完整闭环。0新增完整策略回合。'),
(17,'独立测试置信区间',None,'PENDING_F','F_frozen_20261130a进行中；使用环境及block10主CI。不可开发Wilson替代。'),
(18,'跨任务热力图',None,'PENDING_F','仅INDEPENDENT_FROZEN_TEST、candidate_id固定两列；每任务NFE保留，缺失cell遮罩。'),
(19,'训练成本与推理收益','C2_cost_20261129b/C2_training_inference_cost.png','DEVELOPMENT_ONLY','同网格FP32B10C8：10步训练232.34s，5步累计446.99s；真实P95描述差，不估回本。F均无新增训练，不能把此开发图混作F证据。'),
(20,'成功失败及配对翻转','newfigures_20261129b/success_failure_trajectories.png','PARTIAL_PENDING_F_PAIRS','现图各方法例子不保证同seed；最终plot_final_paired_trajectories.py已备，四类同seed最小seed透明选取、缺类不造。')]
records=[]
for i,title,path,scope,note in items:
 p=root/path if path else None
 records.append(dict(category=i,title=title,path=str(p) if p else None,exists=p.exists() if p else False,sha256=hashlib.sha256(p.read_bytes()).hexdigest() if p and p.exists() else None,scope=scope,note=note))
result=dict(status='DRAFT_F_IN_PROGRESS',date='2026-11-30',observed_development_census='234 runs / 4088 development episodes reported by parent recovery audit; not recounted here',f_target=1200,figures=records,final_notes=['20 categories count semantic requirements, not number of PNG files','Historical variants retained; do not select obsolete NFE-diff figures','No missing final-test evidence is fabricated'])
(root/'figure_catalogue_DRAFT_20261130.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# 第二阶段20类图交付核对（草稿）','','2026-11-30。F_frozen_20261130a已启动，1200回合目标尚未核验完成。本表不代表最终交付完成。回收审计口径234运行/4088开发回合由主代理核验，本表不另行重复计数。','','| 类别 | 图与实际路径 | 范围/状态 | 核对与缺口 |','| --- | --- | --- | --- |']
for r in records:
 path='待冻结测试产物' if not r['path'] else f'[{Path(r["path"]).name}]({Path(r["path"]).relative_to(root).as_posix()})'
 lines.append(f'| {r["category"]}. {r["title"]} | {path} | {r["scope"]} | {r["note"]} |')
lines+=['','## F完成后的必要动作','','1. 验证冻结清单、实际1200回合和任务覆盖，再生成图17/18与最终Pareto。Push-T block10区间应作主判断，保留环境区间敏感性分析。','2. 用F真实轨迹生成类别20配对翻转与实际NFE/执行长度分布；不得二次差分单次NFE，不把offered当executed。','3. 最终图目录统一链接本清单认可的可读版本，保留旧文件但不把旧scope或旧统计图当新证据。','4. 图19保留失败训练成本，说明其为开发同网格消融；F免训练方法另报告零额外训练，不推断原预训练为零。','5. 同步异步图检查实际墙钟事件、独立origin、首次调用和截止时间口径；不得用旧worker序号图冒充墙钟流水线。']
(root/'figure_catalogue_DRAFT_20261130.md').write_text('\n'.join(lines),encoding='utf-8')
print({'categories':len(records),'existing_png':sum(r['exists'] for r in records),'pending_F':sum(r['scope'].startswith('PENDING') for r in records)})
