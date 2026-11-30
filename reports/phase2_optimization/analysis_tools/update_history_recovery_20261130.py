from pathlib import Path
import hashlib,json,re
import markdown

root=Path(__file__).resolve().parents[3]
p=root/'docs/PROJECT_FULL_TECHNICAL_HISTORY_20261130.md'
s=p.read_text(encoding='utf-8')
s=s.replace('第二阶段已下载结果的最新截点：2026年11月29日12:28，北京时间。','第二阶段开发证据已于2026年11月30日恢复连接后取回；最终独立测试正在运行，完成情况以冻结队列验收记录为准。')
s=s.replace('截至本地可核查快照，有226个完成运行、3948个完整闭环回合；后续后台任务的最终结果尚未取回，新的1200回合独立测试尚未启动。','截至恢复后本地可核查开发快照，有234个完成运行、4088个完整闭环回合；新的1200回合独立测试已经启动，尚未完成最终验收。')
s=s.replace('当前本地完整结果是3948回合，不是原计划5920，也不是后台队列最终总数。','恢复后开发快照为4088回合；F完成后的目标合计5288回合，不能提前当作实数，也不要求为了凑原计划5920回合继续已失败的路线。')
s=s.replace('|B1求解器及已取回跨任务开发|600|','|B1求解器及跨任务开发|660|').replace('|B4自适应Chunk及消融|720|','|B4自适应Chunk及消融|760|').replace('|D2异步控制|400|','|D2异步控制|440|').replace('|F新独立测试|0，尚未启动|','|F新独立测试|运行中，计划1200；不计入本开发快照|').replace('|合计|3948|','|开发快照合计|4088|')
s=s.replace('后来安排了固定C4/NFE14的40回合近似总网络计算对照：联合源轨迹4272次batchNFE，固定配置预计4200，差约−1.69%。该对照最终结果尚未取回，不纳入当前720回合。','固定C4/NFE14的40回合近似计算匹配对照现已取回：固定20/40，联合25/40，成功差+12.5pp，配对95%区间[−7.5,+32.5]pp，McNemar p=0.3323。联合/固定分别4272/4200次batchNFE，均1200个批组控制tick；每tick为3.56/3.50，联合多1.71%。模型累计38.407/38.419秒、墙钟48.731/48.873秒、P95为183.45/131.51ms。该开发组显示质量趋势，但没有证明独立优势。')
s=s.replace('新20回合真实年龄及100ms间隔20回合最终数据尚未取回。','新增两模型各10回合的真实年龄记录和各10回合的100ms睡眠记录已取回。无睡眠Fast/Flow观察年龄均值2.973步、P95和最大均6步，均38/150次交付阻塞，完整76任务/760NFE；100ms睡眠两者年龄均值1.987步、P95和最大2步，均1/150次阻塞，但完整预算增至151任务/1510NFE。Fast/Flow实际观察间隔P95分别135.36/132.83ms，墙钟38.83/38.80秒。')
s=s.replace('这批最终数据尚未下载，不报告其门槛结果，也不声称评分器已经训练成功。','完整分支数据已取回，每策略240个分支，共480。短8步选出的K=8候选在完整剩余回合中：Fast成功率43.33%，随机候选期望45.83%，事后Oracle83.33%；Flow为30.00%、33.75%、83.33%。环境聚类成功增益区间分别[−16.67,+11.25]pp和[−13.75,+5.42]pp，两条路线均触发STOP_SHORT_PROXY_NOT_ESTABLISHED，因此不继续训练评分器。这里的Oracle是相关状态分支的事后上界，不是可部署策略在全新完整场景上达到83.33%。')
s=s.replace('## 16 新独立测试为什么还不能宣称完成','## 16 最终独立测试的冻结与运行')
s=s.replace('**这组测试尚未启动。** 服务器此前的后台队列、源码提交和种子登记不能替代最终测试成绩。网络中断发生在工位跳板访问链路上，不能因此判断实验服务器损坏；目前也不能保证未取回任务全部完成。','**这组测试已启动，尚未完成最终验收。** 恢复连接后已核验先前开发队列全部完成，并以新的源码、权重、种子和分析规则哈希冻结F清单。Push-T清单SHA256为`e5febbd20847e71eac0cb3340f4e058587cc200ed176fa22ea9072ad244a69df`，跨任务清单为`2b3ae96582abb79e6e2e801e4d1f446217021aca83372f0c6f21d6935c1d049b`。队列输出`F_frozen_20261130a`，仅在1200回合覆盖与初始观察配对均通过后生成完成凭证；统计后仍需科学审查。网络中断发生在工位跳板访问链路上，不能据此判断计算服务器损坏。')
s=s.replace('本地有3948回合文字/CSV证据','本地有4088回合开发文字/CSV证据').replace('最终恢复连接后，应先检查队列、结果、磁盘和权重，再继续或补跑，不直接重跑一切。','本次恢复后已检查队列、结果、磁盘和权重，延续已有运行，不重复已完成实验。')
insert='''### 6.5 课程复现还比较了BC-RNN、ACT与SDP

除了复用控制器，项目此前已完成七任务×三模型的21组训练，以及六方法×七任务×50场景的2100个正式对照回合。这是历史课程阶段，不能与第二阶段开发4088回合混作同一批结果。BC-RNN采用robomimic 0.3.0确定性LSTM；ACT采用LeRobot 0.4.3的CVAE、推理零潜变量；SDP采用官方TEDi动作缓冲与较窄U-Net。三者是保留主要模型与目标的适配复现。

Push-T共同使用185/21整回合划分，验证选择BC-RNN第79、ACT第32、SDP第48轮。不同模型的选择指标分别是动作MSE、有效动作L1和EMA噪声MSE，不能跨模型直接比较损失大小。七任务独立场景成功数如下，每格分母50：

|任务|BC-RNN|ACT|SDP C8|DP100|RTI|新12|
|---|---:|---:|---:|---:|---:|---:|
|Push-T|0|0|9|31|16|28|
|BlockPush|0|0|0|11|9|11|
|Lift|50|47|37|50|50|50|
|Can|27|16|2|49|49|49|
|Square|8|3|0|50|44|50|
|ToolHang|0|0|0|31|18|27|
|Transport|0|0|0|44|31|42|

BC-RNN的低动作验证误差并未保证Push-T闭环成功；Lift的50/50也不能推广到其他任务。另训SDP C2后，Push-T独立成功16/50，相比C8的9/50提高7次，但均分由0.9160降至0.8977；由于两者分别训练，不能把差异仅归因于执行块长度。

在历史本机RTX 5060 Laptop的固定观察计时中，BC-RNN C1/C2、ACT、SDP C8/C2的单次决策P95分别1.775、2.132、9.566、153.642、23.237ms，十场景墙钟分别3.210、2.433、3.536、7.132、5.123秒。这是该课程阶段的设备与协议，不能和后续3090结果直接算加速比。质量和延迟必须共同看待。依据见[课程报告](05_course_report.md)、[复现协议](01_reproduction_protocol.md)。

'''
if '### 6.5 ' not in s:s=s.replace('## 7 七任务Fast DP',insert+'## 7 七任务Fast DP')
insert2='''### 7.2.1 后续确实完成过CPU并行执行测量

后续工程保留GPU主进程按固定场景顺序生成动作，CPU工作进程分别推进环境，再按原顺序汇总。完整阶段14组、140个实际回合、98000个控制步；每组10场景×700步，所有并行运行与对应串行状态、动作及奖励一致。这些是执行效率测量，不能当作新增独立成功率验证。

|任务/轮次|CPU工作进程|DP100秒|Fast DP秒|同轮同进程数省时|
|---|---:|---:|---:|---:|
|Transport首轮|0|267.88|205.46|23.3%|
|Transport首轮|2|162.43|126.89|21.9%|
|Transport首轮|4|111.34|151.18|−35.8%|
|Transport反序复测|4|161.62|109.89|32.0%|
|ToolHang|0|155.88|112.48|27.8%|
|ToolHang|2|150.66|111.53|26.0%|
|ToolHang|4|113.39|49.35|56.5%|

墙钟包括reset、推理、IPC与仿真，环境创建另列。ToolHang四进程计入创建为117.28/53.07秒，仍省54.7%。但Transport首轮四进程反而变慢，反序后才出现32.0%省时；没有足够温度、频率和调度证据解释差异，不能删掉坏结果或称四进程稳定最优。ToolHang并行Fast相对串行DP的68.3%属于并行与采样组合收益，不能全部归因于DDIM。依据见[并行协议与完整结果](optimization/09_parallel_runtime.md)。

'''
if '### 7.2.1 ' not in s:s=s.replace('### 7.3 新12',insert2+'### 7.3 新12')
p.write_text(s,encoding='utf-8')
hp=p.with_suffix('.html');old=hp.read_text(encoding='utf-8');prefix=old[:old.index('<body>')+6]
md=markdown.Markdown(extensions=['tables','fenced_code','toc']);body=md.convert(s)
html=prefix+'<div class="toc">'+md.toc+'</div>'+body+'</body></html>'
hp.write_text(html,encoding='utf-8')
assert html.count('<h2')==20 and s.splitlines()[-1] in html
missing=[]
for target in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',s):
 if not (p.parent/target).exists():missing.append(target)
assert not missing,missing
receipt=dict(markdown=str(p.relative_to(root)),markdown_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),html=str(hp.relative_to(root)),html_sha256=hashlib.sha256(hp.read_bytes()).hexdigest(),characters=len(s),headings=20,embedded_figures=len(re.findall(r'!\[',s)),missing_images=missing,scope='Recovered 4088 development episodes; F running, no final test claims',html_h2_sections=20,html_complete=True)
(root/'reports/phase2_optimization/full_history_document_receipt_20261130.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(receipt,ensure_ascii=False))
