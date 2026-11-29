"""Generate evidence-linked interim reports; final mode requires explicit review."""
import argparse,json
from pathlib import Path
NAMES=dict(B1='high_order_solvers',B2='timestep_optimization',B3='adaptive_nfe',B4='adaptive_chunking',C1='flow_optimization',C2='progressive_distillation',C3='student_state_retraining',D1='gpu_inference_optimization',D2='async_control',D3='batch_realtime_analysis',E='multi_candidate_selection',F='independent_evaluation')

def main():
 p=argparse.ArgumentParser();p.add_argument('--census',type=Path,required=True);p.add_argument('--review',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--final',action='store_true');a=p.parse_args();data=json.loads(a.census.read_text());review=json.loads(a.review.read_text()) if a.review else {}
 if a.final:
  if data['invalid']:raise ValueError('Invalid evidence unresolved')
  for key in NAMES:
   r=review.get(key,{})
   if not r.get('reviewed') or r.get('status') not in ('VERIFIED','DEVELOPMENT_ONLY','PARTIAL','BLOCKED','NOT_AVAILABLE') or not r.get('decision') or not r.get('evidence'):raise ValueError('Direction needs explicit evidence review '+key)
  if not review.get('final_evaluation_reviewed') or not review.get('budget_adjustments_reviewed'):raise ValueError('Final evaluation/budget review absent')
 a.output.mkdir(parents=True,exist_ok=False)
 index=['# 第二阶段最终报告' if a.final else '# 第二阶段进行中证据报告','',f"实际完整闭环回合：{data['completed_full_episodes']}；截断分支、录像重播和训练更新另列。",'']
 for key,name in NAMES.items():
  r=review.get(key,{});runs=[x for x in data['completed'] if x['direction']==key];fail=[x for x in data['failures'] if x['direction']==key]
  lines=[f'# {key} {name}','',f"状态：{r.get('status','PARTIAL_UNREVIEWED')}。完整回合：{sum(x['episodes'] for x in runs)}。",'', '## 研究问题与实现',r.get('implementation','见新增独立模块；方法正确性与适用范围待人工审查。'),'', '## 实际证据','|运行目录|完整回合|成功数|得分|范围|','|---|---:|---:|---:|---|']
  lines += [f"|{x['path']}|{x['episodes']}|{x['successes']}|{x['mean_score']}|{x['scope']}|" for x in runs]
  lines += ['', '## 失败与边界']+[x['path'] for x in fail]+['',r.get('limitations','暂无自动因果归因；缺失结果不记为零成功。'),'','## 决策',r.get('decision','继续核查，尚未最终验收。')]
  if key=='D1':lines+=['','预算说明：实际策略、NFE与后端范围以各运行request.json为准；未完成的Flow Graph配置不得计为成功。']
  if key=='D3':lines+=['','预算说明：368回合相对原320回合增加48；须保留实际batch、不足批次和OOM证据。']
  (a.output/(key+'_'+name+'.md')).write_text('\n'.join(lines),encoding='utf-8')
  index+=[f"- {key}：{r.get('status','PARTIAL_UNREVIEWED')}，{sum(x['episodes'] for x in runs)}回合；{r.get('decision','待审查')}"]
 index+=['','测试种子注册：已报告扫描769文件、零冲突；实际注册SHA与冻结清单应在F审查中核实。','最终性能结论仅以人工审查后的冻结配对结果为准。']
 if a.final:
  answers=review.get('final_answers',{})
  if len(answers)!=20:raise ValueError('Final report requires all20 reviewed answers')
  index+=['','## 最终20项问题']+[f"{i}. {answers[str(i)]}" for i in range(1,21)]
 (a.output/('FINAL_PHASE2_REPORT.md' if a.final else 'STATUS_REPORT.md')).write_text('\n'.join(index),encoding='utf-8')
if __name__=='__main__':main()
