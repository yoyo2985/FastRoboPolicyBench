import json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','E:/CPS/mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path('reports/phase2_optimization/c_training_20261128b');o=Path('reports/phase2_optimization/newfigures_20261129b');d=json.loads((r/'results.json').read_text());cat={}
def save(n,paths):
 plt.tight_layout();plt.savefig(o/(n+'.png'),dpi=180);plt.savefig(o/(n+'.svg'));plt.close();cat[n]={'status':'OBSERVED_DEVELOPMENT','sources':list(map(str,paths))}
fig,ax=plt.subplots(1,2,figsize=(11,4));paths=[r/'results.json']
for k in ['flow_unweighted','flow_prefix4']:
 p=r/k/'train.jsonl';rows=[json.loads(s) for s in p.read_text().splitlines()];ax[0].plot([x['step'] for x in rows],[x['loss'] for x in rows],label=k);paths.append(p)
ax[0].set(xlabel='Training update',ylabel='Recorded objective loss');ax[0].legend();ax[1].bar(['unweighted','prefix4'],[d[k]['successes']/20 for k in ['flow_unweighted','flow_prefix4']]);ax[1].set(ylabel='Final closed-loop success /20',ylim=(0,1));fig.suptitle('C1: offline objective and final development evaluation; not a causal correlation');save('flow_training_closedloop',paths)
for name,keys,title in [('distillation_stages',['distill_pilot','distill5_pilot'],'C2 project adaptation: 10-step then 5-step students'),('student_retraining',['aggregate_baseline','aggregate_0.1','aggregate_0.25','aggregate_0.5'],'C3 matched baseline vs student-state mixture')]:
 fig,ax=plt.subplots(figsize=(9,4));ax.bar(keys,[d[k]['successes']/20 for k in keys]);ax.set(ylabel='Success fraction; 20 development episodes each',ylim=(0,1),title=title);ax.tick_params(axis='x',rotation=15)
 for i,k in enumerate(keys):ax.text(i,d[k]['successes']/20+.02,f'{d[k]["successes"]}/20; score {d[k]["mean_score"]:.3f}',ha='center',fontsize=8)
 save(name,[r/'results.json'])
c=json.loads((r/'training_costs.json').read_text());fig,ax=plt.subplots(figsize=(10,5))
for job in c['jobs']:
 name=job['name'];cost=job.get('training_seconds',job.get('training_cost_seconds',0))
 if name in d and cost:
  ax.scatter(cost/3600,d[name]['successes']/20);ax.annotate(name,(cost/3600,d[name]['successes']/20),fontsize=8)
ax.set(xlabel='Recorded training-loop GPU hours',ylabel='Final development success /20',title=f'Observed cost vs quality; total training loop {c["training_seconds"]:.1f}s; no amortized deployment claim');save('training_cost_benefit',[r/'results.json',r/'training_costs.json'])
(o/'training_figure_catalogue.json').write_text(json.dumps(cat,indent=2))
