import json,csv,hashlib,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','E:/CPS/mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('reports/phase2_optimization');train=root/'c_training_20261128b';out=root/'training_cost_overview_20261130a';out.mkdir(exist_ok=False);result=json.loads((train/'results.json').read_text());sources=[train/'results.json'];rows=[]
configs=[('C1','flow_unweighted','flow_unweighted_eval_'),('C1','flow_prefix4','flow_prefix4_eval_'),('C3','aggregate_matched_baseline','aggregate_baseline_eval_'),('C3','aggregate_0.1','aggregate_eval_0.1_'),('C3','aggregate_0.25','aggregate_eval_0.25_'),('C3','aggregate_0.5','aggregate_eval_0.5_')]
for cohort,name,prefix in configs:
 manifest=train/name/'manifest.json';m=json.loads(manifest.read_text());sources.append(manifest);paths=sorted(train.glob(prefix+'*/statistics/summary.json'));summaries=[json.loads(p.read_text()) for p in paths];delays=[]
 for path in paths:
  source=path.parent/'calls.csv';sources.extend([path,source]);delays.extend(float(r['prediction_ms']) for r in csv.DictReader(source.open()))
 import numpy as np
 n=sum(d['episodes'] for d in summaries);win=sum(d['success_count'] for d in summaries);rows.append(dict(cohort=cohort,name=name,incremental_training_seconds=m['training_seconds'],cumulative_stage_training_seconds=m['training_seconds'],episodes=n,successes=win,success_rate=win/n if n else None,p95_ms=float(np.percentile(delays,95)) if delays else None,scope='development original evaluation backend; not interchangeable with common FP32 C2'))
base=json.loads((train/'distill_pilot/completion.json').read_text())['seconds']
for stage in [10,5]:
 directory=train/('distill_pilot' if stage==10 else 'distill5_pilot');completion=directory/'completion.json';cost=json.loads(completion.read_text())['seconds'];path=root/f'C2_grid_ablation_20261129a/student{stage}/summary.json';d=json.loads(path.read_text());sources.extend([completion,path]);rows.append(dict(cohort='C2',name=f'student{stage}',incremental_training_seconds=cost,cumulative_stage_training_seconds=base if stage==10 else base+cost,episodes=d['episodes'],successes=d['success_count'],success_rate=d['success_rate'],p95_ms=d['prediction_ms_all_calls']['p95'],scope='common FP32 B10 C8; cumulative5 includes stage10, do not sum cumulative rows'))
fig,axs=plt.subplots(1,3,figsize=(15,6));labels=[r['cohort']+' '+r['name'] for r in rows];y=range(len(rows))
for ax,key,title in zip(axs,['incremental_training_seconds','success_rate','p95_ms'],['Incremental recorded loop seconds','Development success fraction','Observed batch decision P95 ms']):
 ax.barh(list(y),[r[key] if r[key] is not None else 0 for r in rows]);ax.set_yticks(list(y),labels if key=='incremental_training_seconds' else []);ax.invert_yaxis();ax.set_title(title,fontsize=10)
 for i,r in enumerate(rows):
  if key=='success_rate':ax.text(r[key]+.01,i,f'{r["successes"]}/{r["episodes"]}',va='center',fontsize=8)
fig.suptitle('C1/C2/C3 measured training and inference overview\nDifferent cohorts/backends are not causal comparisons; original pretraining cost excluded, not assumed free',fontsize=11);fig.tight_layout(rect=(0,0,1,.92))
for ext in ['png','svg','pdf']:fig.savefig(out/('training_cost_overview.'+ext),dpi=180)
with (out/'training_cost_overview.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(out/'source.json').write_text(json.dumps(dict(scope='development only; incremental and cumulative stage cost distinguished; no deployment break-even claim',sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
