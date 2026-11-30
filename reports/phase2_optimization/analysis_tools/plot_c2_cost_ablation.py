import argparse,json,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--training-costs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);costs=json.loads(a.training_costs.read_text());cost={j['name']:j['training_seconds'] for j in costs['jobs'] if j.get('training_seconds')};sources=[a.training_costs];fig,axs=plt.subplots(1,2,figsize=(11,5));records=[]
for ax,n in zip(axs,[10,5]):
 data=[]
 for name in [f'original_grid_reference{n}',f'student{n}']:
  path=a.runs/name/'summary.json';d=json.loads(path.read_text());sources.append(path);data.append(d)
 baseline,student=data;reference=baseline['prediction_ms_all_calls']['p95'];extra=cost['distill_pilot']+(cost['distill5_pilot'] if n==5 else 0)
 for x,d,name in [(0,baseline,'Original weight'),(extra,student,'Distilled student')]:
  delay=d['prediction_ms_all_calls']['p95'];gain=100*(1-delay/reference);ax.scatter(x,gain,s=60);ax.annotate(f'{name}\n{d["success_count"]}/{d["episodes"]} success\nP95={delay:.2f}ms',(x,gain),xytext=((-8 if x else 5),10),ha=('right' if x else 'left'),textcoords='offset points',fontsize=9);records.append(dict(stage=n,extra_training_loop_seconds=x,p95_ms=delay,successes=d['success_count'],episodes=d['episodes'],p95_reduction_percent=gain))
 ax.axhline(0,color='gray',lw=1);ax.margins(x=.3,y=.5);ax.set(xlabel='Extra training-loop seconds (not kernel time)',ylabel='Measured P95 reduction vs same-grid original (%)',title=f'{n}-step matched-grid ablation')
fig.suptitle('DEVELOPMENT_ONLY | FP32 batch10 C8 | 20 common environments\nLatency differences are descriptive; training did not yield stable quality benefit',fontsize=11);fig.tight_layout()
for ext in ['png','svg','pdf']:fig.savefig(a.output/f'C2_training_inference_cost.{ext}',dpi=180)
(a.output/'source.json').write_text(json.dumps(dict(records=records,scope='development only; no frozen-test results mixed; no significance or deployment break-even claim',sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
