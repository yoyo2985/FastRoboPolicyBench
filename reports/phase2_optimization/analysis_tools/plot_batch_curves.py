"""Actual D3 policy-specific throughput/memory curves; no cross-batch latency division."""
import argparse,csv,json,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
rows=[];sources={};seen=set()
for path in a.runs.rglob('summary.json'):
 if not any(part.lower().startswith('d3_') for part in path.parts):continue
 summary=json.loads(path.read_text());ep=path.parent/'episodes.json';request=path.parent/'request.json'
 if summary.get('status')!='DONE' or not ep.exists() or not request.exists():continue
 cfg=json.loads(request.read_text());policy=cfg['policy'];policy='adaptive' if policy=='fast' and cfg.get('mode')=='state' else policy;batch=summary['rollout_batch'];episodes=json.loads(ep.read_text())
 if (policy,batch) in seen:raise ValueError('Duplicate D3 policy/batch source')
 seen.add((policy,batch))
 if len(episodes)!=summary['episodes'] or len({e['seed'] for e in episodes})!=len(episodes):raise ValueError('Invalid episode coverage')
 steps=sum(e['steps'] for e in episodes);wall=summary['evaluation_wall_seconds']
 rows.append(dict(policy=policy,batch=batch,episodes=len(episodes),executed_environment_steps=steps,evaluation_wall_seconds=wall,environment_steps_per_second=steps/wall,peak_allocated_MiB=summary['peak_cuda_allocated_bytes']/2**20,batch_decision_p95_ms=summary['prediction_ms_all_calls']['p95'],source=str(path)))
 for source in (path,ep,request):sources[str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
labels={'dp':'DP100 C8','fast':'DDIM20 C8','flow':'Flow10 C8','adaptive':'Adaptive NFE6/10 C8'};colors={'dp':'#666666','fast':'#2878b5','flow':'#d9812b','adaptive':'#8a5fba'}
for field,name,ylabel in [('environment_steps_per_second','batch_throughput','Executed environment steps / evaluation wall second'),('peak_allocated_MiB','batch_memory','Measured peak allocated CUDA memory (MiB)')]:
 fig,ax=plt.subplots(figsize=(9,5))
 for policy in sorted({r['policy'] for r in rows}):
  group=sorted([r for r in rows if r['policy']==policy],key=lambda r:r['batch']);ax.plot([r['batch'] for r in group],[r[field] for r in group],'o-',label=labels[policy],color=colors[policy])
 ax.set(xlabel='Actual configured policy batch',ylabel=ylabel,title='D3 development: serial physics plus batched policy');ax.set_xticks([1,4,10,32]);ax.legend(fontsize=9);ax.grid(alpha=.15)
 fig.text(.5,.015,'B1/4/10:20 episodes each; B32:32. Different cohorts; measured throughput, not single-robot response.',ha='center',fontsize=8);fig.tight_layout(rect=[0,.05,1,1])
 for extension in ('png','svg','pdf'):fig.savefig(a.output/(name+'.'+extension),dpi=180)
 plt.close(fig)
if rows:
 with (a.output/'batch_curve_data.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(a.output/'source.json').write_text(json.dumps(dict(status='OBSERVED_DEVELOPMENT',rows=len(rows),source_sha256=sources,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='No latency/batch division; allocated not reserved/device total; B32 did not test maximum capacity'),indent=2))
