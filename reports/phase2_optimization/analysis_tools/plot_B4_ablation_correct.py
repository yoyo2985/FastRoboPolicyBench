"""Measured B4 ablation with explicit run mapping; no substring-based labels."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SPECS=[('Fixed C2 / NFE10','fairness_20261129a/B4_fixed_c2'),('Fixed C4 / NFE10','fairness_20261129a/B4_fixed_c4'),('Fixed C8 / NFE10','fairness_20261129a/B4_fixed_c8'),('Only chunk-plan / NFE10','fairness_20261129a/B4_only_chunk_plan'),('Joint AF-DP plan .06','b4_full_20261128a/plan_.06'),('Fixed C4 / NFE14 (compute match)','fairness_20261129a/B4_compute_matched_nfe14_c4')]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();rows=[];sources=[];expected=None
 for label,relative in SPECS:
  d=a.runs/relative;sp=d/'summary.json';ep=d/'episodes.json';cp=d/'calls.csv';rq=d/'request.json'
  for source in (sp,ep,cp,rq):
   if not source.exists():raise FileNotFoundError('Missing required explicit B4 source '+str(source))
  s=read(sp);episodes=read(ep);request=read(rq);seeds=sorted(int(e['seed']) for e in episodes)
  if s.get('status')!='DONE' or s.get('task')!='pusht' or s.get('inference_seed')!=42 or s.get('rollout_batch')!=10 or len(episodes)!=40 or len(set(seeds))!=40:raise ValueError('B4 scope mismatch '+relative)
  if expected is not None and seeds!=expected:raise ValueError('B4 scenarios not matched')
  expected=seeds
  if request.get('mode')!='state' and relative.endswith('/plan_.06'):raise ValueError('Joint mapping not state-budget controller')
  if relative.endswith('B4_compute_matched_nfe14_c4') and (request.get('nfe')!=14 or request.get('chunk')!=4 or request.get('mode')!='fixed'):raise ValueError('Compute control misidentified')
  with cp.open(encoding='utf-8-sig') as f:calls=list(csv.DictReader(f))
  nfe=sum(float(c['nfe']) for c in calls);executed=sum(int(c['actions_executed']) for c in calls);groups=sorted({int(c['seed']) for c in calls});ticks=sum(max(e['steps'] for e in episodes if g<=int(e['seed'])<g+10) for g in groups)
  if executed!=sum(e['steps'] for e in episodes):raise ValueError('Executed action count mismatch')
  successes=sum(bool(e['success']) for e in episodes);n=40;z=1.95996398454;ph=successes/n;den=1+z*z/n;center=(ph+z*z/(2*n))/den;half=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den;delays=[float(c['prediction_ms']) for c in calls]
  rows.append(dict(label=label,run=relative,scope='DEVELOPMENT_ONLY',episodes=n,successes=successes,success_rate=ph,wilson_low_descriptive=center-half,wilson_high_descriptive=center+half,mean_score=sum(float(e['score']) for e in episodes)/n,calls=len(calls),mean_actual_nfe_per_decision=nfe/len(calls),total_actual_nfe=nfe,batch_group_control_steps=ticks,nfe_per_batch_group_control_step=nfe/ticks,pooled_batch_p95_ms=float(np.percentile(delays,95)),wall_seconds=s['evaluation_wall_seconds'],provided_chunk_mode=request.get('chunk_mode'),nominal_nfe=request.get('nfe'),nominal_C=request.get('chunk')))
  sources.extend(dict(path=str(x),sha256=sha(x)) for x in (sp,ep,cp,rq))
 a.output.mkdir(parents=True,exist_ok=False)
 with (a.output/'b4_ablation_metrics.csv').open('x',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 x=np.arange(len(rows));colors=['#4878A8']*4+['#D88432','#679E76'];fig,axes=plt.subplots(1,3,figsize=(17,6));rate=np.array([r['success_rate'] for r in rows]);low=np.array([r['wilson_low_descriptive'] for r in rows]);high=np.array([r['wilson_high_descriptive'] for r in rows]);axes[0].bar(x,rate*100,color=colors);axes[0].errorbar(x,rate*100,yerr=[(rate-low)*100,(high-rate)*100],fmt='none',ecolor='black',capsize=3);axes[0].set(ylabel='Observed success (%)',ylim=(0,100),title='Wilson intervals: descriptive only')
 for i,r in enumerate(rows):axes[0].text(i,100*r['success_rate']+3,f"{r['successes']}/40",ha='center',fontsize=9)
 axes[1].bar(x,[r['nfe_per_batch_group_control_step'] for r in rows],color=colors);axes[1].set(ylabel='Actual NFE / batch-group control step',title='Compute budget (not per-robot NFE)')
 axes[2].bar(x,[r['pooled_batch_p95_ms'] for r in rows],color=colors);axes[2].set(ylabel='Pooled synchronized batch P95 (ms)',title='Decision tail latency, batch10')
 labels=[r['label'].replace(' / ','\n') for r in rows]
 for ax in axes:ax.set_xticks(x,labels,rotation=45,ha='right',fontsize=8);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
 fig.suptitle('B4 development ablation: 40 matched environments, inference seed42; no independent claim',fontsize=13);fig.tight_layout(rect=(0,0,1,.95))
 for ext in ('png','svg','pdf'):fig.savefig(a.output/('B4_ablation_correct_labels.'+ext),dpi=180)
 plt.close(fig);receipt=dict(status='MEASURED_DEVELOPMENT_FIGURE',sources=sources,explicit_labels=True,environment_seeds=expected,inference_seed=42,scope='DEVELOPMENT_ONLY',ci_scope='Wilson descriptive intervals only, not paired significance or noninferiority. Paired estimates reside in B4 report.',runtime_source_mutated=False,scientific_evaluation_episodes_added=0)
 (a.output/'source_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
