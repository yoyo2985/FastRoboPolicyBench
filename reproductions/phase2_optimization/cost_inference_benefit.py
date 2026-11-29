"""Final measured inference benefit with explicitly known extra training-loop cost."""
import argparse,json,csv,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser();p.add_argument('--statistics',type=Path);p.add_argument('--runs',type=Path);p.add_argument('--training-costs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);sources=[a.training_costs];costs=json.loads(a.training_costs.read_text());rows=[]
 if a.statistics:
  manifest=a.statistics.parent/'analysis_manifest.json'
  if not manifest.exists():raise ValueError('Final statistics require analysis_manifest.json to verify input scope')
  rows=list(csv.DictReader(a.statistics.open(encoding='utf-8-sig')));sources.extend([a.statistics,manifest])
 if a.runs:
  grouped={}
  for path in a.runs.rglob('summary.json'):
   d=json.loads(path.read_text())
   if d.get('status')!='DONE' or d.get('scope')!='INDEPENDENT_FROZEN_TEST':continue
   candidate=d.get('candidate_id');task=d.get('task')
   if not candidate or not task:continue
   g=grouped.setdefault((task,candidate),dict(candidate=candidate,task=task,episodes=0,successes=0,delays=[]));g['episodes']+=d['episodes'];g['successes']+=d['success_count'];calls=path.parent/'calls.csv'
   if calls.exists():g['delays'].extend(float(r['prediction_ms']) for r in csv.DictReader(calls.open()));sources.append(calls)
   sources.append(path)
  for g in grouped.values():
   if g['delays']:rows.append(dict(candidate=g['candidate'],task=g['task'],episodes=g['episodes'],success_rate=g['successes']/g['episodes'],p95_pooled_calls_ms=float(np.percentile(g['delays'],95))))
 # Additional training cost only: no historical pretraining cost assumed zero.
 known={'dp100':0.,'fast20':0.,'ddim10':0.,'afdp_joint':0.};cost_basis={k:'No additional phase2 training; excludes original pretraining' for k in known}
 for job in costs.get('jobs',[]):
  if job.get('name')=='distill_pilot' and job.get('training_seconds') is not None:
   known['student10']=float(job['training_seconds']);cost_basis['student10']='Recorded distill_pilot training loop seconds; not kernel time'
 valid=[]
 for r in rows:
  name=r.get('candidate',r.get('candidate_id'));delay=r.get('p95_pooled_calls_ms')
  if name in known and delay not in (None,'','None'):valid.append(dict(candidate=name,task=r.get('task','pusht'),p95=float(delay),success_rate=float(r['success_rate']),episodes=int(r['episodes']),training_seconds=known[name],cost_basis=cost_basis[name]))
 figures=[]
 for task in sorted({r['task'] for r in valid}):
  group=[r for r in valid if r['task']==task];baseline=next((r for r in group if r['candidate']=='fast20'),None)
  if baseline is None:continue
  fig,axs=plt.subplots(1,2,figsize=(12,5))
  for r in group:
   benefit=100*(1-r['p95']/baseline['p95']);axs[0].scatter(r['training_seconds']/3600,benefit);axs[0].annotate(f'{r["candidate"]}; n={r["episodes"]}',(r['training_seconds']/3600,benefit),fontsize=8);axs[1].scatter(r['p95'],r['success_rate']);axs[1].annotate(f'{r["candidate"]}\nextra loop {r["training_seconds"]:.1f}s',(r['p95'],r['success_rate']),fontsize=8)
  axs[0].set(xlabel='Known additional training-loop hours (not kernel hours)',ylabel='Pooled decision P95 reduction vs Fast20 (%)');axs[1].set(xlabel='Final same-task pooled batch decision P95 ms',ylabel='Frozen-test success fraction');fig.suptitle(f'{task}: final quality, latency and known training cost; no deployment break-even estimate');fig.tight_layout()
  for ext in ['png','svg']:fig.savefig(a.output/f'training_inference_benefit_{task}.{ext}',dpi=180)
  plt.close(fig);figures.append(task)
 (a.output/'source.json').write_text(json.dumps(dict(status='OBSERVED_FINAL' if figures else 'PENDING_FINAL_SAME_PROTOCOL_DATA',figures=figures,records=valid,scope='Additional recorded training-loop seconds; excludes pretraining and no deployment break-even estimate',sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
if __name__=='__main__':main()
