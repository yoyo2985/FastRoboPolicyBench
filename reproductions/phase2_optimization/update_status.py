"""Evidence census only. CPU, no GPU, never marks full phase complete."""
import argparse,csv,json,datetime
from pathlib import Path
DIRECTIONS=('B1','B2','B3','B4','C1','C2','C3','D1','D2','D3','E','F','Stage0')

def direction(path):
 s=str(path).lower()
 if any(x.lower().startswith('c_training_') for x in path.parts):
  names='/'.join(path.parts).lower()
  if 'aggregate_' in names:return 'C3'
  if 'distill' in names or 'ddim5_' in names:return 'C2'
  if 'flow_' in names:return 'C1'
 if any(t in s for t in ('stage0_',)):return 'Stage0'
 for d in DIRECTIONS[:-1]:
  if any(x.lower().startswith(d.lower()+'_') for x in path.parts):return d
 if any(x.startswith(('ddim_2026','extension_2026','robustness_2026','modern_')) for x in path.parts):return 'B1'
 if 'independent' in s or 'final_test' in s:return 'F'
 return 'UNASSIGNED'

def census(root):
 completed=[];failures=[];training=[];diagnostics=[];invalid=[]
 for path in root.rglob('summary.json'):
  if 'media' in path.parts:continue
  try:d=json.loads(path.read_text(encoding='utf-8-sig'))
  except Exception as exc:invalid.append(dict(path=str(path),reason=str(exc)));continue
  ep=path.parent/'episodes.json';calls=path.parent/'calls.csv'
  if d.get('status')=='DONE' and ep.exists() and calls.exists():
   values=json.loads(ep.read_text(encoding='utf-8-sig'))
   if len(values)!=d.get('episodes') or len({v['seed'] for v in values})!=len(values):invalid.append(dict(path=str(path),reason='episode_count_or_seed_mismatch'));continue
   completed.append(dict(path=str(path),direction=direction(path.relative_to(root)),episodes=len(values),successes=sum(bool(v['success']) for v in values),mean_score=d.get('mean_score'),scope=d.get('scope'),batch=d.get('rollout_batch'),inference_seed=d.get('inference_seed'),summary=d))
  elif d.get('truncated_branches') is not None or d.get('full_evaluation_episodes')==0:diagnostics.append(dict(path=str(path),summary=d))
 for pattern,target in [('failure.json',failures),('training_logs.csv',training),('training.json',training),('training_costs.csv',training)]:
  for path in root.rglob(pattern):target.append(dict(path=str(path),direction=direction(path.relative_to(root))))
 counts={d:sum(x['episodes'] for x in completed if x['direction']==d) for d in (*DIRECTIONS,'UNASSIGNED')}
 return dict(status='IN_PROGRESS_EVIDENCE_CENSUS',generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),completed_full_runs=len(completed),completed_full_episodes=sum(counts.values()),budget_actual=counts,completed=completed,failures=failures,training_evidence=training,truncated_diagnostics=diagnostics,invalid=invalid,independent_test_claim='Only frozen protocol and reviewed F evidence can establish independent claims')

def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False,parents=True);data=census(a.runs)
 (a.output/'progress.json').write_text(json.dumps(data,indent=2))
 with (a.output/'budget_actual.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['direction','actual_completed_full_episodes']);w.writerows(data['budget_actual'].items())
 print(json.dumps({k:data[k] for k in ('status','completed_full_runs','completed_full_episodes','budget_actual')}))
if __name__=='__main__':main()
