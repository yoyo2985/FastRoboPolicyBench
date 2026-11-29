"""Consolidate actual raw evidence with source IDs; missing metrics remain blank."""
import argparse,csv,json,hashlib
from pathlib import Path
from reproductions.phase2_optimization.update_status import census

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def table(path,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r)) or ['source','status']
 with path.open('x',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows])

def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);d=census(a.runs);episodes=[];calls=[];methods=[];training=[];costs=[];paired=[];stats=[];ablation=[]
 for run in d['completed']:
  path=Path(run['path']);parent=path.parent;s=run['summary'];request=parent/'request.json';receipt=parent/'frozen_job_receipt.json';config=read(request) if request.exists() else {};provenance=read(receipt) if receipt.exists() else {}
  common=dict(run_id=str(parent.relative_to(a.runs)),direction=run['direction'],task=s.get('task'),candidate_id=s.get('candidate_id'),scope=s.get('scope'),source_summary=str(path),source_summary_sha256=digest(path),request_sha256=digest(request) if request.exists() else '',weight_sha256=s.get('weight_sha256',s.get('checkpoint_sha256','')),manifest_sha256=provenance.get('manifest_sha256',s.get('manifest_sha256','')),registry_sha256=provenance.get('registry_sha256',s.get('registry_sha256','')),configuration=config)
  episodes += [dict(common,**r) for r in read(parent/'episodes.json')]
  with (parent/'calls.csv').open(encoding='utf-8-sig') as f:calls += [dict(common,**r) for r in csv.DictReader(f)]
  methods.append(dict(common,status='DONE',episodes=run['episodes'],successes=run['successes'],mean_score=run['mean_score'],batch=run['batch'],inference_seed=run['inference_seed'],summary=s));ablation.append(dict(common,episodes=run['episodes'],successes=run['successes'],configuration=config))
 for path in a.runs.rglob('*.jsonl'):
  if path.name not in ('train.jsonl','training.jsonl','validation.jsonl'):continue
  with path.open(encoding='utf-8-sig') as f:
   for line_no,line in enumerate(f,1):
    if not line.strip():continue
    try:r=json.loads(line)
    except json.JSONDecodeError:continue
    training.append(dict(source=str(path),line=line_no,kind=path.stem,**r))
 # One authoritative cost row per training directory; completion beats manifest.
 dirs={p.parent for name in ('manifest.json','completion.json') for p in a.runs.rglob(name)}
 for directory in sorted(dirs):
  m=directory/'manifest.json';c=directory/'completion.json';md=read(m) if m.exists() else {};cd=read(c) if c.exists() else {};r=dict(md,**cd)
  seconds=r.get('training_seconds',r.get('seconds'))
  updates=r.get('actual_updates')
  if seconds is None or updates is None:continue
  costs.append(dict(run_id=str(directory.relative_to(a.runs)),source=str(c if c.exists() else m),actual_updates=updates,reported_training_seconds=seconds,incremental_training_seconds=seconds if not r.get('resume') else '',training_loop_gpu_hours=seconds/3600 if not r.get('resume') else '',status=r.get('status'),cost_scope='recorded training loop duration; not total resource cost',resume_from=r.get('resume')))
 for name,target in [('paired_results.csv',paired),('paired_comparison.csv',paired),('paired_development.csv',paired),('statistical_analysis.csv',stats)]:
  for path in a.runs.rglob(name):
   with path.open(encoding='utf-8-sig') as f:target.extend(dict(source=str(path),**r) for r in csv.DictReader(f))
 metrics=[]
 for method in methods:
  summary=method['summary']
  row={k:v for k,v in method.items() if k not in ('summary','configuration')}
  for key,value in summary.items():
   if any(token in key for token in ('ms','seconds','cuda','deadline','nfe','throughput','steps')):
    row[key]=value
  row['timing_scope']='Measured source summary; synchronized batch prediction differs from amortized per-control-step cost'
  metrics.append(row)
 for name,rows in [('episodes',episodes),('decision_calls',calls),('benchmark_metrics',metrics),('training_logs',training),('training_costs',costs),('paired_results',paired),('statistical_analysis',stats),('ablation_results',ablation),('methods_matrix',methods)]:table(a.output/(name+'.csv'),rows)
 (a.output/'consolidation_receipt.json').write_text(json.dumps(dict(completed_full_episodes=len(episodes),completed_runs=len(methods),decisions=len(calls),training_cost_rows=len(costs),missing_metrics='blank, never imputed0',source_root=str(a.runs),training_cost_rule='one row per training directory; resumed cumulative costs require explicit final human reconciliation'),indent=2),encoding='utf-8')
if __name__=='__main__':main()
