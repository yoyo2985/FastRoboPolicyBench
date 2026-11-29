"""Explicit paired development comparisons; no automatic permutation or test claim."""
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def load(paths):
 if isinstance(paths,str):paths=[paths]
 data={};calls=[];sources=[];scope=None
 for item in paths:
  p=Path(item);p=p/'summary.json' if p.is_dir() else p;s=read(p);ep=p.parent/'episodes.json';cp=p.parent/'calls.csv'
  if s.get('status')!='DONE' or not ep.exists() or not cp.exists():raise ValueError('Require completed summary/episodes/calls '+str(p))
  if s.get('scope','').upper().startswith('INDEPENDENT'):raise ValueError('Independent results forbidden in development comparator')
  if not s.get('task') or not isinstance(s.get('rollout_batch'),int) or s['rollout_batch']<1:raise ValueError('Explicit task/batch metadata required')
  spec=(s['task'],s['rollout_batch'])
  if scope is not None and scope!=spec:raise ValueError('Mixed task/batch in one strategy')
  scope=spec;rows=read(ep)
  if len(rows)!=s['episodes']:raise ValueError('Episode count mismatch')
  for r in rows:
   key=(int(r['seed']),int(s['inference_seed']))
   if key in data:raise ValueError('Duplicate environment/inference record '+str(key))
   data[key]=dict(success=int(r['success']),score=float(r['score']))
  with cp.open(encoding='utf-8-sig') as f:
   for row in csv.DictReader(f):calls.append(row)
  sources.extend(dict(path=str(x),sha256=sha(x)) for x in (p,ep,cp))
 return dict(data=data,calls=calls,sources=sources,spec=scope)
def metric(calls,key):
 values=[]
 for row in calls:
  if row.get(key) not in ('',None,'None'):values.append(float(row[key]))
 return values
def mcnemar(w,l):
 n=w+l;return min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n) if n else 1.
def compare(entry):
 ref=load(entry['reference_summary']);can=load(entry['candidate_summary'])
 if ref['spec']!=can['spec'] or set(ref['data'])!=set(can['data']):raise ValueError('Task/batch or complete environment/inference pairing mismatch')
 keys=sorted(ref['data']);envs=sorted({k[0] for k in keys});infs=sorted({k[1] for k in keys})
 if not envs or set(keys)!={(e,i) for e in envs for i in infs}:raise ValueError('Sparse environment/inference matrix')
 success=np.array([[can['data'][(e,i)]['success']-ref['data'][(e,i)]['success'] for i in infs] for e in envs]);score=np.array([[can['data'][(e,i)]['score']-ref['data'][(e,i)]['score'] for i in infs] for e in envs]);rng=np.random.default_rng(20261129);indices=rng.integers(0,len(envs),(20000,len(envs)));sci=np.quantile(success.mean(1)[indices].mean(1),[.025,.975]);qci=np.quantile(score.mean(1)[indices].mean(1),[.025,.975])
 perinfer=[]
 for column,inf in enumerate(infs):
  d=success[:,column];w=int((d>0).sum());l=int((d<0).sum());perinfer.append(dict(inference_seed=inf,wins=w,losses=l,mcnemar_exact_p=mcnemar(w,l),success_difference=float(d.mean())))
 efficiency={}
 for label,strategy in [('reference',ref),('candidate',can)]:
  delays=metric(strategy['calls'],'prediction_ms');nfe=metric(strategy['calls'],'nfe')
  efficiency[label]=dict(pooled_call_p95_ms=float(np.percentile(delays,95)) if delays else None,mean_actual_nfe_per_decision=float(np.mean(nfe)) if nfe else None,calls=len(strategy['calls']),nfe_rule='Recorded calls nfe is already per-call delta; no differencing performed')
 return dict(id=entry['id'],scope='DEVELOPMENT_ONLY',task=ref['spec'][0],batch=ref['spec'][1],environments=len(envs),inference_seeds=infs,paired_episodes=len(keys),success_difference=float(success.mean()),success_ci95=sci.tolist(),score_difference=float(score.mean()),score_ci95=qci.tolist(),mcnemar_by_inference=perinfer,efficiency=efficiency,source_sha256=dict(reference=ref['sources'],candidate=can['sources']),bootstrap_replicates=20000,bootstrap_unit='environment cluster retaining all inference seeds',noninferiority_claim='NOT_ASSESSED_DEVELOPMENT_ONLY')
def main():
 p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();plan=read(a.plan)
 if not isinstance(plan,list) or len({e['id'] for e in plan})!=len(plan):raise ValueError('Require explicit list with unique comparison IDs')
 results=[compare(e) for e in plan];a.output.mkdir(parents=True,exist_ok=False)
 (a.output/'paired_development.json').write_text(json.dumps(dict(scope='DEVELOPMENT_ONLY',plan_sha256=sha(a.plan),comparisons=results),indent=2),encoding='utf-8')
 with (a.output/'paired_development.csv').open('x',encoding='utf-8',newline='') as f:
  fields=['id','task','batch','environments','paired_episodes','success_difference','success_ci95','score_difference','score_ci95','scope'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:json.dumps(r[k]) if isinstance(r[k],list) else r[k] for k in fields} for r in results])
 print(json.dumps(results,indent=2))
if __name__=='__main__':main()
