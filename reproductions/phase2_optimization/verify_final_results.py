"""Verify frozen-test coverage and initial observable equality; never full-state claim."""
import argparse,json
from pathlib import Path
import numpy as np
from reproductions.phase2_optimization.final_evaluate import read,sha,validate_job

def verify_backend(summary,job,summary_directory):
 if job['task']!='pusht':return
 expected=dict(precision='fp32',tf32_matmul=False,tf32_cudnn=False,graph=False,compile=False,rollout_batch=10)
 for key,value in expected.items():
  actual=summary.get(key)
  if type(actual) is not type(value) or actual!=value:raise ValueError('Actual PushT backend drift/missing '+key)
 if job.get('precision')!='fp32' or job.get('tf32_matmul') is not False or job.get('tf32_cudnn') is not False:raise ValueError('Frozen PushT backend declaration invalid')
 request=read(Path(summary_directory)/'request.json')
 for key,value in dict(precision='fp32',graph=False,compile=False,inference_mode=False,batch=10).items():
  actual=request.get(key)
  if type(actual) is not type(value) or actual!=value:raise ValueError('Actual PushT request backend drift/missing '+key)

def verify(manifest,expected_sha,root):
 if sha(manifest)!=expected_sha:raise ValueError('Manifest SHA mismatch')
 m=read(manifest);reg=read(m['registry_path'])
 if sha(m['registry_path'])!=m['registry_sha256']:raise ValueError('Registry SHA mismatch')
 for path,h in m['files'].items():
  if sha(path)!=h:raise ValueError('Source/asset drift '+path)
 receipts={}
 for p in root.rglob('frozen_job_receipt.json'):
  r=read(p)
  if r.get('manifest_sha256')!=expected_sha:continue
  if r['job_id'] in receipts:raise ValueError('Duplicate job receipt '+r['job_id'])
  receipts[r['job_id']]=(p.parent,r)
 expected={j['id'] for j in m['jobs']}
 if set(receipts)!=expected:raise ValueError('Missing/unexpected jobs '+str((sorted(expected-set(receipts)),sorted(set(receipts)-expected))))
 initials={};rows=[]
 for job in m['jobs']:
  cid=validate_job(job,reg);directory,receipt=receipts[job['id']];summaries=list(directory.glob('summary.json'))+list(directory.glob('statistics/summary.json'))
  if len(summaries)!=1:raise ValueError('Summary cardinality')
  sp=summaries[0];s=read(sp);eps=read(sp.parent/'episodes.json');seeds=sorted(int(e['seed']) for e in eps)
  if s.get('status')!='DONE' or seeds!=sorted(job['environment_seeds']) or s.get('episodes')!=len(seeds) or s.get('inference_seed')!=job['inference_seed']:raise ValueError('Outcome scope mismatch '+job['id'])
  if s.get('candidate_id')!=cid or s.get('task')!=job['task'] or s.get('scope')!='INDEPENDENT_FROZEN_TEST' or s.get('manifest_sha256')!=expected_sha or s.get('registry_sha256')!=m['registry_sha256']:raise ValueError('Provenance mismatch')
  verify_backend(s,job,sp.parent)
  init=read(sp.parent/'initial_observations.json');init=init if isinstance(init,list) else init['records'];hashes={int(r['seed']):r.get('initial_observation_sha256',r.get('sha256')) for r in init}
  if sorted(hashes)!=seeds or not all(hashes.values()):raise ValueError('Initial observation receipt coverage')
  key=(job['task'],job['inference_seed'])
  if key in initials and initials[key]!=hashes:raise ValueError('Initial observations differ across candidates')
  initials[key]=hashes
  trace=sp.parent/'trajectories_by_seed.npz';validated=False
  if job['task']=='pusht' and not trace.exists():raise ValueError('PushT raw per-seed trace absent')
  if trace.exists():
   with np.load(trace,allow_pickle=False) as z:
    for e in eps:
     seed=int(e['seed']);actions=z[f'seed_{seed}_actions'];states=z[f'seed_{seed}_states'];rewards=z[f'seed_{seed}_rewards'];done=z[f'seed_{seed}_terminations']
     if len(states)!=len(actions)+1 or len(actions)!=len(rewards) or len(done)!=len(actions) or len(actions)!=e['steps']:raise ValueError('Trajectory seed bounds invalid')
     if not all(np.isfinite(x).all() for x in (actions,states,rewards)):raise ValueError('Nonfinite trajectory')
   validated=True
  rows.append(dict(job_id=job['id'],task=job['task'],candidate_id=cid,episodes=len(eps),initial_observable_verified=True,raw_trajectory_bounds_verified=validated))
 return dict(status='VERIFIED',jobs=len(rows),episodes=sum(r['episodes'] for r in rows),records=rows,initial_equality_scope='Initial observable arrays only; not complete physical simulator state',raw_cross_task_scope='Raw trajectory bounds checked only where stored; cross initial observation receipts required')

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--manifest-sha256',required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();d=verify(a.manifest,a.manifest_sha256,a.results)
 with a.output.open('x',encoding='utf-8') as f:json.dump(d,f,indent=2)
 print(json.dumps(d,indent=2))
if __name__=='__main__':main()
