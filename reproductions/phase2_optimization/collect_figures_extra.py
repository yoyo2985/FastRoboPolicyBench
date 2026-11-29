"""Extra measured-data figures; missing evidence is catalogued, never invented."""
import argparse,json,csv,hashlib,os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 sources=[];catalogue={};runs=[]
 for path in a.root.rglob('summary.json'):
  try:d=json.loads(path.read_text())
  except Exception:continue
  if d.get('status')!='DONE' or 'media' in path.parts:continue
  runs.append((path,d))
 def save(name,paths):
  plt.tight_layout();plt.savefig(a.output/(name+'.png'),dpi=180);plt.savefig(a.output/(name+'.svg'));plt.close()
  catalogue[name]={'status':'OBSERVED_DEVELOPMENT','sources':[str(x) for x in paths]}
  for x in paths:
   sources.append({'path':str(x),'sha256':hashlib.sha256(x.read_bytes()).hexdigest()})
 for family in ['b1','ddim','modern']:
  selected=[(p,d) for p,d in runs if any(x.startswith(family+'_') for x in p.parts) and d.get('nfe_per_decision') and d.get('success_rate') is not None]
  if not selected:continue
  for field,label,suffix in [('success_rate','Success fraction','success'),('p95','Synchronized batch decision P95 ms','latency')]:
   fig,ax=plt.subplots(figsize=(10,5))
   for path,d in selected:
    n=d['nfe_per_decision'];v=d.get('prediction_ms_all_calls',{}).get('p95') if field=='p95' else d[field]
    if v is None:continue
    ax.scatter(n,v);ax.annotate(f'{path.parent.parent.name}; n={d["episodes"]}, C={d.get("action_chunk","?")}, B={d.get("rollout_batch","?")}',(n,v),fontsize=6)
   ax.set(xlabel='Actual NFE per decision',ylabel=label,title=f'{family}: observed configurations; protocols shown per point')
   save(f'solver_{family}_nfe_{suffix}',[p for p,d in selected])
 # Discover actual saved schedules, rather than reconstructing scheduler names.
 schedules=[]
 def walk(obj):
  if isinstance(obj,dict):
   for k,v in obj.items():
    if k=='timesteps' and isinstance(v,list) and v and all(isinstance(x,(int,float)) for x in v):yield v
    else:yield from walk(v)
  elif isinstance(obj,list):
   for v in obj:yield from walk(v)
 for path in a.root.rglob('*.json'):
  if not any(x.startswith('b2_') for x in path.parts):continue
  try:
   for ts in walk(json.loads(path.read_text())):
    if len(schedules)<20:schedules.append((path,ts))
  except Exception:pass
 if schedules:
  plt.figure(figsize=(11,6))
  for path,ts in schedules:plt.plot(np.linspace(0,1,len(ts)),ts,'.-',label=f'{path.parent.name}: NFE={len(ts)}')
  plt.xlabel('Normalized network-call index');plt.ylabel('Saved training timestep');plt.title('B2 actual saved timestep arrays (development)');plt.legend(fontsize=6,ncol=2)
  save('timestep_arrays',[p for p,t in schedules])
 # Actual asynchronous event streams: plot only columns present in source CSV.
 for path in a.root.rglob('*events*.csv'):
  if not any(x.startswith('d2_') for x in path.parts):continue
  with path.open() as f:rows=list(csv.DictReader(f))
  numeric={}
  for key in rows[0] if rows else []:
   if any(token in key.lower() for token in ['age','latency','duration','time']):
    try:numeric[key]=[float(r[key]) for r in rows]
    except (ValueError,TypeError):pass
  if not numeric:continue
  fig,axs=plt.subplots(len(numeric),1,figsize=(10,2.5*len(numeric)),squeeze=False)
  for ax,(key,values) in zip(axs[:,0],numeric.items()):ax.plot(values);ax.set(ylabel=key,xlabel='Recorded event index')
  fig.suptitle(f'D2 measured event stream: {path.parent.name}; events={len(rows)}')
  save('async_events_'+path.parent.name,[path])
 for path in a.root.rglob('async_jobs.json'):
  try:jobs=json.loads(path.read_text()).get('jobs',[])
  except Exception:continue
  if not jobs:continue
  fig,axs=plt.subplots(2,1,figsize=(10,6))
  axs[0].plot([j['adapter_inference_ms'] for j in jobs]);axs[0].set(ylabel='Worker inference ms',xlabel='Recorded worker job index')
  axs[1].scatter([j['observation_tick'] for j in jobs],[j['adapter_inference_ms'] for j in jobs],s=5);axs[1].set(xlabel='Observation control tick (may reset by group)',ylabel='Worker inference ms')
  fig.suptitle(f'D2 {path.parent.name}: {len(jobs)} observed worker jobs; not a reconstructed wall-clock timeline')
  save('async_jobs_'+path.parent.name,[path])
 for name in ['training_cost_benefit','success_failure_trajectories','candidate_ranking','independent_confidence','cross_task_heatmap']:
  catalogue.setdefault(name,{'status':'GATED_MISSING_REVIEWED_DIRECTION_EVIDENCE'})
 (a.output/'extra_figure_catalogue.json').write_text(json.dumps({'figures':catalogue,'source_hashes':sources,'no_missing_data_fabricated':True},indent=2))
 print(json.dumps({k:v['status'] for k,v in catalogue.items()},indent=2))
if __name__=='__main__':main()
