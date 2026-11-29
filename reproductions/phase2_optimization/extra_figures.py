"""Additional measured figures; no fabricated fallback or synthetic curves."""
import argparse,json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False,parents=True);sources={}
 def save(name,paths):
  plt.tight_layout();plt.savefig(a.output/(name+'.png'),dpi=160);plt.close();sources[name]=[str(x) for x in paths]
 grids=[]
 for path in a.runs.rglob('scheduler.json'):
  d=read(path);e=d.get('execution',d)
  if e.get('spacing') and e.get('timesteps'):grids.append((path,e))
 if grids:
  unique={}
  for path,e in grids:unique.setdefault((e['spacing'],e.get('endpoint'),len(e['timesteps'])),(path,e))
  fig,axes=plt.subplots(1,2,figsize=(12,5))
  for path,e in unique.values():
   idx=0 if e.get('endpoint')=='legacy' else 1;axes[idx].plot(range(len(e['timesteps'])),e['timesteps'],marker='.',label=e['spacing']+' N'+str(len(e['timesteps'])))
  for ax,label in zip(axes,['Legacy endpoint','Full endpoint']):ax.set(xlabel='Actual network call index',ylabel='Training noise timestep',title=label);ax.legend(fontsize=7)
  save('04_timestep_arrays',[p for p,e in unique.values()])
 ranks=list(a.runs.rglob('ranking.csv'))
 if ranks:
  fig,ax=plt.subplots(figsize=(8,5));values=[];labels=[]
  for path in ranks:
   rows=list(csv.DictReader(path.open(encoding='utf-8-sig')))
   for k in (1,2,4):
    x=[float(r['selected_minus_random']) for r in rows if int(r['k'])==k]
    if x:values.append(x);labels.append(path.parent.name+' K'+str(k))
  ax.boxplot(values,labels=labels);ax.axhline(0,color='black',lw=1);ax.set_ylabel('64-step gain selected by short8 ranking minus random expected');ax.set_title('Privileged truncated Oracle diagnostic');plt.xticks(rotation=45);save('16_candidate_ranking',ranks)
 asyncs=list(a.runs.rglob('async_jobs.json'))
 if asyncs:
  vals=[]
  for path in asyncs:
   d=read(path)
   for j in d.get('jobs',[]):
    for key in ('worker_elapsed_ms','elapsed_ms','duration_ms','observation_age'):
     if isinstance(j.get(key),(int,float)):vals.append((path.name,key,j[key],path))
  if vals:
   keys=sorted({v[1] for v in vals});plt.figure(figsize=(9,5));plt.boxplot([[v[2] for v in vals if v[1]==k] for k in keys],labels=keys);plt.ylabel('Actual recorded field units (ms except age control steps)');plt.title('Asynchronous worker measured quantities; distinct units explicitly labeled');save('15_async_measured_timing',asyncs)
 trainlogs=list(a.runs.rglob('train.jsonl'))
 if trainlogs:
  plt.figure(figsize=(11,6));used=[]
  for path in trainlogs:
   rows=[]
   for line in path.read_text(encoding='utf-8-sig').splitlines():
    try:rows.append(json.loads(line))
    except json.JSONDecodeError:continue
   xx=[];yy=[]
   for row in rows:
    loss=row.get('loss',row.get('train_loss'));step=row.get('step',row.get('update'))
    if loss is not None and step is not None:xx.append(step);yy.append(loss)
   if xx:plt.plot(xx,yy,label=path.parent.name,alpha=.7);used.append(path)
  if used:plt.yscale('log');plt.xlabel('Recorded training update');plt.ylabel('Actual training loss (objectives differ)');plt.title('Training diagnostics; offline loss does not establish closed-loop quality');plt.legend(fontsize=6);save('08_measured_training_losses',used)
  else:plt.close()
 (a.output/'figure_sources.json').write_text(json.dumps(sources,indent=2),encoding='utf-8');print(json.dumps(sources,indent=2))
if __name__=='__main__':main()
