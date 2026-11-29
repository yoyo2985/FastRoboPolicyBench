"""Four remaining figure categories; only explicit observed inputs produce figures."""
import argparse,json,csv,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);catalogue={k:{'status':'PENDING_REVIEWED_DATA'} for k in ['afdp_ablation','async_timing','independent_confidence','cross_task_heatmap']}
 def save(name,sources):
  plt.tight_layout();plt.savefig(a.output/(name+'.png'),dpi=180);plt.savefig(a.output/(name+'.svg'));plt.close();catalogue[name]={'status':'OBSERVED','sources':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
 fair=[]
 for path in a.root.rglob('summary.json'):
  if not (any('fair' in part.lower() for part in path.parts) or (any(part.startswith('b4_') for part in path.parts) and any('plan_' in part and ('0.06' in part or '.06' in part) for part in path.parts))):continue
  d=json.loads(path.read_text())
  if d.get('status')=='DONE' and d.get('success_rate') is not None:fair.append((path,d))
 if fair:
  # One row per distinct run, with complete paths confined to the provenance JSON.
  unique={}
  for path,d in fair:
   name=path.parent.name
   key=(name,d.get('seed_start'),d.get('inference_seed'),d.get('success_count'),d.get('episodes'))
   unique.setdefault(key,(path,d))
  fair=list(unique.values())
  panels=[[(p,d) for p,d in fair if 'B3_' in p.parent.name],[(p,d) for p,d in fair if 'B3_' not in p.parent.name]]
  panels=[group for group in panels if group]
  fig,axs=plt.subplots(len(panels),1,figsize=(10,3.2+2.1*len(panels)),gridspec_kw={'height_ratios':[max(2,len(g)) for g in panels]},squeeze=False)
  for ax,group in zip(axs[:,0],panels):
   labels=[]
   for i,(path,d) in enumerate(group):
    name=path.parent.name;c=d.get('chunk',d.get('action_chunk','?'))
    if 'B3_matched_nfe' in name:label='Fixed NFE'+name.split('nfe')[-1]+f' | C={c}'
    elif 'B4_fixed_c' in name:label=f'Fixed DDIM10 | C={c}'
    elif 'B4_only_chunk_' in name:label='Only chunk '+name.split('B4_only_chunk_')[-1]+' | NFE10, adaptive C'
    else:label='Joint AF-DP plan .06 | NFE6/20, adaptive C2/8'
    labels.append(label);n=d['episodes'];k=d['success_count'];m=k/n;z=1.95996398454;den=1+z*z/n;center=(m+z*z/(2*n))/den;half=z*np.sqrt(m*(1-m)/n+z*z/(4*n*n))/den;low=center-half;high=center+half
    ax.errorbar(m,i,xerr=[[m-low],[high-m]],fmt='o',color='tab:blue',capsize=3);ax.text(min(.97,high+.025),i,f'{k}/{n}',va='center',fontsize=10)
   ax.set_yticks(range(len(group)),labels,fontsize=10);ax.invert_yaxis();ax.set(xlim=(0,1),xlabel='Success fraction; descriptive 95% Wilson interval');ax.grid(axis='x',alpha=.2)
   ax.set_title('B3 fixed-budget controls (separate comparison)' if 'B3_' in group[0][0].parent.name else 'B4 execution-length and joint-controller ablation',loc='left',fontsize=11)
  fig.suptitle('Development: 40 common environments, inference seed42, batch10',fontsize=13)
  fig.text(.5,.015,'Wilson intervals describe each rate; overlap/non-overlap is not paired evidence of advantage.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.045,1,.96))
  for ext in ['png','svg','pdf']:fig.savefig(a.output/('afdp_ablation.'+ext),dpi=180)
  plt.close(fig);catalogue['afdp_ablation']={'status':'OBSERVED_DEVELOPMENT','sources':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p,d in fair}}
 wall=[]
 for path in a.root.rglob('async_jobs.json'):
  d=json.loads(path.read_text());jobs=[j for j in d.get('jobs',[]) if all(k in j for k in ['submit_wall','start_wall','gpu_done_wall'])]
  if jobs:wall.append((path,jobs,d.get('events',[])))
 sync=[]
 for path in a.root.rglob('wall_trace.json'):
  if not any('D2_wall' in part for part in path.parts):continue
  d=json.loads(path.read_text());events=[e for e in d.get('events',[]) if e.get('event')=='predict' and 'start' in e and 'end' in e]
  if events:sync.append((path,events))
 if wall or sync:
  fig,axs=plt.subplots(len(wall)+len(sync),1,figsize=(12,max(4,(len(wall)+len(sync))*2.6)),squeeze=False)
  for ax,(path,jobs,events) in zip(axs[:,0],wall):
   for i,j in enumerate(jobs[:30]):ax.broken_barh([(j['start_wall'],j['gpu_done_wall']-j['start_wall'])],(i-.35,.7),facecolors='tab:blue');ax.plot(j['submit_wall'],i,'k.',ms=3)
   for e in events[:60]:
    if 'predict_start' in e and 'predict_end' in e:ax.axvspan(e['predict_start'],e['predict_end'],color='tab:orange',alpha=.1)
   ax.set(xlabel='Measured wall seconds from controller origin',ylabel='Worker job index',title=f'{path.parent.name}: first30 jobs; black submit, blue worker, orange controller predict')
  for ax,(path,events) in zip(axs[len(wall):,0],sync):
   for i,e in enumerate(events[:30]):ax.broken_barh([(e['start'],e['end']-e['start'])],(i-.35,.7),facecolors='tab:orange')
   ax.set(xlabel='Measured wall seconds from THIS run origin; not aligned across runs',ylabel='Sync prediction index',title=f'{path.parent.name}: synchronous predict intervals, first30')
  fig.suptitle('Measured synchronous/asynchronous intervals; each panel has its own run origin')
  save('async_timing',[p for p,j,e in wall]+[p for p,e in sync])
 for path in a.root.rglob('*.csv'):
  if 'independent' not in str(path).lower() and 'final' not in str(path).lower():continue
  rows=list(csv.DictReader(path.open(encoding='utf-8-sig')))
  if not rows or not all(k in rows[0] for k in ['candidate','success_difference','paired_ci_low','paired_ci_high']):continue
  blocked=all(int(r.get('cluster_block_size',1))>1 and r.get('block_cluster_ci_low') is not None for r in rows)
  lowkey,highkey=('block_cluster_ci_low','block_cluster_ci_high') if blocked else ('paired_ci_low','paired_ci_high')
  m=np.array([float(r['success_difference']) for r in rows]);lo=np.array([float(r[lowkey]) for r in rows]);hi=np.array([float(r[highkey]) for r in rows]);fig,ax=plt.subplots(figsize=(9,5));ax.errorbar(range(len(rows)),m,yerr=[m-lo,hi-m],fmt='o');ax.axhline(-.05,color='red',ls='--');ax.set_xticks(range(len(rows)),[r['candidate'] for r in rows],rotation=20);ax.set(ylabel=('Batch-block' if blocked else 'Environment-cluster')+' paired success difference (95% CI)',title='Frozen independent evidence only; noninferiority margin -5pp');save('independent_confidence',[path]);break
 cross=[]
 for path in a.root.rglob('summary.json'):
  if not any('cross' in part.lower() for part in path.parts):continue
  d=json.loads(path.read_text())
  if d.get('status')=='DONE' and d.get('success_rate') is not None and d.get('scope')=='INDEPENDENT_FROZEN_TEST' and d.get('candidate_id'):cross.append((path,d))
 if cross:
  tasks=sorted({d['task'] for p,d in cross});labels=['fast_baseline','candidate_fixed_ddim'];matrix=np.full((len(tasks),2),np.nan);annotations={};used=[]
  grouped={}
  for path,d in cross:
   candidate=d['candidate_id']
   if candidate not in labels:continue
   grouped.setdefault((d['task'],candidate),[]).append((path,d))
  for (task,candidate),items in grouped.items():
   n=sum(d['episodes'] for p,d in items);success=sum(d['success_count'] for p,d in items);i=tasks.index(task);j=labels.index(candidate);matrix[i,j]=success/n;nfes=sorted({str(d.get('nfe_per_decision',d.get('num_inference_steps','?'))) for p,d in items});annotations[(i,j)]=f'{success}/{n}\nNFE={",".join(nfes)}';used.extend(p for p,d in items)
  fig,ax=plt.subplots(figsize=(9,5));im=ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis');ax.set_yticks(range(len(tasks)),tasks);ax.set_xticks(range(2),labels,rotation=15,ha='right');ax.set_title('Frozen independent cross-task results; environment/inference repeated runs retained')
  for (i,j),text in annotations.items():ax.text(j,i,text,ha='center',va='center',color='white',fontsize=9)
  fig.colorbar(im,ax=ax,label='Success fraction; missing cells masked');save('cross_task_heatmap',used)
 (a.output/'final_missing_catalogue.json').write_text(json.dumps(catalogue,indent=2));print(json.dumps(catalogue,indent=2))
if __name__=='__main__':main()
