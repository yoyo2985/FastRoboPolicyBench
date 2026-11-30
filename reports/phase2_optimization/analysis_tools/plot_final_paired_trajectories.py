"""Descriptively selected same-seed frozen-test trajectory pairs; no new inference."""
import argparse,json,csv,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--reference',default='fast20');p.add_argument('--candidate',default='afdp_joint');p.add_argument('--inference-seed',type=int,default=42);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);found={};sources=[];reason=None
for path in a.runs.rglob('summary.json'):
 d=json.loads(path.read_text());cid=d.get('candidate_id')
 if d.get('status')!='DONE' or d.get('scope')!='INDEPENDENT_FROZEN_TEST' or d.get('task','pusht')!='pusht' or d.get('inference_seed')!=a.inference_seed or cid not in [a.reference,a.candidate]:continue
 if cid in found:raise ValueError('Duplicate candidate/inference summary: '+cid)
 episodes=path.parent/'episodes.json';raw=path.parent/'trajectories_by_seed.npz'
 if not episodes.exists() or not raw.exists():reason='MISSING_EPISODES_OR_RAW';continue
 found[cid]=(d,{int(e['seed']):e for e in json.loads(episodes.read_text())},raw);sources.extend([path,episodes,raw])
rows=[];categories=[('BothSuccess',True,True),('BothFail',False,False),('CandidateOnlySuccess',False,True),('ReferenceOnlySuccess',True,False)]
if len(found)==2:
 ref=found[a.reference];can=found[a.candidate]
 if set(ref[1])!=set(can[1]):raise ValueError('Unmatched frozen environment pairs')
 with np.load(ref[2]) as rz,np.load(can[2]) as cz:
  fig,axs=plt.subplots(2,2,figsize=(12,10));rf,ra=plt.subplots(2,2,figsize=(12,8))
  for ax,rw,(name,rs,cs) in zip(axs.flat,ra.flat,categories):
   seeds=sorted(e for e in ref[1] if bool(ref[1][e]['success'])==rs and bool(can[1][e]['success'])==cs)
   if not seeds:
    ax.text(.5,.5,name+'\nNot observed among paired frozen runs',ha='center',transform=ax.transAxes);rw.text(.5,.5,'Category not observed',ha='center',transform=rw.transAxes);ax.set_axis_off();rw.set_axis_off();rows.append(dict(category=name,status='NOT_OBSERVED',seed='',inference_seed=a.inference_seed,selection_rule='minimum seed in outcome category'));continue
   seed=seeds[0];rows.append(dict(category=name,status='OBSERVED_EXAMPLE',seed=seed,inference_seed=a.inference_seed,selection_rule='minimum seed in outcome category'))
   for label,z,e,color in [(a.reference,rz,ref[1][seed],'tab:blue'),(a.candidate,cz,can[1][seed],'tab:orange')]:
    state=z[f'seed_{seed}_states'][:,:20];centroid=state[:,:18].reshape(-1,9,2).mean(1);agent=state[:,-2:];ax.plot(agent[:,0],agent[:,1],color=color,label=label+' agent');ax.plot(centroid[:,0],centroid[:,1],ls='--',color=color,label=label+' keypoint centroid');rewards=z[f'seed_{seed}_rewards'];rw.plot(np.arange(len(rewards)),rewards,color=color,label=label);ax.plot(agent[0,0],agent[0,1],'o',color=color)
   title=f'{name} | seed {seed} | inference {a.inference_seed}\n{a.reference}: score {ref[1][seed]["score"]:.3f}; {a.candidate}: score {can[1][seed]["score"]:.3f}';ax.set(title=title,xlabel='Observed x',ylabel='Observed y',aspect='equal');ax.legend(fontsize=7);rw.set(title=title,xlabel='Control tick',ylabel='Recorded reward');rw.legend(fontsize=8)
  for figure,name in [(fig,'final_paired_observed_trajectories'),(rf,'final_paired_recorded_rewards')]:
   figure.suptitle('Descriptive examples: minimum seed per outcome category; not population inference\nKeypoint centroid is observed proxy, not rigid-body ground-truth center',fontsize=11);figure.tight_layout(rect=(0,0,1,.94))
   for ext in ['png','svg','pdf']:figure.savefig(a.output/(name+'.'+ext),dpi=180)
   plt.close(figure)
 with (a.output/'selected_examples.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(a.output/'source.json').write_text(json.dumps(dict(status='OBSERVED_FROZEN_DESCRIPTIVE_EXAMPLES' if len(found)==2 else 'PENDING_FROZEN_RAW_DATA',reason=reason,inference_seed=a.inference_seed,reference=a.reference,candidate=a.candidate,selection='minimum seed separately in each paired outcome category; no strategy changes',sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
