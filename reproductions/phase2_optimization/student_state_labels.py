"""Development student-state teacher labeling; never uses sealed test states."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from reproductions.adapters.fast_diffusion import load_fast_diffusion

def main():
 p=argparse.ArgumentParser();p.add_argument('--decisions',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=256);p.add_argument('--trajectories',type=Path,required=True)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 from reproductions.phase2_optimization.archive_source import archive_sources
 archive_sources(a.output,[Path(__file__),Path('reproductions/phase2_optimization/archive_source.py'),Path('reproductions/adapters/fast_diffusion.py'),Path('reproductions/adapters/baselines.py')])
 src=np.load(a.decisions);obs=src['observations'];seed=np.asarray(src['episode_seeds'])
 if np.any((seed<28112800)|(seed>28112819)):raise ValueError('Only registered development state seeds permitted')
 # Chronological consecutive policy observations; record source indices explicitly.
 trajectory=np.load(a.trajectories); times=src['control_times']
 flat=obs.reshape(-1,20)
 eligible=[]
 for decision,tick in enumerate(times):
  t=int(tick)
  for slot in range(obs.shape[1]):
   actions=trajectory[f'{slot}_actions'];states=trajectory[f'{slot}_states']
   if t>=len(actions):continue
   if not np.array_equal(np.asarray(obs[decision,slot],dtype=np.float32),np.asarray(states[t,:20],dtype=np.float32)):
    raise ValueError(f'Observation/trajectory mismatch decision={decision} slot={slot} time={t}')
   eligible.append(decision*obs.shape[1]+slot)
 if not eligible:raise ValueError('No live student decision states')
 if a.limit<1:raise ValueError('Positive label limit required')
 chosen=np.asarray(eligible)[np.linspace(0,len(eligible)-1,min(a.limit,len(eligible)),dtype=int)]
 policy=load_fast_diffusion(a.checkpoint,torch.device('cuda'),'pusht',20,8,rollout_batch=16)
 # Capture the already computed full plan; FrozenPolicy itself has no last_plan.
 original_predict_action=policy.dp.predict_action
 captured={}
 def predict_action(*args,**kwargs):
  result=original_predict_action(*args,**kwargs)
  plan=result['action_pred'].detach().cpu().numpy()
  if plan.shape[1:]!=(16,2):raise ValueError('Expected full physical sixteen-action teacher plan')
  captured['plan']=plan.copy()
  return result
 policy.dp.predict_action=predict_action
 all_labels=[];all_disagreement=[];all_frames=[]
 for begin in range(0,len(chosen),16):
  ix=chosen[begin:begin+16];current=flat[ix]
  previous=np.stack([trajectory[str(int(i)%obs.shape[1])+'_states'][max(int(times[int(i)//obs.shape[1]])-1,0),:20] for i in ix])
  policy.reset(len(ix),42);policy.observe(previous);policy.observe(current)
  torch.manual_seed(42);first=policy.predict(current);first_plan=captured['plan'].copy();torch.manual_seed(123);second=policy.predict(current)
  all_labels.append(first_plan);all_frames.append(np.stack([previous,current],axis=1));all_disagreement.append(np.mean((first-second)**2,axis=(1,2)))
 np.savez_compressed(a.output/'labels.npz',observations=flat[chosen],source_indices=chosen,teacher_actions=np.concatenate(all_labels),history_frames=np.concatenate(all_frames),teacher_disagreement=np.concatenate(all_disagreement),source_episode_seeds=seed)
 (a.output/'manifest.json').write_text(json.dumps(dict(status='TEACHER_LABELS_ONLY',samples=len(chosen),source=str(a.decisions),source_decisions_sha256=hashlib.sha256(a.decisions.read_bytes()).hexdigest(),source_trajectories_sha256=hashlib.sha256(a.trajectories.read_bytes()).hexdigest(),teacher_checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),teacher_nfe=20,teacher_samples_per_state=2,teacher_seed=[42,123],scope='observed_development_only',history='previous actual control state from trajectories, source control_times'),indent=2))
if __name__=='__main__':main()
