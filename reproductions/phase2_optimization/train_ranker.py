"""E CPU scorer fit/held-out validation; split strictly by environment.
Features are ordinary observation + proposed physical action prefix, no simulator internals.
Targets use privileged truncated Oracle simulation and are explicitly diagnostic.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from reproductions.evaluation.pusht import observation


def features(obs,actions):return np.concatenate([np.asarray(obs,dtype=np.float32).reshape(-1)/512,np.asarray(actions,dtype=np.float32)[:8].reshape(-1)/512])
def network():return nn.Sequential(nn.Linear(36,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,1))
def dataset(root,source,seed_start):
 branches=np.load(root/'branch_trajectories.npz');src=np.load(source);rows=list(csv.DictReader((root/'candidate_outcomes.csv').open()));x=[];y=[];keys=[]
 for r in rows:
  seed,t,k=int(r['seed']),int(r['control_step']),int(r['candidate']);slot=seed-seed_start
  if not 0<=slot<10:raise ValueError('Source scene mismatch')
  actions=branches[f'{seed}_{t}_{k}_actions']
  if len(actions)<8:continue
  x.append(features(observation(src[f'{slot}_states'][t]),actions));y.append(float(r['long_gain']));keys.append((seed,t,k))
 return np.array(x,dtype=np.float32),np.array(y,dtype=np.float32),keys

def main():
 p=argparse.ArgumentParser();p.add_argument('--train-oracle',type=Path,required=True);p.add_argument('--train-source',type=Path,required=True);p.add_argument('--train-seed-start',type=int,default=28112800);p.add_argument('--validation-oracle',type=Path,required=True);p.add_argument('--validation-source',type=Path,required=True);p.add_argument('--validation-seed-start',type=int,default=28112810);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 x,y,keys=dataset(a.train_oracle,a.train_source,a.train_seed_start);vx,vy,vkeys=dataset(a.validation_oracle,a.validation_source,a.validation_seed_start)
 if set(k[0] for k in keys)&set(k[0] for k in vkeys):raise ValueError('Environment leakage')
 torch.set_num_threads(2);torch.manual_seed(42);net=network();opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01);tx=torch.from_numpy(x);ty=torch.from_numpy(y)[:,None];logs=[]
 for step in range(1000):
  opt.zero_grad();loss=nn.functional.smooth_l1_loss(net(tx),ty);loss.backward();opt.step()
  if step%50==0:logs.append(dict(update=step,loss=float(loss)))
 with torch.no_grad():pred=net(torch.from_numpy(vx)).numpy().ravel()
 rows=[]
 for seed,t in sorted({k[:2] for k in vkeys}):
  ix=[i for i,k in enumerate(vkeys) if k[:2]==(seed,t)]
  if len(ix)!=4:continue
  selected=ix[int(np.argmax(pred[ix]))];rows.append(dict(seed=seed,t=t,chosen=vkeys[selected][2],selected_gain=float(vy[selected]),random_expected_gain=float(vy[ix].mean()),difference=float(vy[selected]-vy[ix].mean())))
 envs=sorted({r['seed'] for r in rows})
 if len(envs)<5:raise ValueError('Insufficient heldout environments with4 complete candidateprefixes')
 diff=np.array([np.mean([r['difference'] for r in rows if r['seed']==seed]) for seed in envs]);rng=np.random.default_rng(42);boot=diff[rng.integers(0,len(diff),(20000,len(diff)))].mean(axis=1);lo,hi=np.quantile(boot,[.025,.975]);passed=bool(lo>0)
 torch.save(dict(model=net.state_dict(),feature_schema='20 observedstate/512 + 8x2candidateactions/512',train_environment_seeds=sorted({k[0] for k in keys}),training_seed=42),a.output/'ranker.pt')
 for name,values in [('training_logs',logs),('heldout_choices',rows)]:
  with (a.output/(name+'.csv')).open('w',newline='') as f:
   if values:w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
 result=dict(status='HELDOUT_DIAGNOSTIC_ONLY',validation_environments=envs,mean_selected_minus_random=float(diff.mean()),cluster_bootstrap95=[float(lo),float(hi)],deploy_gate_passed=passed,decision='ALLOW_BOUNDED_CLOSED_LOOP_DEVELOPMENT' if passed else 'STOP_NO_HELDOUT_RANKING_EVIDENCE',full_evaluation_episodes=0,teacher_online_calls=0)
 (a.output/'validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
