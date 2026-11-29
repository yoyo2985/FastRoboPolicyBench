"""Privileged replay Oracle diagnostic, not deployable online acceleration.
120 truncated branches are NOT full evaluation episodes. Batch1 proposals may
vary from batch10 source behavior; source is used only for exact replay states.
"""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
from reproductions.evaluation.pusht import make_env,observation,seed_inference
from reproductions.adapters.fast_diffusion import load_fast_diffusion


def replay(seed,t,states,actions,rewards,dones):
 env=make_env();env.seed(seed);obs=env.reset()
 error=float(np.max(np.abs(obs-states[0])));re=0.
 for j in range(t):
  obs,r,d,_=env.step(actions[j]);error=max(error,float(np.max(np.abs(obs-states[j+1]))));re=max(re,abs(float(r)-float(rewards[j])))
  if bool(d)!=bool(dones[j]):env.close();raise RuntimeError('Replay done mismatch')
 if error>1e-9 or re>1e-12:env.close();raise RuntimeError('Replay parity failed '+str((error,re)))
 return env,obs,error,re


def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed-start',type=int,default=28112800);p.add_argument('--horizon',type=int,default=64);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=False);data=np.load(a.source);torch.set_num_threads(4)
 policy=load_fast_diffusion(a.checkpoint,torch.device('cuda'),'pusht',10,8,rollout_batch=1)
 rows=[];parity=[];rank=[];saved={};started=time.perf_counter()
 for slot in range(10):
  states=data[f'{slot}_states'];actions=data[f'{slot}_actions'];rewards=data[f'{slot}_rewards'];dones=data[f'{slot}_terminations'];seed=a.seed_start+slot
  for t in (8,32,64):
   if t>=len(actions) or np.any(dones[:t]):continue
   prefix_best=float(np.max(rewards[:t])) if t else 0.
   saved[f'{seed}_{t}_prefix_actions']=actions[:t].copy()
   candidates=[];proposal_times=[]
   for k in range(4):
    env,obs,se,re=replay(seed,t,states,actions,rewards,dones);env.close()
    policy.reset(1,seed);policy.observe(observation(states[t-1]));policy.observe(observation(obs));seed_inference(4200+k)
    torch.cuda.synchronize();proposal_started=time.perf_counter();candidate=policy.predict(observation(obs));torch.cuda.synchronize();proposal_times.append(time.perf_counter()-proposal_started);candidates.append(candidate.copy())
   outcomes=[]
   for k,candidate in enumerate(candidates):
    branch_start=time.perf_counter();env,obs,se,re=replay(seed,t,states,actions,rewards,dones)
    parity.append(dict(seed=seed,t=t,candidate=k,state_max_abs=se,reward_max_abs=re,status='VERIFIED'))
    policy.reset(1,seed);policy.observe(observation(states[t-1]));policy.observe(observation(obs));seed_inference(123)
    best=prefix_best;short=None;branch_actions=[];branch_rewards=[];done=False
    try:
     pending=candidate
     for step in range(a.horizon):
      if step and step%8==0:pending=policy.predict(observation(obs))
      action=pending[step%8];obs,r,done,_=env.step(action);best=max(best,float(r));policy.observe(observation(obs));branch_actions.append(action.copy());branch_rewards.append(float(r))
      if step==7:short=best
      if done:break
     if short is None:short=best
    finally:env.close()
    torch.cuda.synchronize();elapsed=time.perf_counter()-branch_start
    row=dict(seed=seed,control_step=t,candidate=k,inference_seed=4200+k,prefix_best=prefix_best,short8_best=short,long64_best=best,short_gain=short-prefix_best,long_gain=best-prefix_best,branch_steps=len(branch_actions),done=done,wall_seconds=elapsed,proposal_seconds=proposal_times[k],scope='PRIVILEGED_TRUNCATED_DIAGNOSTIC_NOT_FULL_EPISODE')
    rows.append(row);outcomes.append(row);saved[f'{seed}_{t}_{k}_actions']=np.asarray(branch_actions);saved[f'{seed}_{t}_{k}_rewards']=np.asarray(branch_rewards)
   for count in (1,2,4):
    o=outcomes[:count];selected=int(np.argmax([x['short_gain'] for x in o]));random_mean=float(np.mean([x['long_gain'] for x in o]));oracle=float(max(x['long_gain'] for x in o));chosen=o[selected]['long_gain']
    rank.append(dict(seed=seed,t=t,k=count,chosen=selected,selected_long_gain=chosen,random_expected_gain=random_mean,long_oracle_gain=oracle,selected_minus_random=chosen-random_mean,regret=oracle-chosen))
 np.savez_compressed(a.output/'branch_trajectories.npz',**saved)
 for name,values in [('candidate_outcomes',rows),('replay_parity',parity),('ranking',rank)]:
  with (a.output/(name+'.csv')).open('w',newline='') as f:
   if values:w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
 selected=[r for r in rank if r['k']==4];gain=float(np.mean([r['selected_minus_random'] for r in selected])) if selected else None
 result=dict(status='DEVELOPMENT_ONLY',full_evaluation_episodes=0,truncated_branches=len(rows),decision_states=len(selected),mean_k4_selected_minus_random_gain=gain,wall_seconds=time.perf_counter()-started,scorer_decision='STOP_NO_POSITIVE_ORACLE_EVIDENCE' if gain is None or gain<=0 else 'REQUIRES_HELDOUT_RANK_VALIDATION_BEFORE_SCORER',source=str(a.source),replay_state_atol=1e-9,replay_reward_atol=1e-12,proposal_batch=1,source_batch=10,extra_simulation=True)
 (a.output/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
