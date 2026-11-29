"""Privileged replay diagnostic through the full remaining task horizon."""
import argparse,csv,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from reproductions.phase2_optimization.oracle_candidates import replay
from reproductions.evaluation.pusht import observation,seed_inference
from reproductions.evaluation.rollout import episode_score

def nested_metrics(outcomes):
    result=[]
    for k in (1,2,4,8):
        subset=outcomes[:k]
        if len(subset)!=k:raise ValueError('Incomplete nested candidates')
        choice=int(np.argmax([r['short8_gain'] for r in subset]))
        chosen=subset[choice];scores=np.array([r['full_score'] for r in subset]);wins=np.array([r['full_success'] for r in subset],float)
        result.append(dict(k=k,chosen=choice,selected_score=chosen['full_score'],selected_success=int(chosen['full_success']),random_expected_score=float(scores.mean()),random_expected_success=float(wins.mean()),fulltail_oracle_score=float(scores.max()),fulltail_oracle_success=float(wins.max()),score_gain=float(chosen['full_score']-scores.mean()),success_gain=float(chosen['full_success']-wins.mean()),score_regret=float(scores.max()-chosen['full_score'])))
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--policy',choices=('fast','flow'),required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--upstream',type=Path,default=Path('third_party/mip_20261126'));p.add_argument('--seed-start',type=int,default=28112800)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    (a.output/'request.json').write_text(json.dumps(dict(arguments={k:str(v) for k,v in vars(a).items()},source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),full_evaluation_episodes=0,scope='PRIVILEGED_REPLAY_DIAGNOSTIC',scorer_gate_preregistered='K8 short8 rank full-tail success gain environment-cluster CI lower > 0'),indent=2),encoding='utf-8')
    if a.policy=='fast':
        from reproductions.adapters.fast_diffusion import load_fast_diffusion
        policy=load_fast_diffusion(a.checkpoint,torch.device('cuda'),'pusht',10,8,rollout_batch=1)
    else:
        from reproductions.adapters.flow_family import load_family
        from reproductions.phase2_optimization.flow_observe import batch_observe
        policy=batch_observe(load_family(a.checkpoint,a.upstream,torch.device('cuda'),8,6))
        policy.config.sample_mode='stochastic'  # explicit candidate diversity, differs from zero-init baseline
    def predict(obs):
        state=observation(obs)
        return policy.predict(state if a.policy=='fast' else state[None])[0] if a.policy=='flow' else policy.predict(state)
    def reset(states,t,obs):
        policy.reset(1,123);policy.observe(observation(states[max(t-1,0)]));policy.observe(observation(obs))
    data=np.load(a.source);rows=[];ranking=[];parity=[];raw={};started=time.perf_counter()
    def write(name,values):
        if values:
            with (a.output/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    for slot in range(10):
        states,actions,rewards,dones=[data[f'{slot}_{key}'] for key in ('states','actions','rewards','terminations')];seed=a.seed_start+slot
        for t in (8,32,64):
            if t>=len(actions) or np.any(dones[:t]):continue
            candidates=[];proposal_times=[];counts=[];prefix_best=float(np.max(rewards[:t])) if t else 0.
            for k in range(8):
                env,obs,se,re=replay(seed,t,states,actions,rewards,dones);env.close();reset(states,t,obs);seed_inference(4200+k)
                torch.cuda.synchronize();begin=time.perf_counter();candidate=predict(obs);torch.cuda.synchronize()
                candidates.append(candidate.copy());proposal_times.append(time.perf_counter()-begin);counts.append(policy.get_stats()['nfe'])
            candidates=np.asarray(candidates);outcomes=[]
            raw[f'{seed}_{t}_prefix_actions']=actions[:t].copy();raw[f'{seed}_{t}_candidates']=candidates;raw[f'{seed}_{t}_state']=states[t].copy()
            for k,candidate in enumerate(candidates):
                begin=time.perf_counter();env,obs,se,re=replay(seed,t,states,actions,rewards,dones);parity.append(dict(seed=seed,t=t,candidate=k,state_max_abs=se,reward_max_abs=re,status='VERIFIED'))
                reset(states,t,obs);seed_inference(123);tail=[];tail_actions=[];short=None;pending=candidate;done=False
                try:
                    for j in range(300-t):
                        if j and j%8==0:pending=predict(obs)
                        action=pending[j%8];obs,r,done,info=env.step(action);policy.observe(observation(obs));tail.append(float(r));tail_actions.append(action.copy())
                        if j==7:short=max([prefix_best]+tail)-prefix_best
                        if done:break
                finally:env.close()
                if short is None:short=max([prefix_best]+tail)-prefix_best
                score,success=episode_score('pusht',list(map(float,rewards[:t]))+tail);torch.cuda.synchronize()
                row=dict(policy=a.policy,initialization='gaussian' if a.policy=='flow' else 'standard_diffusion_noise',seed=seed,control_step=t,candidate=k,candidate_seed=4200+k,continuation_seed=123,short8_gain=float(short),full_score=float(score),full_success=bool(success),prefix_steps=t,tail_steps=len(tail),total_control_steps=t+len(tail),done=done,proposal_seconds=proposal_times[k],proposal_nfe=counts[k],continuation_nfe=policy.get_stats()['nfe'],branch_wall_seconds=time.perf_counter()-begin,prefix_l2_from_candidate0=float(np.linalg.norm(candidate-candidates[0])),action_total_variation=float(np.linalg.norm(np.diff(candidate,axis=0),axis=1).sum()),scope='PRIVILEGED_REPLAY_DIAGNOSTIC')
                rows.append(row);outcomes.append(row);raw[f'{seed}_{t}_{k}_actions']=np.asarray(tail_actions);raw[f'{seed}_{t}_{k}_rewards']=np.asarray(tail)
            for r in nested_metrics(outcomes):ranking.append(dict(seed=seed,control_step=t,**r))
            write('branches',rows);write('ranking',ranking);write('replay_parity',parity)
    np.savez_compressed(a.output/'raw_branches.npz',**raw)
    selected=[r for r in ranking if r['k']==8];envs=sorted({r['seed'] for r in selected});means=np.array([np.mean([r['success_gain'] for r in selected if r['seed']==s]) for s in envs]);rng=np.random.default_rng(20261129)
    ci=np.quantile(means[rng.integers(len(means),size=(20000,len(means)))].mean(axis=1),[.025,.975]).tolist() if len(means) else [None,None]
    intervals=[]
    for k in (1,2,4,8):
        subset=[r for r in ranking if r['k']==k]
        for metric in ('success_gain','score_gain'):
            values=np.array([np.mean([r[metric] for r in subset if r['seed']==s]) for s in envs])
            bounds=np.quantile(values[rng.integers(len(values),size=(20000,len(values)))].mean(axis=1),[.025,.975]).tolist() if len(values) else [None,None]
            intervals.append(dict(k=k,metric=metric,mean=float(values.mean()) if len(values) else None,ci_low=bounds[0],ci_high=bounds[1],bootstrap_unit='environment retaining decision states',environment_clusters=len(envs)))
    write('clustered_gain_intervals',intervals)
    summary=dict(status='PRIVILEGED_FULL_TAIL_DIAGNOSTIC',policy=a.policy,full_evaluation_episodes=0,branches=len(rows),decision_states=len(selected),environment_clusters=len(envs),k8_short_rank_full_success_gain=float(means.mean()) if len(means) else None,environment_cluster_ci95=ci,scorer_gate='JUSTIFIED_FOR_SEPARATE_HELDOUT_VALIDATION' if ci[0] is not None and ci[0]>0 else 'STOP_SHORT_PROXY_NOT_ESTABLISHED',limitations='Full-tail oracle is a diagnostic upper bound, not a deployable ranker. Failed short-proxy gate does not refute oracle potential. Flow candidates explicitly use Gaussian initialization; baseline zero initialization differs.',wall_seconds=time.perf_counter()-started)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
