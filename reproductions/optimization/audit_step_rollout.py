"""Compare transparent intermediate capture on/off, preserving frozen rollout."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from reproductions.optimization.step_policy import load_step
from reproductions.evaluation.pusht import make_env, TimedPolicy, seed_inference, batched_rollout


class AuditEnv:
    def __init__(self, env):
        self.env, self.states, self.actions, self.rewards, self.terminations = env, [], [], [], []
    def seed(self, seed):
        self.seed_value = seed
        return self.env.seed(seed)
    def reset(self):
        obs = self.env.reset()
        self.states.append(np.asarray(obs).copy())
        return obs
    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self.states.append(np.asarray(obs).copy())
        self.actions.append(np.asarray(action).copy())
        self.rewards.append(reward)
        self.terminations.append(done)
        return obs, reward, done, info
    def close(self):
        self.env.close()


def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ('teacher','student','upstream','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--steps',type=int,default=2,choices=(2,4))
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--seed',type=int,default=13000000)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    hashes=[]
    for capture in (False,True):
        policy=load_step(a.teacher,a.student,a.upstream,torch.device('cuda'),a.steps,2)
        records=[]
        original=policy.predict
        def predict(obs):
            if capture:
                records.append(dict(control_time=2*len(records), seeds=list(range(a.seed,a.seed+a.batch)),
                                    observation=np.asarray(obs).tolist()))
            result=original(obs)
            if capture:
                records[-1].update(executed_physical_actions=result.tolist(), counters=policy.get_stats(),
                                   plan_valid_control_range=[records[-1]['control_time'],records[-1]['control_time']+15])
            return result
        policy.predict=predict
        if capture:
            def hook(module, inputs, output):
                records[-1].update(normalized_action_history=inputs[0].detach().cpu().tolist(),
                                   normalized_observation_history=inputs[1].detach().cpu().tolist(),
                                   predictor_normalized_plan=output.detach().cpu().tolist())
            policy.policy.predictor.register_forward_hook(hook)
            add_noise=policy.dp.noise_scheduler.add_noise
            def noise(*args,**kwargs):
                result=add_noise(*args,**kwargs)
                records[-1]['noisy_joint_plan']=result.detach().cpu().tolist()
                return result
            policy.dp.noise_scheduler.add_noise=noise
            sample=policy.dp.predict_action
            def refined(*args,**kwargs):
                result=sample(*args,**kwargs)
                records[-1]['refined_physical_plan']=result['action_pred'].detach().cpu().tolist()
                return result
            policy.dp.predict_action=refined
        envs=[AuditEnv(make_env()) for _ in range(a.batch)]
        try:
            seed_inference(42)
            timed=TimedPolicy(policy,torch.device('cuda'))
            episodes,counts,seconds=batched_rollout(envs,timed,'pusht',a.seed,42)
            data={f'{i}_{k}':np.asarray(getattr(env,k)) for i,env in enumerate(envs)
                  for k in ('states','actions','rewards','terminations')}
            digest=hashlib.sha256()
            for k,v in sorted(data.items()):
                digest.update(k.encode());digest.update(v.tobytes())
            hashes.append(digest.hexdigest())
            name='capture_on' if capture else 'capture_off'
            np.savez_compressed(a.output/(name+'.npz'),**data)
            (a.output/(name+'.json')).write_text(json.dumps(dict(episodes=episodes,calls=timed.calls,
                          intermediate_decisions=records,trace_sha256=hashes[-1],wall_seconds=seconds)))
        finally:
            for env in envs: env.close()
    summary=dict(status='VERIFIED' if hashes[0]==hashes[1] else 'FAILED',exact_behavior_equal=hashes[0]==hashes[1],
                 hashes=hashes,batch=a.batch,seeds=list(range(a.seed,a.seed+a.batch)),steps=a.steps,
                 scope='intermediate capture parity; both modes retain minimal verification arrays',
                 timing_claim=False,reset='fresh policy and environments; inference RNG42 before rollout')
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))
    assert hashes[0]==hashes[1], 'Capture changed states/actions/rewards/termination'


if __name__=='__main__': main()
