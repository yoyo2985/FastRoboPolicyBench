"""Observation-only budget and two-step cache controller (project adaptation)."""
import numpy as np
import torch
from types import MethodType


def install_early_exit(dp, minimum=6, threshold=.03, consecutive=2):
    """DDIM clean-x0 convergence; shared batch stops only when all prefixes stable."""
    @torch.no_grad()
    def sample(self,condition_data,condition_mask,local_cond=None,global_cond=None,generator=None,past_acs=None,**kwargs):
        if past_acs is not None:raise ValueError('Fresh early-exit sampler only')
        scheduler=self.noise_scheduler;scheduler.set_timesteps(self.num_inference_steps)
        x=torch.randn(condition_data.shape,device=condition_data.device,dtype=condition_data.dtype,generator=generator)
        previous=None;stable=0;self.early_exit_nfe=0;self.early_exit_triggered=False
        start=self.n_obs_steps-int(self.oa_step_convention)
        for t in scheduler.timesteps:
            x[condition_mask]=condition_data[condition_mask]
            eps=self.model(x,t,local_cond=local_cond,global_cond=global_cond)
            output=scheduler.step(eps,t,x,eta=0.,use_clipped_model_output=False)
            clean=output.pred_original_sample
            prefix=clean[:,start:start+self.n_action_steps,:self.action_dim]
            self.early_exit_nfe+=1
            if previous is not None:
                ratio=torch.linalg.vector_norm((prefix-previous).flatten(1),dim=1)/(torch.linalg.vector_norm(previous.flatten(1),dim=1)+1e-6)
                stable=stable+1 if bool((ratio<threshold).all()) else 0
            if self.early_exit_nfe>=minimum and stable>=consecutive:
                x=clean;self.early_exit_triggered=True;break
            previous=prefix.clone();x=output.prev_sample
        x[condition_mask]=condition_data[condition_mask]
        return x
    dp.conditional_sample=MethodType(sample,dp)


class AdaptivePolicy:
    def __init__(self, base, mode='fixed', low=6, high=20, threshold=.03, chunk_mode='fixed'):
        self.base=base; self.mode=mode; self.low=low; self.high=high
        self.threshold=threshold; self.chunk_mode=chunk_mode; self.logs=[]
        self.execution=base.execution
        if mode=='earlyexit':install_early_exit(base.dp,low,threshold)
        self.newplan=None
        if hasattr(base,'policy') and hasattr(base.policy,'predict_action'):
            original_predict=base.policy.predict_action
            def capture_plan(inputs):
                output=original_predict(inputs)
                start=base.dp.n_obs_steps-int(base.dp.oa_step_convention)
                self.newplan=output['action_pred'][:,start:,:base.dp.action_dim].detach().cpu().numpy().copy()
                return output
            base.policy.predict_action=capture_plan
    def reset(self,batch_size,seed):
        self.base.reset(batch_size,seed); self.previous=None; self.cache=None; self.newplan=None
    def observe(self,obs): self.base.observe(obs)
    def get_stats(self): return self.base.get_stats()
    def predict(self,obs):
        single=obs.ndim==1; state=np.atleast_2d(obs)
        change=0. if self.previous is None else float(np.max(np.linalg.norm(state-self.previous,axis=-1))/512.)
        self.previous=state.copy()
        reuse=self.chunk_mode=='interrupt' and self.cache is not None and self.cache.shape[1]>0 and change<self.threshold
        if reuse:
            result=self.cache[:,:2]; self.cache=self.cache[:,2:]
            self.logs.append(dict(reused=True,state_change=change,nfe=0,chunk=result.shape[1])); return result[0] if single else result
        budget=self.high if change>self.threshold else self.low
        if self.mode in ('fixed','earlyexit'):budget=self.high
        self.base.dp.num_inference_steps=budget
        result=self.base.predict(state)
        if self.mode=='earlyexit':budget=self.base.dp.early_exit_nfe
        if self.mode=='disagreement' and self.cache is not None and self.cache.shape[1]:
            prefix=min(2,result.shape[1],self.cache.shape[1])
            disagreement=float(np.max(np.abs(result[:,:prefix]-self.cache[:,:prefix]))/512.)
            if disagreement>self.threshold and budget!=self.high:
                self.base.dp.num_inference_steps=self.high
                result=self.base.predict(state); budget+=self.high
        length=result.shape[1]
        if self.chunk_mode=='state':length=2 if change>self.threshold else length
        if self.chunk_mode=='plan':
            variation=float(np.max(np.linalg.norm(np.diff(result,axis=1),axis=-1))/512.)
            length=2 if variation>self.threshold else length
        if self.chunk_mode=='interrupt':length=2
        # newplan begins at the current control instant; discard exactly the
        # actions this invocation returns, rather than an unconditional two.
        fullplan=self.newplan if self.newplan is not None else result
        self.cache=fullplan[:,length:].copy()
        result=result[:,:length]
        self.logs.append(dict(reused=False,state_change=change,nfe=budget,chunk=length))
        return result[0] if single else result
