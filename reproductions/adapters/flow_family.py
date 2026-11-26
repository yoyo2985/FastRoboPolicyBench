"""Author MIP/Flow/PSD/MF cores under one explicitly matched state protocol."""
from pathlib import Path
import numpy as np
import torch
from reproductions.adapters.mip_policy import build, MIPPolicy, MIP_COMMIT


def components(root,method,device,total_steps=10000,nfe=None):
    flow,encoder,config,_,_=build(root,device)
    from mip.losses import get_loss_fn
    from mip.samplers import get_sampler
    from mip.interpolant import Interpolant
    config.loss_type=method;config.seed=42;config.gradient_steps=total_steps
    config.warmup_ratio=.2;config.rampup_ratio=.5
    config.num_steps=nfe if nfe is not None else (10 if method=='flow' else (2 if method=='mip' else 1))
    if method=='mip' and config.num_steps!=2:
        raise ValueError('MIP sampler always makes two forwards')
    return flow,encoder,config,get_loss_fn(method),get_sampler(method),Interpolant('linear')


class FamilyPolicy(MIPPolicy):
    @torch.no_grad()
    def predict(self,obs):
        obs=np.asarray(obs,dtype=np.float32)
        if obs.shape!=(self.batch_size,20) or not np.isfinite(obs).all():
            raise ValueError('Expected finite Bx20 input')
        if not self.history:self.observe(obs)
        if not np.array_equal(self.history[-1],obs):
            raise ValueError('observe callback must provide every executed control state')
        frames=np.stack([self.history[0],self.history[-1]],axis=1)
        inputs=torch.from_numpy(frames).to(self.device)*self.norm['obs.scale']+self.norm['obs.offset']
        before=self.nfe
        plan=self.sampler(self.config,self.flow,self.encoder,
                          torch.zeros(self.batch_size,16,2,device=self.device),inputs)
        expected=2 if self.config.loss_type=='mip' else self.config.num_steps
        if self.nfe-before!=expected:raise RuntimeError('Actual action-network call count mismatch')
        physical=(plan-self.norm['action.offset'])/self.norm['action.scale']
        if not torch.isfinite(physical).all():raise ValueError('Invalid action plan')
        self.last_plan=physical.cpu().numpy();self.decisions+=1
        return self.last_plan[:,1:1+self.chunk].copy()


def load_family(path,upstream,device,chunk=8,nfe=None):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    manifest=saved['manifest']
    if manifest['mip_commit']!=MIP_COMMIT:raise ValueError('Unreviewed author commit')
    flow,encoder,config,_,sampler,_=components(upstream,manifest['method'],device,
                                             manifest['total_schedule_updates'],nfe)
    flow.load_state_dict(saved['ema_flow'],strict=True);encoder.load_state_dict(saved['ema_encoder'],strict=True)
    norm={k:v.to(device) for k,v in saved['normalizer'].items()}
    return FamilyPolicy(flow,encoder,config,sampler,norm,device,chunk)
