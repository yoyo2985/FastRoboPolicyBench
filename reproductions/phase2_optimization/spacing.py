"""Arbitrary-grid deterministic DDIM, adapted from diffusers v0.11.1 Apache-2.0.
Source: https://github.com/huggingface/diffusers/blob/v0.11.1/src/diffusers/schedulers/scheduling_ddim.py
Only epsilon, eta=0 and uncorrected epsilon after x0 clipping are supported.
"""
import numpy as np
import torch
from types import MethodType, SimpleNamespace


def schedule(alphas, n, kind='uniform', endpoint='legacy'):
    total=len(alphas)
    top=(n-1)*(total//n) if endpoint=='legacy' else total-1
    u=np.linspace(0,1,n)
    if kind=='uniform': z=u
    elif kind in ('quadratic','low'): z=u*u
    elif kind=='high': z=1-(1-u)**2
    elif kind=='cosine': z=(1-np.cos(np.pi*u))/2
    elif kind=='logsnr':
        a=np.asarray(alphas)[:top+1]; l=np.log(a/(1-a))
        z=np.interp(np.linspace(l[0],l[-1],n)[::-1],l[::-1],np.arange(top+1)[::-1])[::-1]/top
    else: raise ValueError(kind)
    indices=np.rint(z*top).astype(int)
    # Constrained rounding preserves NFE and endpoints, explicitly recorded.
    for i in range(1,n): indices[i]=max(indices[i],indices[i-1]+1)
    indices[-1]=top
    for i in range(n-2,-1,-1): indices[i]=min(indices[i],indices[i+1]-1)
    if indices[0]<0 or indices[-1]>top: raise ValueError('Grid bounds exceeded')
    ts=indices[::-1].tolist()
    if ts[-1]!=0 or ts[0]!=top or any(a<=b for a,b in zip(ts,ts[1:])): raise ValueError(ts)
    return ts


def install(scheduler, n, kind='uniform', endpoint='legacy'):
    if scheduler.config.prediction_type!='epsilon': raise ValueError('epsilon required')
    ts=schedule(scheduler.alphas_cumprod.cpu().numpy(),n,kind,endpoint)
    previous=dict(zip(ts,ts[1:]+[-1]))
    def set_timesteps(self, count, device=None):
        if count!=n: raise ValueError('Frozen grid budget changed')
        self.num_inference_steps=n
        self.timesteps=torch.tensor(ts,dtype=torch.long,device=device)
    def step(self, model_output, timestep, sample, eta=0., use_clipped_model_output=False, generator=None, return_dict=True, **kwargs):
        if eta!=0 or use_clipped_model_output or kwargs: raise ValueError('Unsupported DDIM variant')
        t=int(timestep); p=previous[t]
        at=self.alphas_cumprod[t]; ap=self.alphas_cumprod[p] if p>=0 else self.final_alpha_cumprod
        beta=1-at
        x0=(sample-beta**.5*model_output)/at**.5
        if self.config.clip_sample: x0=x0.clamp(-1,1)
        # Same arithmetic ordering as installed official eta=0 implementation.
        std=0.0*self._get_variance(t,p)**.5
        direction=(1-ap-std**2)**.5*model_output
        value=ap**.5*x0+direction
        return SimpleNamespace(prev_sample=value,pred_original_sample=x0) if return_dict else (value,)
    scheduler.set_timesteps=MethodType(set_timesteps,scheduler)
    scheduler.step=MethodType(step,scheduler)
    scheduler.set_timesteps(n)
    return dict(spacing=kind,endpoint=endpoint,timesteps=ts,previous_timesteps=[previous[t] for t in ts],eta=0,source='diffusers v0.11.1 deterministic epsilon DDIM project arbitrary-grid adaptation')
