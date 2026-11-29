"""Frozen low-dimensional Flow ODE adaptations; true action-network NFE."""
import argparse,json,sys
from pathlib import Path
import torch

def install(policy,solver,nfe):
    factor=1 if solver=='euler' else 2
    if nfe%factor: raise ValueError('Two-stage methods require even NFE')
    intervals=nfe//factor
    def sample(config,flow,encoder,act0,obs):
        x=torch.randn_like(act0) if config.sample_mode=='stochastic' else torch.zeros_like(act0)
        emb=encoder(obs,None); h=1./intervals
        for i in range(intervals):
            t=torch.full((len(x),),i/intervals,device=x.device)
            k1=flow.get_velocity(t,x,emb)
            if solver=='euler': x=x+h*k1
            elif solver=='midpoint': x=x+h*flow.get_velocity(t+h/2,x+h*k1/2,emb)
            elif solver=='heun': x=x+h*(k1+flow.get_velocity(t+h,x+h*k1,emb))/2
            else: raise ValueError(solver)
        return x
    policy.sampler=sample
    policy.config.num_steps=nfe
    return dict(solver=solver,actual_nfe=nfe,intervals=intervals,time_grid=[i/intervals for i in range(intervals+1)],initialization=policy.config.sample_mode,project_adaptation=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--solver',choices=['euler','midpoint','heun'],required=True)
    p.add_argument('--nfe',type=int,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed-start',type=int,default=28112800)
    p.add_argument('--media',action='store_true')
    p.add_argument('--upstream',type=Path,default=Path('third_party/mip_20261126'))
    a=p.parse_args()
    if a.media:
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from reproductions.acceleration_methods import evaluate_roster as r
    from reproductions.adapters.flow_family import load_family
    metadata={}
    def selected(args,device):
        policy=load_family(a.checkpoint,a.upstream,device,8,a.nfe)
        if policy.config.loss_type!='flow': raise ValueError('Only genuine Flow checkpoints supported')
        metadata.update(install(policy,a.solver,a.nfe))
        return policy,'phase2-flow-'+a.solver+'-'+str(a.nfe)
    r.selected_policy=selected
    sys.argv=[sys.argv[0],'--model','family','--nfe',str(a.nfe),'--chunk','8','--checkpoint',str(a.checkpoint),'--upstream',str(a.upstream),'--seed-start',str(a.seed_start),'--output',str(a.output)]
    if a.media:sys.argv.append('--media')
    r.main()
    (a.output/'ode_metadata.json').write_text(json.dumps(metadata,indent=2))
if __name__=='__main__':main()
