"""First-plan diagnostic only, no controller/scheduler changes or closed-loop claims."""
import argparse
import inspect
import json
from pathlib import Path
import numpy as np
import torch
from reproductions.phase2_optimization.evaluate import load
from reproductions.evaluation.pusht import make_env, observation, seed_inference


def stats(x):
    x=torch.as_tensor(x).detach().float().cpu()
    return dict(shape=list(x.shape),finite=bool(torch.isfinite(x).all()),min=float(x.min()),max=float(x.max()),mean=float(x.mean()),rms=float(x.square().mean().sqrt()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=28112800)
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=False)
    env=make_env();env.seed(a.seed)
    try: obs=observation(env.reset())
    finally:env.close()
    rows=[]
    for name,nfe in [('ddim',20),('dpmpp',4),('dpmpp',20)]:
        policy=load(a.checkpoint,torch.device('cuda'),name,nfe,8)
        policy.reset(10,42)
        per_step=[]
        scheduler=policy.dp.noise_scheduler
        original=scheduler.step
        def step(model_output,timestep,sample,**kwargs):
            output=original(model_output,timestep,sample,**kwargs)
            per_step.append(dict(timestep=int(timestep),model_output=stats(model_output),latent_before=stats(sample),latent_after=stats(output.prev_sample)))
            return output
        scheduler.step=step
        obs_batch=np.repeat(obs[None],10,axis=0)
        obs_tensor=torch.from_numpy(np.stack([obs_batch,obs_batch],axis=1)).to('cuda')
        seed_inference(42)
        with torch.no_grad():
            result=policy.dp.predict_action(dict(obs=obs_tensor,obs_mask=torch.ones_like(obs_tensor,dtype=torch.bool)))
        row=dict(scheduler=name,nfe=nfe,metadata=policy.execution,outputs={k:stats(v) for k,v in result.items()},steps=per_step)
        for key in ('action','action_pred'):
            if key in result:
                row[key+'_normalized']=stats(policy.dp.normalizer['action'].normalize(result[key]))
        rows.append(row)
        for method in ('step','convert_model_output','multistep_dpm_solver_second_order_update'):
            target=original if method=='step' else getattr(scheduler,method,None)
            if target is not None:
                (a.output/(name+'_'+str(nfe)+'_'+method+'.py')).write_text(inspect.getsource(target))
        del policy
        torch.cuda.empty_cache()
    (a.output/'diagnostic.json').write_text(json.dumps(rows,indent=2,default=lambda x:x.tolist()))
    print(json.dumps(rows,indent=2,default=lambda x:x.tolist()))

if __name__=='__main__':main()
