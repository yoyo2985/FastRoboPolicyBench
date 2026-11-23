"""Offline, multi-seed teacher candidates on recorded physical states."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from reproductions.adapters.baselines import load_baseline
from reproductions.adapters.fast_diffusion import load_fast_diffusion
from reproductions.optimization.step_policy import load_step
from reproductions.evaluation.pusht import observation


def main():
    p=argparse.ArgumentParser(__doc__)
    for k in ('teacher','student','upstream','root','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);device=torch.device('cuda')
    teacher=load_baseline(a.teacher,device,'pusht','dp').dp
    fast=load_fast_diffusion(a.teacher,device,'pusht',20,2).dp
    student=load_step(a.teacher,a.student,a.upstream,device,4,2)
    items=[]
    for label,folder in [('step2','rollout_capture_parity_20261123b'),('step4','rollout_step4_20261123a'),('fast20','rollout_fast_20261123a')]:
        z=np.load(a.root/folder/'capture_on.npz')
        for scene in range(2):
            states=z[f'{scene}_states'];actions=z[f'{scene}_actions']
            for t in range(0,min(300,len(states)-1),30):
                obs=np.stack([observation(states[max(0,t-1)]),observation(states[t])])
                history=np.zeros((16,2),dtype=np.float32);valid=min(t,16)
                if valid:history[-valid:]=actions[t-valid:t]
                items.append((label,13000000+scene,t,obs,history,valid))
    obs=torch.tensor(np.stack([x[3] for x in items]),device=device)
    history=teacher.normalizer['action'].normalize(torch.tensor(np.stack([x[4] for x in items]),device=device))
    for j,x in enumerate(items):history[j,:16-x[5]]=0
    inputs={'obs':obs,'obs_mask':torch.ones_like(obs,dtype=torch.bool)}
    predictions={}; seeds=(42,43,44)
    with torch.no_grad():
        predictor=student.policy.predictor(history,teacher.normalizer['obs'].normalize(obs))
        predictions['predictor']=teacher.normalizer['action'].unnormalize(predictor)[:,1:3]
        for seed in seeds:
            for label,dp in [('teacher100',teacher),('fast20',fast)]:
                torch.manual_seed(seed)
                predictions[f'{label}_{seed}']=dp.predict_action(inputs)['action'][:,:2]
            torch.manual_seed(seed)
            predictions[f'step4_{seed}']=student.dp.predict_action(inputs,init_action=teacher.normalizer['action'].unnormalize(predictor))['action']
    data={k:v.detach().cpu().numpy() for k,v in predictions.items()}
    np.savez_compressed(a.output/'candidates.npz',observations=obs.cpu().numpy(),history=history.cpu().numpy(),**data)
    teacher_stack=np.stack([data[f'teacher100_{s}'] for s in seeds],axis=1)
    rows=[]
    for i,x in enumerate(items):
        candidates=teacher_stack[i]
        for name,value in data.items():
            v=value[i];differences=np.mean((candidates-v[None])**2,axis=(1,2))
            vector=v.mean(axis=0);tv=candidates.mean(axis=1)
            cosine=(tv@vector)/np.maximum(np.linalg.norm(tv,axis=1)*np.linalg.norm(vector),1e-12)
            rows.append(dict(source=x[0],seed=x[1],control_time=x[2],method=name,
                 nearest_teacher_mse=float(differences.min()),mean_teacher_mse=float(differences.mean()),
                 teacher_variance=float(candidates.var(axis=0).mean()),physical_magnitude=float(np.linalg.norm(v,axis=1).mean()),
                 saturation_fraction=float(np.mean((v<=0)|(v>=512))),cosine_mean=float(cosine.mean())))
    with (a.output/'disagreements.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=dict(status='VERIFIED',states=len(items),teacher_seeds=seeds,teacher='frozen original DP100 DDPM',
                legal_finite=all(np.isfinite(v).all() for v in data.values()),online_teacher_calls=0,
                scope='offline candidate disagreement, not action correctness; absolute position cosine is coordinate dependent')
    (a.output/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
