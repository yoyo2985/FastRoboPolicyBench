"""Frozen-checkpoint stage and EMA diagnostics; no optimizer or training."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from reproductions.adapters.mip_policy import build, sha256
from reproductions.datasets.episodes import load_pusht, episode_split
from reproductions.datasets.step_windows import StepWindows


def window_error(pred, target, mask, start=0, end=16):
    err=(pred[:,start:end]-target[:,start:end]).square().mean(-1)
    valid=mask[:,start:end]
    return (err*valid).sum(-1)/valid.sum(-1).clamp_min(1)


def main():
    p=argparse.ArgumentParser(__doc__)
    for key in ('upstream','checkpoint','archive','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--device',default='cuda')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(42);start=time.perf_counter()
    expected='0d437ea26866296446625c49178d69d4e73ecdd257b0b2f1350e7603078ec940'
    if sha256(a.checkpoint)!=expected:
        raise ValueError('Only the frozen 3000-step best receipt is audited')
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if sha256(a.archive)!=saved['manifest']['archive_sha256']:
        raise ValueError('Dataset receipt mismatch')
    episodes=load_pusht(a.archive);_,valid=episode_split(episodes,42,.1)
    assert [e.episode_id for e in valid]==saved['manifest']['validation_episodes']
    dataset=StepWindows(valid,horizon=16,n_obs_steps=2,history=1)
    norm={k:v.to(a.device) for k,v in saved['normalizer'].items()}
    flow,encoder,config,_,_=build(a.upstream,a.device)
    rows=[]
    for weights in ('ema','raw'):
        flow.load_state_dict(saved['ema_flow' if weights=='ema' else 'flow'],strict=True)
        encoder.load_state_dict(saved['ema_encoder' if weights=='ema' else 'encoder'],strict=True)
        flow.eval();encoder.eval()
        generator=torch.Generator(device=a.device).manual_seed(42)
        with torch.no_grad():
            for base in range(0,len(dataset),128):
                samples=[dataset[i] for i in range(base,min(base+128,len(dataset)))]
                obs=torch.from_numpy(np.stack([s['obs'] for s in samples])).float().to(a.device)
                target=torch.from_numpy(np.stack([s['action'] for s in samples])).float().to(a.device)
                mask=torch.from_numpy(np.stack([s['target_valid'] for s in samples])).to(a.device)
                obs=obs*norm['obs.scale']+norm['obs.offset']
                target=target*norm['action.scale']+norm['action.offset']
                emb=encoder(obs,None)
                zero=torch.zeros(len(samples),device=a.device)
                t=torch.full_like(zero,config.t_two_step)
                first=flow.get_velocity(zero,torch.zeros_like(target),emb)
                refined=flow.get_velocity(t,first,emb)
                noise=torch.randn(target.shape,device=a.device,generator=generator)
                oracle_input=target+(1-config.t_two_step)*noise
                oracle=flow.get_velocity(t,oracle_input,emb)
                quantities={}
                for label,pred in [('first',first),('refined',refined),('oracle_diagnostic_only',oracle)]:
                    quantities[label+'_full_mse']=window_error(pred,target,mask).cpu().numpy()
                    quantities[label+'_prefix_mse']=window_error(pred,target,mask,1,3).cpu().numpy()
                    physical=(pred-target)/norm['action.scale']
                    quantities[label+'_prefix_physical_mse']=window_error(
                        physical,torch.zeros_like(physical),mask,1,3).cpu().numpy()
                quantities['refinement_prefix_change_mse']=window_error(refined,first,mask,1,3).cpu().numpy()
                for i,sample in enumerate(samples):
                    episode=dataset.episodes[dataset.index[base+i][0]]
                    t_control=int(sample['control_time'])
                    rows.append(dict(weights=weights,episode_id=sample['episode_id'],control_time=t_control,
                                     official_window=t_control<=len(episode.obs)-8,
                                     **{k:float(v[i]) for k,v in quantities.items()}))
    with (a.output/'per_window.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    aggregates=[]
    for weights in ('ema','raw'):
        for region in ('all','official_window','extra_terminal'):
            group=[r for r in rows if r['weights']==weights and
                   (region=='all' or r['official_window']==(region=='official_window'))]
            aggregates.append(dict(weights=weights,region=region,windows=len(group),
                **{k:float(np.mean([r[k] for r in group])) for k in quantities},
                refinement_prefix_win_fraction=float(np.mean([r['refined_prefix_mse']<r['first_prefix_mse'] for r in group]))))
    output=dict(status='VERIFIED',scope='expert validation states only; oracle is offline diagnostic not deployable',
                checkpoint_sha256=expected,step=saved['step'],device=a.device,torch=str(torch.__version__),
                source_sha256=sha256(__file__),results=aggregates,seconds=time.perf_counter()-start,
                interpretation='Per-window normalized MSE mean; not the position-weighted training validation metric. No closed-loop quality claim.')
    (a.output/'summary.json').write_text(json.dumps(output,indent=2));print(json.dumps(output,indent=2))


if __name__=='__main__':main()
