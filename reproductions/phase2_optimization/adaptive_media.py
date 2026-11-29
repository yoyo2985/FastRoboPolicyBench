"""Matched statistics/video traces for AFDP; video replay is not new episodes."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from reproductions.adapters.fast_diffusion import load_fast_diffusion
from reproductions.phase2_optimization.adaptive import AdaptivePolicy
from reproductions.acceleration_methods.evaluate_mip import RecordedEnv
from reproductions.evaluation.pusht import make_env,evaluate,TimedPolicy

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed-start',type=int,default=28112800);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    selected={0};traces=[]
    for phase in ('statistics','media'):
        out=a.output/phase;out.mkdir();base=load_fast_diffusion(a.checkpoint,torch.device('cuda'),'pusht',20,8,rollout_batch=10);policy=AdaptivePolicy(base,'state',6,20,.06,'plan');envs=[]
        try:
            for i in range(10):
                writer=None
                if phase=='media' and i in selected:
                    import imageio.v2 as imageio
                    writer=imageio.get_writer(out/f'AFDP_seed{a.seed_start+i}_success{int(rows[i]['success'])}_NFE6to20_C2to8_control10fps.mp4',fps=10,codec='libx264')
                envs.append(RecordedEnv(make_env(),writer))
            args=SimpleNamespace(task='pusht',method='afdp_media',checkpoint=a.checkpoint,inference_seed=42,seed_start=a.seed_start,episodes=10,rollout_batch=10,batch10=False,output=out)
            evaluate(envs,TimedPolicy(policy,torch.device('cuda')),args,torch.device('cuda'))
            data={f'{i}_{k}':np.asarray(getattr(e,k)) for i,e in enumerate(envs) for k in ('states','actions','rewards','terminations')};np.savez_compressed(out/'trajectories.npz',**data);traces.append(data)
            if phase=='statistics':
                rows=json.loads((out/'episodes.json').read_text());selected={next((i for i,r in enumerate(rows) if r['success']),0),next((i for i,r in enumerate(rows) if not r['success']),0)}
        finally:
            for e in envs:e.close()
    audit={k:dict(exact=bool(np.array_equal(traces[0][k],traces[1][k])),accepted=bool(np.allclose(traces[0][k],traces[1][k],rtol=0,atol=1e-12)) if 'rewards' in k else bool(np.array_equal(traces[0][k],traces[1][k]))) for k in traces[0]}
    (a.output/'media_parity.json').write_text(json.dumps(dict(status='VERIFIED' if all(x['accepted'] for x in audit.values()) else 'FAILED',checks=audit,media_replay_counts_as_new_episodes=False,playback='10fps control time, not inference wall time'),indent=2))

if __name__=='__main__':main()
