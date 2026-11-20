"""Use existing demonstrations; collect disjoint teacher rollouts if BlockPush demos absent."""
import contextlib,io,json,time
from pathlib import Path
import numpy as np
import torch
import hydra
from omegaconf import OmegaConf

@torch.no_grad()
def collect_block(p,cfg,out):
    file=out/'teacher_states.npz'
    if file.exists():
        z=np.load(file);return z['obs'],z['ends']
    rc=OmegaConf.create(OmegaConf.to_container(cfg.task.env_runner,resolve=True))
    rc.n_train=rc.n_train_vis=rc.n_test_vis=0;rc.n_test=50;rc.n_envs=25
    rc.test_start_seed=7300000;rc.n_action_steps=1
    runner=hydra.utils.instantiate(rc,output_dir=str(out));env=runner.env
    all_obs=[];ends=[];t0=time.perf_counter();torch.manual_seed(92700)
    try:
        for start in [0,25]:
            env.call_each('run_dill_function',args_list=[(x,) for x in runner.env_init_fn_dills[start:start+25]])
            obs=env.reset();done=np.zeros(25,dtype=bool);saved=[[] for _ in range(25)];tick=0;cache=None
            p.reset()
            while not np.all(done):
                if not rc.obs_eef_target:obs[...,8:10]=0
                for i in np.flatnonzero(~done):saved[i].append(obs[i,-1].copy())
                if tick%8==0:
                    od={'obs':torch.as_tensor(obs.astype(np.float32),device='cuda')}
                    with contextlib.redirect_stdout(io.StringIO()):cache=p.predict_action(od)['action'].detach()
                act=cache[:,tick%8:tick%8+1].cpu().numpy()
                obs,rew,done,info=env.step(act);tick+=1
            for seq in saved:
                all_obs.extend(seq);ends.append(len(all_obs))
            print('BLOCK_TEACHER_STATES',start+25,len(all_obs),flush=True)
    finally:env.close()
    raw=np.asarray(all_obs,dtype=np.float32);ends=np.asarray(ends)
    np.savez_compressed(file,obs=raw,ends=ends)
    (out/'state_collection.json').write_text(json.dumps({'source':'DP100 chunk8 rollout states, simulated only',
      'scene_seeds':[7300000,7300049],'seconds':time.perf_counter()-t0,'state_count':len(raw),
      'no_evaluation_states_used':True,'policy_weights_frozen':True},indent=2))
    return raw,ends

def training_observations(task,p,cfg,out):
    if task=='blockpush':
        raw,ends=collect_block(p,cfg,out)
        return raw,ends,np.arange(len(ends)),str(out/'state_collection.json')
    dc=OmegaConf.create(OmegaConf.to_container(cfg.task.dataset,resolve=True))
    if task=='pusht':dc.zarr_path='/mnt/d/CPS-runtime/datasets/pusht/pusht_cchi_v7_replay.zarr'
    else:dc.dataset_path=f'/mnt/d/CPS-runtime/datasets/multibench/{task}_ph_low_dim_abs.hdf5'
    ds=hydra.utils.instantiate(dc);rb=ds.replay_buffer
    raw=ds._sample_to_data(rb)['obs'] if task=='pusht' else rb['obs']
    return np.asarray(raw,dtype=np.float32),np.asarray(rb.episode_ends),np.flatnonzero(ds.train_mask),str(dc.get('dataset_path',dc.get('zarr_path')))
