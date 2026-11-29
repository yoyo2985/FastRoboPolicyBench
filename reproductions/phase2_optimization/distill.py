"""Project clipped DDIM endpoint progressive distillation (not official reproduction)."""
import argparse,json,copy,time,hashlib
from pathlib import Path
import numpy as np
import torch
from reproductions.adapters.baselines import load_baseline
from reproductions.adapters.fast_diffusion import configure_ddim
from reproductions.datasets.episodes import load_pusht,episode_split
from reproductions.datasets.policy_windows import PolicyWindows

def transition(x,eps,at,ap,clip=True):
    x0=(x-(1-at).sqrt()*eps)/at.sqrt()
    if clip:x0=x0.clamp(-1,1)
    return ap.sqrt()*x0+(1-ap).sqrt()*eps

def main():
    p=argparse.ArgumentParser()
    for k in ('checkpoint','archive','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--teacher-student',type=Path)
    p.add_argument('--updates',type=int,default=1000);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--batch',type=int,default=16);p.add_argument('--max-seconds',type=float,default=1800)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed)
    teacher=load_baseline(a.checkpoint,torch.device('cpu'),'pusht','dp').dp
    configure_ddim(teacher,'pusht',20,8);teacher.to('cuda').eval().requires_grad_(False)
    if a.teacher_student:
        previous=torch.load(a.teacher_student,map_location='cpu',weights_only=False)
        teacher.model.load_state_dict(previous['student'],strict=True)
    student=copy.deepcopy(teacher.model).train().requires_grad_(True)
    opt=torch.optim.AdamW(student.parameters(),lr=1e-5)
    train,valid=episode_split(load_pusht(a.archive),42,.1);ds=PolicyWindows(train)
    rng=np.random.default_rng(a.seed);captured={}
    def capture(data,mask,local_cond=None,global_cond=None,**kwargs):
        captured.update(data=data,mask=mask,local=local_cond,glob=global_cond)
        return data
    teacher.conditional_sample=capture
    ts=previous['manifest']['student_grid'] if a.teacher_student else teacher.noise_scheduler.timesteps.tolist()
    if len(ts)%2:raise ValueError('Teacher grid must have even interval count')
    alpha=teacher.noise_scheduler.alphas_cumprod.to('cuda')
    manifest=dict(method='project_progressive_ddim_'+str(len(ts))+'_to_'+str(len(ts)//2),teacher_grid=ts,student_grid=ts[::2],seed=a.seed,training_episode_ids=[e.episode_id for e in train],steps_requested=a.updates,objective='clipped_endpoint_mse_no_unrealizable_epsilon_label',clipping='teacher x0 clipped; student inferred x0 clipped during deployment',official_reproduction=False)
    manifest['teacher_student_sha256']=hashlib.sha256(a.teacher_student.read_bytes()).hexdigest() if a.teacher_student else None
    manifest.update(teacher_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),archive_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    from reproductions.phase2_optimization.archive_source import archive_sources
    manifest['source_snapshot']=archive_sources(a.output,[Path(__file__),Path('reproductions/phase2_optimization/archive_source.py'),Path('reproductions/adapters/baselines.py'),Path('reproductions/adapters/fast_diffusion.py'),Path('reproductions/datasets/policy_windows.py'),Path('reproductions/datasets/step_windows.py'),Path('reproductions/datasets/episodes.py')])
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    def objective(dataset,ids,k):
        samples=[dataset[i] for i in ids]
        obs=torch.from_numpy(np.stack([r['obs'] for r in samples])).float().cuda()
        with torch.no_grad():teacher.predict_action(dict(obs=obs,obs_mask=torch.ones_like(obs,dtype=torch.bool)))
        d,m=captured['data'],captured['mask']
        actions=torch.from_numpy(np.stack([r['action'] for r in samples])).float().cuda()
        clean=teacher.normalizer['action'].normalize(actions)
        if d.shape[-1]>teacher.action_dim:
            future=[]
            for index in ids:
                episode_id,time_index=dataset.index[index];episode=dataset.episodes[episode_id]
                positions=np.clip(np.arange(time_index-1,time_index+15),0,len(episode.obs)-1)
                future.append(episode.obs[positions])
            normalized_obs=teacher.normalizer['obs'].normalize(torch.from_numpy(np.stack(future)).float().cuda())
            clean=torch.cat([clean,normalized_obs],dim=-1)
        t=ts[k];u=ts[k+1];v=ts[k+2] if k+2<len(ts) else -1
        at,au,av=alpha[t],alpha[u],alpha[v] if v>=0 else torch.ones((),device='cuda')
        x=at.sqrt()*clean+(1-at).sqrt()*torch.randn_like(clean);x[m]=d[m]
        kwargs=dict(local_cond=captured['local'],global_cond=captured['glob'])
        with torch.no_grad():
            e1=teacher.model(x,t,**kwargs);mid=transition(x,e1,at,au);mid[m]=d[m]
            e2=teacher.model(mid,u,**kwargs);end=transition(mid,e2,au,av)
        prediction=student(x,t,**kwargs)
        student_end=transition(x,prediction,at,av)
        loss=(student_end-end).square()[~m].mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite clipped endpoint loss')
        return loss
    validation=PolicyWindows(valid)
    begin=time.perf_counter();best=float('inf');completed=0
    for step in range(a.updates):
        if time.perf_counter()-begin>a.max_seconds:break
        loss=objective(ds,rng.integers(len(ds),size=a.batch),int(rng.integers(len(ts)//2))*2)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(student.parameters(),1);opt.step();completed=step+1
        row=dict(step=completed,loss=float(loss),elapsed=time.perf_counter()-begin)
        with (a.output/'train.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        payload=dict(student=student.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=rng.bit_generator.state,step=completed,manifest=manifest)
        if completed%100==0 or completed==a.updates:
            student.eval()
            with torch.random.fork_rng(devices=[0]),torch.no_grad():
                torch.manual_seed(20261128)
                errors=[float(objective(validation,list(range(min(a.batch,len(validation)))),k)) for k in range(0,len(ts),2)]
            student.train();value=float(np.mean(errors))
            with (a.output/'validation.jsonl').open('a') as f:f.write(json.dumps(dict(step=completed,heldout_teacher_endpoint_mse=value))+'\n')
            if value<best:best=value;torch.save(payload,a.output/'best.pt')
            torch.save(payload,a.output/'last.pt')
    if completed:torch.save(payload,a.output/'last.pt')
    (a.output/'completion.json').write_text(json.dumps(dict(actual_updates=completed,seconds=time.perf_counter()-begin,status='TRAINED_NOT_CLOSED_LOOP_VALIDATED',objective='clipped teacher two-step endpoint matched by clipped student one-step endpoint')))
if __name__=='__main__':main()
