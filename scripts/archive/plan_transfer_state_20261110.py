"""Square state: DP100-supervised bounded recurrent plan updates and full-rollout timing."""
import argparse,contextlib,csv,gc,hashlib,io,json,os,random,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import evaluate_paper_alignment as base
sys.path.insert(0,str(base.OFFICIAL))
import hydra
from omegaconf import OmegaConf
from cached_action_corrector_20261106 import affine_from
from dp_rollout_execution import verify_and_remove_profiler
from cuda_graph_execution import verify_and_install_graph
OmegaConf.register_new_resolver('eval',eval,replace=True)
torch.set_num_threads(4)
early=argparse.ArgumentParser(add_help=False)
early.add_argument('--task',required=True)
TASK=early.parse_known_args()[0].task
ROOT=Path('/mnt/d/CPS-runtime/runs/plan_transfer_20261110')/TASK
FROZEN=Path('/mnt/d/CPS-runtime/exports/RTI-DP_Reproduction_20261029_124703/02_RAW_RESULTS')
META=json.loads((FROZEN/f'{TASK}_state_dp_train0/metadata.json').read_text())
DATA=f'/mnt/d/CPS-runtime/datasets/multibench/{TASK}_ph_low_dim_abs.hdf5'
H,DA,DO=META['policy']['horizon']-1,META['policy']['action_dim'],META['policy']['obs_dim']
GRIP=list(range(9,DA,10)) if TASK not in ['pusht','blockpush'] else []
CONT=[i for i in range(DA) if i not in GRIP]
from plan_transfer_data_20261110 import training_observations
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2))
def model_new():
    m=nn.Sequential(nn.Linear(3*DO+H*DA+1,512),nn.SiLU(),nn.Linear(512,512),nn.SiLU(),nn.Linear(512,256),nn.SiLU(),nn.Linear(256,H*DA))
    nn.init.zeros_(m[-1].weight);nn.init.zeros_(m[-1].bias);return m
def shift(plan,n=1):return torch.cat([plan[:,n:],plan[:,-1:].expand(-1,n,-1)],1)
def features(obs,prev,plan,age,affine):
    now=obs*affine['obs_scale']+affine['obs_offset']
    delta=(obs[:,-1]-prev[:,-1])*affine['obs_scale']
    if isinstance(age,int):age=torch.full((len(obs),1),age/8.,device=obs.device)
    else:age=age.reshape(-1,1).float()/8.
    return torch.cat([now.flatten(1),plan.flatten(1),delta,age],1)
def plan_from(p,result):return p.normalizer['action'].normalize(result['action_pred'][:,1:]).detach()
def load(index,method='dp',out=None,batch=10):
    manifest=json.loads((base.ROOT/'records/paper_alignment/manifest.json').read_text())
    job=next(j for j in manifest['jobs'] if j['id']==f'{TASK}_state_{method}_train{index}')
    source=next(s for s in manifest['sources'] if s['id']==job['source_id'])
    with contextlib.redirect_stdout(io.StringIO()):p,cfg,_,_=base.build_policy(job,source)
    p=p.cuda().eval().requires_grad_(False)
    assert p.action_dim==DA and p.obs_dim==DO and p.horizon==H+1 and p.oa_step_convention
    if out:
        probe=FROZEN/f'{TASK}_state_dp_train{index}/first_observation.npz'
        if not probe.exists():
            candidates=sorted(Path('/mnt/d/CPS-runtime/runs/course_state_success_20261106_v2').glob(f'{TASK}_state_dp_train{index}_seed*/first_observation.npz'))
            assert candidates, f'No recorded state probe for {TASK}'
            probe=candidates[0]
        dump(out/'probe_source.json',{'path':str(probe),'purpose':'graph and profiler parity only; not evaluation initial conditions'})
        with np.load(probe) as f:
            obs={k:torch.from_numpy(f[k]).cuda().repeat(batch,1,1) for k in f.files}
        with torch.no_grad(),contextlib.redirect_stdout(io.StringIO()):
            if method=='dp':dump(out/'profiler_parity.json',verify_and_remove_profiler(p,obs))
            dump(out/'graph_parity.json',verify_and_install_graph(p,obs,method!='dp'))
    return p,cfg,source
def query(p,obs,seed):
    with torch.random.fork_rng(devices=[p.device]),contextlib.redirect_stdout(io.StringIO()):
        torch.manual_seed(seed);return p.predict_action({'obs':obs})

class Student:
    def __init__(self,p,payload,refresh=8,chunk=2,gain=.25,limit=.05):
        self.dp=p;self.model=p.model;self.net=model_new().to(p.device).eval()
        self.net.load_state_dict(payload['state_dict'])
        self.mean=payload['mean'].to(p.device);self.scale=payload['scale'].to(p.device)
        self.affine={k:v.to(p.device) for k,v in payload['affine'].items()}
        self.refresh=refresh;self.chunk=chunk;self.gain=gain;self.limit=limit
        assert refresh%chunk==0 and chunk<=8
        self.reset()
    @property
    def device(self):return self.dp.device
    @property
    def dtype(self):return self.dp.dtype
    def reset(self):
        self.dp.reset();self.age=self.refresh;self.plan=None;self.raw_plan=None;self.prev=None
        self.diagnostics=[];self.last_features=None;self.last_shifted=None
    def predict_action(self,obs_dict):
        obs=obs_dict['obs'];self.last_features=self.last_shifted=None
        if self.age>=self.refresh:
            result=self.dp.predict_action(obs_dict)
            self.raw_plan=result['action_pred'][:,1:].detach().clone()
            self.plan=plan_from(self.dp,result);self.age=0
        else:
            old=shift(self.plan,self.chunk)
            x=features(obs,self.prev,old,self.age,self.affine)
            delta=self.net((x-self.mean)/self.scale).reshape(-1,H,DA)
            # Keep teacher's discrete gripper schedule; learn bounded continuous pose updates.
            delta=delta.clamp(-self.limit,self.limit)*self.gain
            if GRIP:delta[...,GRIP]=0
            self.raw_plan=shift(self.raw_plan,self.chunk)+delta/self.affine['action_scale']
            self.plan=self.dp.normalizer['action'].normalize(self.raw_plan)
            self.last_features=x.detach();self.last_shifted=old.detach()
            self.diagnostics.append(float(delta[...,CONT].abs().mean()))
        self.prev=obs.detach().clone();self.age+=self.chunk
        return {'action':self.raw_plan[:,:self.chunk]}

@torch.no_grad()
def prepare(a):
    out=ROOT/f'train{a.index}';out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(20261109+a.index)
    p,cfg,source=load(a.index,'dp',out/'teacher',64)
    raw,ends,episodes,provenance=training_observations(TASK,p,cfg,out)
    ob=torch.as_tensor(raw,dtype=torch.float32,device='cuda')
    starts=np.r_[0,ends[:-1]]
    rng=np.random.default_rng(20261109+a.index)
    order=rng.permutation(episodes);valid=order[:max(10,len(order)//5)];trainids=order[len(valid):]
    # Spread roughly 8,000 teacher pairs over all allowed demonstrations.
    pairs=[(int(e),t,int(rng.choice([1,2,4]))) for e in episodes for t in range(int(starts[e])+4,int(ends[e]),5)]
    if len(pairs)>8000:pairs=[pairs[i] for i in sorted(rng.choice(len(pairs),8000,replace=False))]
    aff=affine_from(p);xs=[];ys=[];olds=[];ids=[];t0=time.perf_counter()
    for offset in range(0,len(pairs),64):
        batch=pairs[offset:offset+64];n=len(batch);batch+=batch[-1:]*(64-n)
        ep=np.array([e for e,t,k in batch]);tt=np.array([t for e,t,k in batch]);kk=np.array([k for e,t,k in batch])
        prev=ob[np.stack([np.maximum(tt-kk-1,starts[ep]),tt-kk],1)]
        cur=ob[np.stack([tt-1,tt],1)]
        seed=20261109+offset+a.index*100000
        old0=plan_from(p,query(p,prev,seed))
        ii=torch.as_tensor(kk[:,None]+np.arange(H)[None],device='cuda').clamp(max=H-1)
        old=old0.gather(1,ii[...,None].expand(-1,-1,DA))
        target=plan_from(p,query(p,cur,seed));age=torch.randint(1,8,(64,),device='cuda')
        xs.append(features(cur,prev,old,age,aff)[:n].cpu());ys.append((target-old)[:n].cpu())
        olds.append(old[:n].cpu());ids.extend(ep[:n].tolist())
        if offset%640==0:print('TEACHER',offset,len(pairs),round(time.perf_counter()-t0,1),flush=True)
    torch.save({'x':torch.cat(xs),'y':torch.cat(ys),'old':torch.cat(olds),'episode_ids':torch.tensor(ids),
         'train_ids':trainids.tolist(),'valid_ids':valid.tolist(),'affine':{k:v.cpu() for k,v in aff.items()}},out/'teacher_pairs.pt')
    dump(out/'teacher_data.json',{'pairs':len(ids),'seconds':time.perf_counter()-t0,'source':source,
        'train_ids':trainids.tolist(),'valid_ids':valid.tolist(),'teacher':'unchanged DDPM100 EMA, paired sampling noise',
        'targets':'fresh current-observation teacher future plan minus temporally aligned previous teacher plan',
        'expert_actions_used_as_labels':False,'data':provenance})

def train(a):
    out=ROOT/f'train{a.index}';data=torch.load(out/'teacher_pairs.pt',map_location='cpu')
    mask=torch.from_numpy(np.isin(data['episode_ids'].numpy(),data['train_ids']))
    x=data['x'];y=data['y'];mean=x[mask].mean(0);scale=x[mask].std(0).clamp(min=.05)
    xt=((x[mask]-mean)/scale).cuda();yt=y[mask].cuda();xv=((x[~mask]-mean)/scale).cuda();yv=y[~mask].cuda()
    torch.manual_seed(20261109+a.index);m=model_new().cuda();opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=1e-4)
    weights=torch.tensor([4.,3.,2.,2.]+[1.]*(H-4),device='cuda')[None,:,None]
    dims=torch.tensor([0. if i in GRIP else 1. for i in range(DA)],device='cuda')[None,None,:]
    def loss(pred,target):return (((pred.reshape(-1,H,DA)-target)**2)*weights*dims).mean()
    hist=[];best=float('inf');bestep=0;t0=time.perf_counter()
    for epoch in range(1,251):
        m.train();total=0
        for idx in torch.randperm(len(xt),device='cuda').split(512):
            opt.zero_grad(set_to_none=True);l=loss(m(xt[idx]),yt[idx]);l.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();total+=l.item()*len(idx)
        m.eval()
        with torch.no_grad():vl=sum(loss(m(xx),yy).item()*len(xx) for xx,yy in zip(xv.split(2048),yv.split(2048)))/len(xv)
        hist.append({'epoch':epoch,'train':total/len(xt),'validation':vl})
        if vl<best:
            best=vl;bestep=epoch
            torch.save({'state_dict':{k:v.detach().cpu().clone() for k,v in m.state_dict().items()},'mean':mean,'scale':scale,
              'affine':data['affine'],'parameters':sum(p.numel() for p in m.parameters()),'best_epoch':epoch,
              'validation_loss':best,'index':a.index},out/'student.pt')
        if epoch%25==0:print('TRAIN',hist[-1],flush=True)
        if epoch-bestep>=40:break
    dump(out/'training.json',{'history':hist,'best_epoch':bestep,'seconds':time.perf_counter()-t0,
          'parameters':sum(p.numel() for p in m.parameters()),'validation_loss':best,
          'zero_update_validation_loss':loss(torch.zeros((len(yv),H*DA),device='cuda'),yv).item(),
          'backbone_frozen':True,'train_pairs':len(xt),'validation_pairs':len(xv)})

@torch.no_grad()
def evaluate(a):
    out=ROOT/a.label;out.mkdir(parents=True,exist_ok=False);os.chdir(out);start_process=time.perf_counter()
    p,cfg,source=load(a.index,'rti_clip' if a.variant=='rti' else 'dp',out,a.batch)
    if a.variant=='student':
        path=ROOT/f'train{a.index}/student.pt';payload=torch.load(path,map_location='cpu')
        policy=Student(p,payload,a.refresh,a.chunk,a.gain,a.limit)
    else:policy=p
    measured=base.MeasuredPolicy(policy,a.variant=='rti')
    rc=OmegaConf.create(OmegaConf.to_container(cfg.task.env_runner,resolve=True))
    if TASK not in ['pusht','blockpush']:rc.dataset_path=DATA
    rc.n_train=rc.n_train_vis=rc.n_test_vis=0
    rc.n_test=a.n;rc.n_envs=a.batch;rc.test_start_seed=a.seed
    rc.n_action_steps=8 if a.variant=='dp' else (1 if a.variant=='rti' else a.chunk)
    rc.tqdm_interval_sec=30
    runner=hydra.utils.instantiate(rc,output_dir=str(out));env=runner.env
    random.seed(42+a.index);np.random.seed(42+a.index);torch.manual_seed(42+a.index)
    details=[];initial=[];chunk_times=[];update_sizes=[];start=time.perf_counter()
    try:
        for batch_start in range(0,a.n,a.batch):
            inits=runner.env_init_fn_dills[batch_start:batch_start+a.batch];nactive=len(inits)
            inits+=inits[:1]*(a.batch-nactive);t0=time.perf_counter()
            env.call_each('run_dill_function',args_list=[(fn,) for fn in inits])
            obs=env.reset();initial.append(obs[:nactive].copy());measured.reset();done=False;step=0
            while not done:
                if TASK=='blockpush' and not rc.obs_eef_target:obs[...,8:10]=0
                visible=obs[:,:2,:DO] if TASK=='pusht' else obs[:,:2]
                od={'obs':torch.from_numpy(visible.astype(np.float32)).cuda()}
                if TASK=='pusht':od['obs_mask']=torch.from_numpy(obs[:,:2,DO:]>0.5).cuda()
                with contextlib.redirect_stdout(io.StringIO()):action=measured.predict_action(od)['action'].cpu().numpy()
                assert np.isfinite(action).all()
                obs,rew,dones,info=env.step(runner.undo_transform_action(action) if TASK not in ['pusht','blockpush'] else action);done=bool(np.all(dones));step+=action.shape[1]
                if step%100==0:print('ROLLOUT',a.label,batch_start,step,flush=True)
            rewards=env.call('get_attr','reward')[:nactive]
            for slot,r in enumerate(rewards):
                score=float(np.unique(r).sum()) if TASK=='blockpush' else float(max(r))
                details.append({'seed':a.seed+batch_start+slot,'success':bool(score>.9 if TASK=='blockpush' else score>=1.),'score':score,
                                'steps':len(r),'rewards':list(map(float,r))})
            chunk_times.append(time.perf_counter()-t0)
            if a.variant=='student':update_sizes+=policy.diagnostics
            dump(out/'partial_episodes.json',details)
    finally:env.close()
    wall=time.perf_counter()-start
    summary={'task':TASK,'label':a.label,'variant':a.variant,'index':a.index,'n':a.n,'batch':a.batch,'seed_start':a.seed,
       'refresh':a.refresh if a.variant=='student' else None,'action_chunk':rc.n_action_steps,
       'gain':a.gain if a.variant=='student' else None,'limit':a.limit if a.variant=='student' else None,
       'successes':sum(r['success'] for r in details),'success_rate':float(np.mean([r['success'] for r in details])),
       'mean_score':float(np.mean([r['score'] for r in details])),'wall_seconds':wall,
       'total_with_setup_seconds':time.perf_counter()-start_process,'chunk_wall_seconds':chunk_times,
       'mean_abs_learned_update':float(np.mean(update_sizes)) if update_sizes else 0.,
       'denoiser_calls':sum(c['nfe'] for c in measured.calls),'complete':True,'max_steps':rc.max_steps}
    dump(out/'summary.json',summary);dump(out/'episode_details.json',details);dump(out/'calls.json',measured.calls)
    np.savez_compressed(out/'initial_observations.npz',obs=np.concatenate(initial))
    dump(out/'metadata.json',{'args':vars(a),'source':source,'runner':OmegaConf.to_container(rc,resolve=True),
          'student_sha256':hashlib.sha256(path.read_bytes()).hexdigest() if a.variant=='student' else None,
          'inference_seed':42+a.index,'timing':'reset through original task horizon; rendering off; includes all teacher refresh calls',
          'controller_inputs':'observations and prior predicted plan only; no rewards, no target geometry queries',
          'gripper':'teacher schedule retained for student; original factor10 correction retained for RTI'})
    print('RESULT',json.dumps(summary),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','train','eval']);ap.add_argument('--index',type=int,default=0)
    ap.add_argument('--task',required=True)
    ap.add_argument('--variant',choices=['dp','rti','student'],default='student');ap.add_argument('--label')
    ap.add_argument('--seed',type=int,default=4500000);ap.add_argument('--n',type=int,default=50);ap.add_argument('--batch',type=int,default=10)
    ap.add_argument('--refresh',type=int,default=8);ap.add_argument('--chunk',type=int,default=2)
    ap.add_argument('--gain',type=float,default=.25);ap.add_argument('--limit',type=float,default=.05)
    a=ap.parse_args();ROOT.mkdir(parents=True,exist_ok=True)
    if a.mode=='prepare':prepare(a)
    elif a.mode=='train':train(a)
    else:evaluate(a)
