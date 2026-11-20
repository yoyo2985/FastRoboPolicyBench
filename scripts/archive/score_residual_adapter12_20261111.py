"""Zero-initialized temporal residual adapter on the validated legacy corrector.

The new network sees the frozen diffusion score, old plan, validity mask and
current observations. It predicts a VECTOR correction, not merely a step size.
The existing corrector remains a frozen anchor; zero adapter exactly preserves
its actions. Only the new side network trains. Global DP100 refresh stays12.
"""
import argparse,hashlib,inspect,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import fullplan_residual12_20261111 as f
from completion_timing_instrument_20261111 import instrument
m=f.m;H,DA,DO=m.H,m.DA,m.DO;SOURCE=f.ROOT
ROOT=Path('/mnt/d/CPS-runtime/runs/score_residual_adapter12_20261111')/m.TASK
LEGACY=Path('/mnt/d/CPS-runtime/runs/reuse_confirmation_20261110')/m.TASK/'train0/student.pt'

class TemporalAdapter(nn.Module):
    def __init__(self):
        super().__init__();self.context=nn.Sequential(nn.Linear(3*DO+1,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU())
        self.input=nn.Conv1d(4*DA+1,64,5,padding=2)
        self.blocks=nn.ModuleList([nn.ModuleList([nn.Conv1d(64,64,3,padding=1),nn.Linear(128,128),nn.Conv1d(64,64,3,padding=1)]) for _ in range(2)])
        self.output=nn.Conv1d(64,DA,1);nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,local,context):
        c=self.context(context);h=self.input(local.transpose(1,2))
        for conv1,film,conv2 in self.blocks:
            gamma,beta=film(c).chunk(2,-1);z=conv1(nn.functional.silu(h))
            z=nn.functional.silu(z*(1+.1*gamma.tanh()[...,None])+beta[...,None]);h=h+conv2(z)/math.sqrt(2)
        return .025*torch.tanh(self.output(nn.functional.silu(h)).transpose(1,2)/.025)

def side_features(x,old,eps,direction,legacy,age=None):
    age=x[:,-1:]*8 if age is None else age.reshape(-1,1).to(x)
    context=torch.cat([x[:,:2*DO],x[:,-DO-1:-1],age/8],1)
    valid=(torch.arange(H,device=x.device)[None]+age < H).to(x.dtype)[...,None]
    return torch.cat([old,eps,direction,legacy,valid],-1),context

def training_age(data):
    if m.TASK in ['square','blockpush']:
        return data['x'][:,3*DO+H*DA]*8
    # The legacy input uses a randomized age augmentation. Recover the actual
    # shift from its deterministic pair sampler for the NEW validity channel.
    # Do not change the frozen legacy branch's features.
    episodes=np.sort(np.r_[data['train_ids'],data['valid_ids']]).astype(int)
    if m.TASK=='pusht':
        import zarr
        ends=np.asarray(zarr.open('/mnt/d/CPS-runtime/datasets/pusht/pusht_cchi_v7_replay.zarr','r')['meta/episode_ends'])
        lengths=np.diff(np.r_[0,ends])
    else:
        import h5py
        with h5py.File(m.DATA,'r') as h:
            lengths=np.asarray([h['data'][f'demo_{i}']['actions'].shape[0] for i in range(len(h['data']))])
    rng=np.random.default_rng(20261109);rng.permutation(episodes)
    pairs=[(int(e),int(rng.choice([1,2,4]))) for e in episodes for _ in range(4,int(lengths[e]),5)]
    if len(pairs)>8000:pairs=[pairs[i] for i in sorted(rng.choice(len(pairs),8000,replace=False))]
    assert [e for e,k in pairs]==data['episode_ids'].tolist(), 'Training pair reconstruction mismatch'
    return torch.tensor([k for e,k in pairs],dtype=torch.float32)

def train(a):
    out=ROOT/'train0';out.mkdir(parents=True,exist_ok=True);data=torch.load(SOURCE/'train0/teacher_features.pt',map_location='cpu');lp=torch.load(LEGACY,map_location='cpu')
    aff=data['affine'];assert all(torch.equal(aff[k],lp['affine'][k]) for k in aff)
    nx=3*DO+H*DA+1;x=data['x'][:,:nx].cuda();old=x[:,2*DO:2*DO+H*DA].reshape(-1,H,DA)
    mask=torch.from_numpy(np.isin(data['episode_ids'].numpy(),data['train_ids']));tr=torch.where(mask)[0].cuda();va=torch.where(~mask)[0].cuda()
    anchor=m.model_new().cuda().eval();anchor.load_state_dict(lp['state_dict']);anchor.requires_grad_(False)
    spec=data['selection'];sample=data['sample'].cuda();eps=data['eps'].cuda();target=data['target'].cuda()-sample
    with torch.no_grad():
        raw=anchor((x-lp['mean'].cuda())/lp['scale'].cuda()).reshape(-1,H,DA)
        direction=(spec['A']*sample-spec['B']*eps).clamp(-1,1)-sample
        actual_age=training_age(data)
        local,context=side_features(x,old,eps,direction,raw,actual_age)
        lm=local[tr].mean((0,1));ls=local[tr].std((0,1)).clamp(min=.05);cm=context[tr].mean(0);cs=context[tr].std(0).clamp(min=.05)
        local=(local-lm)/ls;context=(context-cm)/cs
    torch.manual_seed(20261122);net=TemporalAdapter().cuda();opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=1e-3)
    weights=torch.tensor([8.,8.,2.,2.]+[.25]*(H-4),device='cuda')[None,:,None]
    def loss(ii,reg=False):
        update=net(local[ii],context[ii]);pred=raw[ii]+update
        value=(nn.functional.smooth_l1_loss(pred[...,m.CONT],target[ii][...,m.CONT],beta=.03,reduction='none')*weights).mean()
        if reg:value=value+.05*update[...,m.CONT].square().mean()+.01*(update[:,1:,m.CONT]-update[:,:-1,m.CONT]).square().mean()
        return value
    with torch.no_grad():initial=sum(float(loss(ii))*len(ii) for ii in va.split(512))/len(va)
    best=initial;bestep=0;hist=[];t0=time.perf_counter()
    def save(epoch,vl):
        torch.save({'adapter_state':{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},'legacy_payload':lp,
          'local_mean':lm.cpu(),'local_scale':ls.cpu(),'context_mean':cm.cpu(),'context_scale':cs.cpu(),
          'selection':spec,'epoch':epoch,'validation_loss':vl,'new_parameters':sum(p.numel() for p in net.parameters()),
          'repeat_prefix':f.REPEAT_PREFIX,'adapter_raw_bound':.025,'final_raw_limit':.05,'execution_gain':.25},out/'student.pt')
    save(0,best)
    for epoch in range(1,181):
        for ii in tr[torch.randperm(len(tr),device='cuda')].split(256):
            opt.zero_grad(set_to_none=True);value=loss(ii,True);value.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        with torch.no_grad():vl=sum(float(loss(ii))*len(ii) for ii in va.split(512))/len(va)
        hist.append({'epoch':epoch,'validation':vl})
        if vl<best:best=vl;bestep=epoch;save(epoch,vl)
        if epoch%20==0:print('VECTOR_ADAPTER',hist[-1],flush=True)
        if epoch>=60 and epoch-bestep>=35:break
    m.dump(out/'training.json',{'initial_legacy_validation_loss':initial,'best_validation_loss':best,'best_epoch':bestep,'history':hist,
      'seconds':time.perf_counter()-t0,'train_samples':len(tr),'validation_samples':len(va),'new_parameters':sum(p.numel() for p in net.parameters()),
      'frozen':['public diffusionU-Net','existing small corrector'],'new_module':'observation-FiLM temporalCNN side branch, diffusion-score features, explicit plan-validity mask',
      'initialization':'zero output: the existing controller is the eligible epoch0 baseline',
      'training_source':str(SOURCE/'train0/teacher_features.pt'),'teacher':'paired DP100 next-plan deltas, no evaluation states',
      'validity_mask':'true remaining original plan horizon; demonstration shifts reconstructed from original deterministic sampler, legacy age augmentation untouched',
      'training_age_min':float(actual_age.min()),'training_age_max':float(actual_age.max()),
      'online':'DP100 every12; one frozenU-Net pass and temporal adapter per2 controls; same final residual clamp/gain aslegacy',
      'legacy_sha256':hashlib.sha256(LEGACY.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})

class Student(m.Student):
    def __init__(self,p,payload,batch):
        super().__init__(p,payload['legacy_payload'],12,2,.25,.05)
        self.adapter=TemporalAdapter().to(p.device).eval();self.adapter.load_state_dict(payload['adapter_state'])
        self.lm=payload['local_mean'].to(p.device);self.ls=payload['local_scale'].to(p.device)
        self.cm=payload['context_mean'].to(p.device);self.cs=payload['context_scale'].to(p.device)
        self.spec=payload['selection'];self.repeat_prefix=payload['repeat_prefix']
    def predict_action(self,od):
        obs=od['obs']
        if self.age>=12:
            result=self.dp.predict_action(od);self.raw_plan=result['action_pred'][:,1:].detach().clone();self.plan=m.plan_from(self.dp,result);self.age=0
            if m.TASK=='pusht':self.joint=torch.cat([self.dp.normalizer['action'].normalize(result['action_pred']),self.dp.normalizer['obs'].normalize(result['obs_pred'])],-1)
        else:
            old=m.shift(self.plan,2);x=m.features(obs,self.prev,old,self.age,self.affine)
            raw=self.net((x-self.mean)/self.scale).reshape(-1,H,DA)
            if m.TASK=='pusht':
                guess=m.shift(self.joint,2).clone();guess[:,:2,DA:]=self.dp.normalizer['obs'].normalize(obs);cond=None
            else:
                prefix=old[:,:1] if self.repeat_prefix else self.plan[:,1:2]
                guess=torch.cat([prefix,old],1);cond=self.dp.normalizer['obs'].normalize(obs).flatten(1)
            eps=self.model(guess,self.spec['timestep'],global_cond=cond)
            field=(self.spec['A']*guess-self.spec['B']*eps).clamp(-1,1)
            local,context=side_features(x,old,eps[:,1:,:DA],(field-guess)[:,1:,:DA],raw)
            update=self.adapter((local-self.lm)/self.ls,(context-self.cm)/self.cs)
            delta=(raw+update).clamp(-.05,.05)*.25
            if m.GRIP:delta[...,m.GRIP]=0
            self.raw_plan=m.shift(self.raw_plan,2)+delta/self.affine['action_scale'];self.plan=self.dp.normalizer['action'].normalize(self.raw_plan)
            if m.TASK=='pusht':
                self.joint=field;self.joint[:,:2,DA:]=self.dp.normalizer['obs'].normalize(obs);self.joint[:,1:,:DA]=self.plan
            self.diagnostics.append(float(delta[...,m.CONT].abs().mean()))
        self.prev=obs.detach().clone();self.age+=2;return {'action':self.raw_plan[:,:2]}

def evaluate(a):
    a.variant='student';a.index=0;a.refresh=12;a.chunk=2;a.gain=.25;a.limit=.05
    ns=dict(m.__dict__);ns['ROOT']=ROOT;ns['Student']=lambda p,payload,refresh,chunk,gain,limit:Student(p,payload,a.batch)
    exec(compile(instrument(inspect.getsource(m.evaluate)),str(__file__)+'::eval','exec'),ns);ns['evaluate'](a)
    p=ROOT/a.label/'metadata.json';meta=json.loads(p.read_text());meta.update({'method':'frozen legacy small corrector plus trained diffusion-score-conditioned temporal residual adapter',
      'gripper':'cached DP100 schedule retained','extra_big_network_calls':'one per local round, fully included inNFE and timing',
      'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()});m.dump(p,meta)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['train','eval']);ap.add_argument('--task',required=True)
    ap.add_argument('--n',type=int,default=50);ap.add_argument('--batch',type=int,default=10);ap.add_argument('--seed',type=int,default=13000000);ap.add_argument('--label',default='new12')
    a=ap.parse_args();ROOT.mkdir(parents=True,exist_ok=True);{'train':train,'eval':evaluate}[a.mode](a)
