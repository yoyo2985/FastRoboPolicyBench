"""Shared frozen U-Net direction + learned local gain, full DP100 refresh12.

Collapse the local RTI chain into one frozen-vector-field evaluation; learn a
small state-conditioned gain on training trajectories. No backbone retraining.
"""
import argparse,gc,hashlib,inspect,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import plan_transfer_state_20261110 as m
ROOT=Path('/mnt/d/CPS-runtime/runs/onepass_gain12_20261111')/m.TASK
H,DA,DO=m.H,m.DA,m.DO
SOURCE=(Path('/mnt/d/CPS-runtime/runs/on_teacher_temporal12_20261110/v7')/m.TASK if m.TASK=='blockpush'
        else Path('/mnt/d/CPS-runtime/runs/temporal_local_update12_20261110/v6')/m.TASK if m.TASK=='square'
        else Path('/mnt/d/CPS-runtime/runs/temporal_feedback_all_state_20261111')/m.TASK)

class GainNet(nn.Module):
    def __init__(self,n):
        super().__init__();self.net=nn.Sequential(nn.Linear(n,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,H))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):return 2*self.net(x).sigmoid()[...,None]

def coefficients(p):
    A=1.;B=0.;weights=[]
    for step in p.steps:
        k=int(step);alpha=float(p.noise_scheduler.alphas[k]);bar=float(p.noise_scheduler.alphas_cumprod[k])
        aa=1/math.sqrt(alpha);bb=float(p.noise_scheduler.betas[k])/math.sqrt(alpha*(1-bar))
        A=aa*A;B=aa*B+bb;weights.append((k,bb))
    mid=round(sum(k*w for k,w in weights)/sum(w for k,w in weights))
    return A,B,sorted(set([0,mid,max(map(int,p.steps))]))

def rt_guess(p,raw):
    guess=p.normalizer['action'].normalize(raw)
    if m.GRIP:guess[...,m.GRIP]=torch.where(guess[...,m.GRIP]>0,1./p.factor,-1./p.factor)
    return guess

def decode(p,guess):
    raw=p.normalizer['action'].unnormalize(guess.clamp(-1,1))
    if m.GRIP:raw=raw.clone();raw[...,m.GRIP]=torch.where(raw[...,m.GRIP]>0,1.,-1.)
    return raw

@torch.no_grad()
def prepare(a):
    out=ROOT/'train0';out.mkdir(parents=True,exist_ok=True)
    d=torch.load(SOURCE/'train0/sequences.pt',map_location='cpu');aff={k:v.cuda() for k,v in d['affine'].items()}
    p,cfg,source=m.load(0,'rti_clip',out/'teacher',64)
    A,B,candidates=coefficients(p);eps_by_t={k:[] for k in candidates};samples=[];targets=[];xs=[];ids=[];t0=time.perf_counter()
    for offset in range(0,len(d['obs']),64):
        oo=d['obs'][offset:offset+64].cuda();pp=d['plans'][offset:offset+64].cuda();n=len(oo)
        if n<64:
            oo=torch.cat([oo,oo[-1:].expand(64-n,-1,-1,-1)]);pp=torch.cat([pp,pp[-1:].expand(64-n,-1,-1,-1)])
        for j in range(1,6):
            previous=pp[:,j-1];old=m.shift(previous,2)
            full=torch.cat([previous[:,1:2],old],1);raw=(full-aff['action_offset'])/aff['action_scale'];guess=rt_guess(p,raw)
            target_raw=(pp[:,j]-aff['action_offset'])/aff['action_scale'];target=p.normalizer['action'].normalize(target_raw)
            cond=p.normalizer['obs'].normalize(oo[:,j]).flatten(1)
            for tick in candidates:eps_by_t[tick].append(p.model(guess,tick,global_cond=cond)[:n,1:].cpu())
            samples.append(guess[:n,1:].cpu());targets.append(target[:n].cpu())
            xs.append(m.features(oo[:,j],oo[:,j-1],old,j*2,aff)[:n].cpu());ids.append(d['episode_ids'][offset:offset+n])
        if offset%256==0:print('FIELD_DATA',min(offset+64,len(d['obs'])),len(d['obs']),round(time.perf_counter()-t0,1),flush=True)
    sample=torch.cat(samples);target=torch.cat(targets);x=torch.cat(xs);episode_ids=torch.cat(ids)
    trainmask=torch.from_numpy(np.isin(episode_ids.numpy(),d['train_ids']));valid=~trainmask
    options=[]
    for tick in candidates:
        eps=torch.cat(eps_by_t[tick]);xx=eps[trainmask][:,:2,m.CONT];yy=(A*sample-target)[trainmask][:,:2,m.CONT]
        fitted=float((xx*yy).sum()/xx.square().sum().clamp(min=1e-12));fitted=max(0.,min(2*B,fitted))
        pred=(A*sample-fitted*eps).clamp(-1,1)
        mse=float((pred[valid][:,:2,m.CONT]-target[valid][:,:2,m.CONT]).square().mean())
        griperr=float(((pred[valid][:,:2,m.GRIP]>0)!=(target[valid][:,:2,m.GRIP]>0)).float().mean()) if m.GRIP else 0.
        options.append({'timestep':tick,'A':A,'B':fitted,'analytic_B':B,'validation_continuous_mse':mse,'validation_gripper_error':griperr,'criterion':mse+.005*griperr})
    selected=min(options,key=lambda r:r['criterion']);tick=selected['timestep'];eps=torch.cat(eps_by_t[tick])
    baseline=(A*sample-selected['B']*eps).clamp(-1,1)
    features=torch.cat([x,(baseline-sample).flatten(1)],1)
    torch.save({'x':features,'sample':sample,'eps':eps,'target':target,'episode_ids':episode_ids,
      'train_ids':d['train_ids'],'valid_ids':d['valid_ids'],'affine':d['affine'],
      'rti_action_scale':p.normalizer['action'].params_dict['scale'].cpu(),
      'rti_action_offset':p.normalizer['action'].params_dict['offset'].cpu(),'selection':selected},out/'teacher_features.pt')
    m.dump(out/'selection.json',{'teacher_source':source,'trajectory_source':str(SOURCE),'candidate_coefficients':options,'selected':selected,
      'n_samples':len(x),'seconds':time.perf_counter()-t0,'selection_uses_only_training_and_validation_episodes':True,
      'derivation':'DDPM conditional-mean coefficients composed while approximating the noise predictor by one frozen vector-field evaluation; calibration corrects its scalar magnitude'})

def train(a):
    out=ROOT/'train0';d=torch.load(out/'teacher_features.pt',map_location='cpu')
    mask=torch.from_numpy(np.isin(d['episode_ids'].numpy(),d['train_ids']));mean=d['x'][mask].mean(0);scale=d['x'][mask].std(0).clamp(min=.05)
    x=((d['x']-mean)/scale).cuda();sample=d['sample'].cuda();eps=d['eps'].cuda();target=d['target'].cuda()
    spec=d['selection'];A,B=spec['A'],spec['B'];weights=torch.tensor([8.,8.,2.,2.]+[.25]*(H-4),device='cuda')[None,:,None]
    tr=torch.where(mask)[0].cuda();va=torch.where(~mask)[0].cuda();torch.manual_seed(20261121)
    net=GainNet(x.shape[1]).cuda();opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-3)
    def loss(ii,regularize=False):
        gain=net(x[ii]);pred=(A*sample[ii]-B*eps[ii]*gain).clamp(-1,1)
        value=((pred[...,m.CONT]-target[ii][...,m.CONT]).square()*weights).mean()
        if m.GRIP:
            value=value+.002*nn.functional.binary_cross_entropy_with_logits(20*pred[...,m.GRIP],(target[ii][...,m.GRIP]>0).float())
        if regularize:value=value+.001*(gain-1).square().mean()
        return value
    def save(epoch,vl):
        torch.save({'state_dict':{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},'mean':mean,'scale':scale,
          'affine':d['affine'],'selection':spec,'input_dim':x.shape[1],'parameters':sum(p.numel() for p in net.parameters()),
          'epoch':epoch,'validation_loss':vl,'refresh':12,'chunk':2},out/'student.pt')
    with torch.no_grad():best=float(loss(va))
    initial=best;bestep=0;save(0,best);hist=[];t0=time.perf_counter()
    for epoch in range(1,201):
        net.train()
        for ii in tr[torch.randperm(len(tr),device='cuda')].split(512):
            opt.zero_grad(set_to_none=True);value=loss(ii,True);value.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        net.eval()
        with torch.no_grad():vl=float(loss(va))
        hist.append({'epoch':epoch,'validation':vl})
        if vl<best:best=vl;bestep=epoch;save(epoch,best)
        if epoch%20==0:print('GAIN_TRAIN',hist[-1],flush=True)
        if epoch>=60 and epoch-bestep>=35:break
    m.dump(out/'training.json',{'initial_validation_loss':initial,'best_validation_loss':best,'best_epoch':bestep,
      'history':hist,'seconds':time.perf_counter()-t0,'backbone_frozen':True,'gain_range':[0,2],
      'epoch0_identity_gain_eligible':True,'model':'small adaptive gain network over shared frozen one-pass U-Net direction',
      'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})

class Student:
    def __init__(self,p,payload,refresh=12,chunk=2,gain=None,limit=None,batch=25,base_only=False):
        self.dp=p;self.model=p.model;self.base_only=base_only
        self.net=GainNet(payload['input_dim']).to(p.device).eval();self.net.load_state_dict(payload['state_dict'])
        self.mean=payload['mean'].to(p.device);self.scale=payload['scale'].to(p.device);self.aff={k:v.to(p.device) for k,v in payload['affine'].items()}
        self.spec=payload['selection'];self.teacher,cfg,source=m.load(0,'rti_clip',ROOT/'teacher_source',batch)
        assert all(torch.equal(x,y) for x,y in zip(p.model.state_dict().values(),self.teacher.model.state_dict().values()))
        self.teacher.model=self.model;gc.collect();self.reset()
    @property
    def device(self):return self.dp.device
    @property
    def dtype(self):return self.dp.dtype
    def reset(self):self.dp.reset();self.age=12;self.raw_full=self.plan=self.prev=None;self.diagnostics=[]
    def predict_action(self,od):
        obs=od['obs']
        if self.age>=12:
            self.raw_full=self.dp.predict_action(od)['action_pred'].detach().clone();self.plan=self.dp.normalizer['action'].normalize(self.raw_full[:,1:]);self.age=0
        else:
            shifted=m.shift(self.raw_full,2);guess=rt_guess(self.teacher,shifted)
            cond=self.teacher.normalizer['obs'].normalize(obs).flatten(1)
            eps=self.model(guess,self.spec['timestep'],global_cond=cond)
            baseline=(self.spec['A']*guess-self.spec['B']*eps).clamp(-1,1)
            old=m.shift(self.plan,2);x=m.features(obs,self.prev,old,self.age,self.aff)
            xx=torch.cat([x,(baseline[:,1:]-guess[:,1:]).flatten(1)],1)
            gain=torch.ones_like(baseline[:,1:,:1]) if self.base_only else self.net((xx-self.mean)/self.scale)
            all_gain=torch.cat([torch.ones_like(gain[:,:1]),gain],1)
            prediction=self.spec['A']*guess-self.spec['B']*eps*all_gain
            self.raw_full=decode(self.teacher,prediction);self.plan=self.dp.normalizer['action'].normalize(self.raw_full[:,1:])
            self.diagnostics.append(float((self.plan-old)[...,m.CONT].abs().mean()))
        self.prev=obs.detach().clone();self.age+=2;return {'action':self.raw_full[:,1:3]}

def evaluate(a):
    a.variant='student';a.index=0;a.refresh=12;a.chunk=2;a.gain=None;a.limit=None
    ns=dict(m.__dict__);ns['ROOT']=ROOT
    ns['Student']=lambda p,payload,refresh,chunk,gain,limit:Student(p,payload,batch=a.batch,base_only=a.base_only)
    src=inspect.getsource(m.evaluate);exec(compile(src,str(__file__)+'::evaluate','exec'),ns);ns['evaluate'](a)
    p=ROOT/a.label/'metadata.json';meta=json.loads(p.read_text());meta.update({'architecture':'one shared frozen U-Net pass + learned adaptive gain per local update; fullDP100 refresh12',
      'gripper':'sign decoding of locally updated RTI-normalized action; input guess clipping retained',
      'extra_full_model_calls':'one per small-update round, plus100 at each full refresh; all included in timing and recordedNFE',
      'base_only':a.base_only,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()});m.dump(p,meta)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','train','eval']);ap.add_argument('--task',required=True)
    ap.add_argument('--n',type=int,default=50);ap.add_argument('--batch',type=int,default=25);ap.add_argument('--seed',type=int,default=13000000)
    ap.add_argument('--label',default='new12');ap.add_argument('--base-only',action='store_true');a=ap.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True);{'prepare':prepare,'train':train,'eval':evaluate}[a.mode](a)
