"""Short-plan branch: learn how much frozen-field replanning is needed.

Dispatch depends only on prediction horizon versus refresh interval. Long-plan
policies retain the already evaluated vector adapter exactly. No task geometry,
reward, target lookup, or extra full-DP call enters the controller.
"""
import argparse,hashlib,inspect,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import onpolicy_score_adapter12_20261111 as v
from completion_timing_instrument_20261111 import instrument
s=v.s;m=v.m;H,DA,DO=m.H,m.DA,m.DO
BASE=v.ROOT;ROOT=Path('/mnt/d/CPS-runtime/runs/horizon_gated_adapter12_20261111')/m.TASK

class GatedTemporal(s.TemporalAdapter):
    def __init__(self):
        super().__init__();self.output=nn.Conv1d(64,DA+1,1);nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,local,context):
        c=self.context(context);h=self.input(local.transpose(1,2))
        for conv1,film,conv2 in self.blocks:
            gamma,beta=film(c).chunk(2,-1);z=conv1(nn.functional.silu(h))
            z=nn.functional.silu(z*(1+.1*gamma.tanh()[...,None])+beta[...,None]);h=h+conv2(z)/math.sqrt(2)
        out=self.output(nn.functional.silu(h)).transpose(1,2)
        residual=.00625*torch.tanh(out[...,:DA]/.025)
        gate=(2*out[...,DA:].sigmoid()-1).clamp(0,1)
        return residual,gate

def train(a):
    assert H<12, 'Long-plan path keeps the existing evaluated model unchanged'
    out=ROOT/'train0';out.mkdir(parents=True,exist_ok=True)
    d=torch.load(BASE/'train0/teacher_features.pt',map_location='cpu');parent=torch.load(BASE/'train0/student.pt',map_location='cpu');lp=parent['legacy_payload']
    x=d['x'][:,:3*DO+H*DA+1].cuda();old=d['sample'].cuda();eps=d['eps'].cuda();target=d['target'].cuda()-old;spec=d['selection']
    tr=torch.where(torch.from_numpy(np.isin(d['episode_ids'].numpy(),d['train_ids'])))[0].cuda();va=torch.where(torch.from_numpy(np.isin(d['episode_ids'].numpy(),d['valid_ids'])))[0].cuda()
    legacy=m.model_new().cuda().eval();legacy.load_state_dict(lp['state_dict']);legacy.requires_grad_(False)
    with torch.no_grad():
        raw=legacy((x-lp['mean'].cuda())/lp['scale'].cuda()).reshape(-1,H,DA);anchor=raw.clamp(-.05,.05)*.25
        direction=(spec['A']*old-spec['B']*eps).clamp(-1,1)-old
        local,context=s.side_features(x,old,eps,direction,raw,d['true_ages'])
        lm=local[tr].mean((0,1));ls=local[tr].std((0,1)).clamp(min=.05);cm=context[tr].mean(0);cs=context[tr].std(0).clamp(min=.05)
        local=(local-lm)/ls;context=(context-cm)/cs
    torch.manual_seed(20261124);net=GatedTemporal().cuda();opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=1e-3)
    weights=torch.tensor([8.,8.,2.,2.]+[.25]*(H-4),device='cuda')[None,:,None]
    def loss(ii,reg=False):
        residual,gate=net(local[ii],context[ii]);delta=anchor[ii]+gate*(direction[ii]-anchor[ii])+residual
        value=(nn.functional.smooth_l1_loss(delta[...,m.CONT],target[ii][...,m.CONT],beta=.03,reduction='none')*weights).mean()
        if reg:value=value+.05*residual.square().mean()+.00005*gate.square().mean()
        return value
    with torch.no_grad():initial=sum(float(loss(ii))*len(ii) for ii in va.split(512))/len(va)
    best=initial;bestep=0;hist=[];t0=time.perf_counter()
    def save(ep,vl):
        torch.save({'adapter_state':{k:z.detach().cpu().clone() for k,z in net.state_dict().items()},'legacy_payload':lp,
          'local_mean':lm.cpu(),'local_scale':ls.cpu(),'context_mean':cm.cpu(),'context_scale':cs.cpu(),
          'selection':spec,'epoch':ep,'validation_loss':vl,'new_parameters':sum(z.numel() for z in net.parameters()),
          'repeat_prefix':parent['repeat_prefix'],'architecture':'short-horizon field gate plus bounded temporal residual','horizon':H,'refresh':12},out/'student.pt')
    save(0,best)
    for epoch in range(1,201):
        for ii in tr[torch.randperm(len(tr),device='cuda')].split(256):
            opt.zero_grad(set_to_none=True);value=loss(ii,True);value.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        with torch.no_grad():vl=sum(float(loss(ii))*len(ii) for ii in va.split(512))/len(va)
        hist.append({'epoch':epoch,'validation':vl})
        if vl<best:best=vl;bestep=epoch;save(epoch,vl)
        if epoch%20==0:print('HORIZON_GATE',hist[-1],flush=True)
        if epoch>=60 and epoch-bestep>=35:break
    m.dump(out/'training.json',{'initial_validation_loss':initial,'best_validation_loss':best,'best_epoch':bestep,'history':hist,'seconds':time.perf_counter()-t0,
      'new_parameters':sum(z.numel() for z in net.parameters()),'train_samples':len(tr),'validation_samples':len(va),
      'source_features':str(BASE/'train0/teacher_features.pt'),'teacher':'DP100 targets on disjoint actual cache12 training trajectories',
      'loss':'actual executed correction supervised directly; first2 actions weighted most',
      'dispatch':'prediction horizon H<12 uses learned field/legacy gate; H>=12 retains previous vector adapter exactly',
      'formula':'delta=(1-g)*legacy_delta+g*field_delta+bounded_residual; g in[0,1]',
      'initialization':'zero gate and residual exactly preserve legacy controller','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})

class ShortStudent(s.Student):
    def __init__(self,p,payload,batch):
        m.Student.__init__(self,p,payload['legacy_payload'],12,2,.25,.05)
        self.adapter=GatedTemporal().to(p.device).eval();self.adapter.load_state_dict(payload['adapter_state'])
        self.lm=payload['local_mean'].to(p.device);self.ls=payload['local_scale'].to(p.device)
        self.cm=payload['context_mean'].to(p.device);self.cs=payload['context_scale'].to(p.device)
        self.spec=payload['selection'];self.repeat_prefix=payload['repeat_prefix']

# Keep warm-start alignment and frozen-field calls identical to the validated
# runtime. Replace only the learned update composition.
src=__import__('textwrap').dedent(inspect.getsource(s.Student.predict_action))
old="update=self.adapter((local-self.lm)/self.ls,(context-self.cm)/self.cs)\n            delta=(raw+update).clamp(-.05,.05)*.25"
new="residual,gate=self.adapter((local-self.lm)/self.ls,(context-self.cm)/self.cs)\n            anchor=raw.clamp(-.05,.05)*.25\n            delta=anchor+gate*((field-guess)[:,1:,:DA]-anchor)+residual"
# Dedenting a method removes4 spaces, including from its nested body.
old=old.replace('\n            ','\n        ');new=new.replace('\n            ','\n        ')
assert src.count(old)==1
ns=dict(s.__dict__);exec(compile(src.replace(old,new),str(__file__)+'::predict','exec'),ns);ShortStudent.predict_action=ns['predict_action']
def Student(p,payload,batch):return ShortStudent(p,payload,batch) if H<12 else s.Student(p,payload,batch)

def evaluate(a):
    assert H<12
    a.variant='student';a.index=0;a.refresh=12;a.chunk=2;a.gain=.25;a.limit=.05
    ns=dict(m.__dict__);ns['ROOT']=ROOT;ns['Student']=lambda p,payload,refresh,chunk,gain,limit:Student(p,payload,a.batch)
    exec(compile(instrument(inspect.getsource(m.evaluate)),str(__file__)+'::eval','exec'),ns);ns['evaluate'](a)
    p=ROOT/a.label/'metadata.json';meta=json.loads(p.read_text());meta.update({'method':'short-prediction-horizon branch: learned field gate and bounded vector residual',
      'dispatch':{'future_horizon':H,'full_refresh':12,'rule':'H<refresh'},'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()});m.dump(p,meta)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['train','eval']);ap.add_argument('--task',required=True)
    ap.add_argument('--n',type=int,default=50);ap.add_argument('--batch',type=int,default=25);ap.add_argument('--seed',type=int,default=13000000);ap.add_argument('--label',default='new12')
    a=ap.parse_args();ROOT.mkdir(parents=True,exist_ok=True);{'train':train,'eval':evaluate}[a.mode](a)
