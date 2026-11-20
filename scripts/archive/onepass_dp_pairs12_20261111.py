"""Use existing paired DP100 labels to calibrate and train the local feedback.

For globally conditioned state policies. Both offline and online field inputs
repeat the first future action as the single unused prefix action.
"""
import argparse,hashlib,inspect,json,time
from pathlib import Path
import numpy as np
import torch
import onepass_groupgain12_20261111 as g
o=g.o;m=o.m;H,DA,DO=m.H,m.DA,m.DO
assert m.TASK in ['lift','can','tool_hang','transport']
ROOT=Path('/mnt/d/CPS-runtime/runs/onepass_dp_pairs12_20261111')/m.TASK
SOURCE=Path('/mnt/d/CPS-runtime/runs/plan_transfer_20261110')/m.TASK/'train0/teacher_pairs.pt'
o.ROOT=ROOT;g.ROOT=ROOT

@torch.no_grad()
def prepare(a):
    out=ROOT/'train0';out.mkdir(parents=True,exist_ok=True);data=torch.load(SOURCE,map_location='cpu')
    p,cfg,source=m.load(0,'rti_clip',out/'teacher',64);assert p.obs_as_global_cond
    aff={k:v.cuda() for k,v in data['affine'].items()};analytic_A,analytic_B,ticks=o.coefficients(p)
    samples=[];targets=[];eps_by_t={t:[] for t in ticks};t0=time.perf_counter()
    for offset in range(0,len(data['x']),64):
        x=data['x'][offset:offset+64].cuda();old=data['old'][offset:offset+64].cuda();target=old+data['y'][offset:offset+64].cuda();n=len(x)
        if n<64:
            x=torch.cat([x,x[-1:].expand(64-n,-1)]);old=torch.cat([old,old[-1:].expand(64-n,-1,-1)]);target=torch.cat([target,target[-1:].expand(64-n,-1,-1)])
        full=torch.cat([old[:,:1],old],1);raw=(full-aff['action_offset'])/aff['action_scale'];guess=o.rt_guess(p,raw)
        rawobs=(x[:,:2*DO].reshape(-1,2,DO)-aff['obs_offset'])/aff['obs_scale'];cond=p.normalizer['obs'].normalize(rawobs).flatten(1)
        for tick in ticks:eps_by_t[tick].append(p.model(guess,tick,global_cond=cond)[:n,1:].cpu())
        samples.append(guess[:n,1:].cpu());targets.append(p.normalizer['action'].normalize((target-aff['action_offset'])/aff['action_scale'])[:n].cpu())
    sample=torch.cat(samples);target=torch.cat(targets);mask=torch.from_numpy(np.isin(data['episode_ids'].numpy(),data['train_ids']));valid=~mask;options=[]
    for tick in ticks:
        eps=torch.cat(eps_by_t[tick]);ss=sample[mask][:,:2,m.CONT].reshape(-1).double();ee=eps[mask][:,:2,m.CONT].reshape(-1).double();tt=target[mask][:,:2,m.CONT].reshape(-1).double()
        coef=torch.linalg.lstsq(torch.stack([ss,-ee],1),tt[:,None]).solution[:,0];A=float(coef[0].clamp(.95,1.05));B=float(coef[1].clamp(0,2*analytic_B))
        pred=(A*sample-B*eps).clamp(-1,1);mse=float((pred[valid][:,:2,m.CONT]-target[valid][:,:2,m.CONT]).square().mean())
        options.append({'timestep':tick,'A':A,'B':B,'analytic_A':analytic_A,'analytic_B':analytic_B,'validation_continuous_mse':mse,'criterion':mse})
    selected=min(options,key=lambda z:z['criterion']);eps=torch.cat(eps_by_t[selected['timestep']]);baseline=(selected['A']*sample-selected['B']*eps).clamp(-1,1)
    features=torch.cat([data['x'],(baseline-sample).flatten(1)],1)
    torch.save({'x':features,'sample':sample,'eps':eps,'target':target,'episode_ids':data['episode_ids'],'train_ids':data['train_ids'],'valid_ids':data['valid_ids'],
      'affine':data['affine'],'rti_action_scale':p.normalizer['action'].params_dict['scale'].cpu(),'rti_action_offset':p.normalizer['action'].params_dict['offset'].cpu(),'selection':selected},out/'teacher_features.pt')
    m.dump(out/'selection.json',{'source_dataset':str(SOURCE),'source_dataset_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'teacher_source':source,
      'target':'existing paired-noise DP100 next-plan targets on disjoint public training demonstrations; no demonstration actions used as labels',
      'candidate_coefficients':options,'selected':selected,'samples':len(sample),'seconds':time.perf_counter()-t0,
      'selection_uses_only_training_and_validation_episodes':True,'prefix':'repeat first future action, identical training and deployment rule'})

def train(a):
    # The discrete gripper schedule stays at its global plan. Remove its loss so
    # shared hidden features are trained for the deployed continuous objective.
    src=inspect.getsource(o.train);old="if m.GRIP:\n            value=value+.002*nn.functional.binary_cross_entropy_with_logits(20*pred[...,m.GRIP],(target[ii][...,m.GRIP]>0).float())"
    assert src.count(old)==1;src=src.replace(old,'# Discrete command comes from the global plan, without a local classification loss.')
    ns=dict(o.__dict__);exec(compile(src,str(__file__)+'::train','exec'),ns);ns['train'](a)
    p=ROOT/'train0/training.json';info=json.loads(p.read_text());info.update({'teacher':'existing paired DP100 targets','gripper':'preserved, no classification loss','driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()});m.dump(p,info)

src=__import__('textwrap').dedent(inspect.getsource(o.Student.predict_action))
old='shifted=m.shift(self.raw_full,2);guess=rt_guess(self.teacher,shifted)';assert src.count(old)==1
src=src.replace(old,'shifted=m.shift(self.raw_full,2);shifted[:,0]=shifted[:,1];guess=rt_guess(self.teacher,shifted)')
old='self.raw_full=decode(self.teacher,prediction);self.plan=';assert src.count(old)==1
src=src.replace(old,'self.raw_full=decode(self.teacher,prediction);self.raw_full[...,m.GRIP]=shifted[...,m.GRIP];self.plan=')
ns=dict(o.__dict__);exec(compile(src,str(__file__)+'::predict','exec'),ns)
Student=type('DPAlignedStudent',(o.Student,),{'predict_action':ns['predict_action']})

def evaluate(a):
    a.variant='student';a.index=0;a.refresh=12;a.chunk=2;a.gain=None;a.limit=None
    ns=dict(m.__dict__);ns['ROOT']=ROOT;ns['Student']=lambda p,payload,refresh,chunk,gain,limit:Student(p,payload,batch=a.batch)
    exec(compile(inspect.getsource(m.evaluate),str(__file__)+'::eval','exec'),ns);ns['evaluate'](a)
    p=ROOT/a.label/'metadata.json';info=json.loads(p.read_text());info.update({'method':'DP-supervised one-pass local continuous feedback; cached discrete schedule',
      'gripper':'retained global DP schedule','prefix':'first future action repeated, as in training','extra_big_network_calls':'one per local round, included in all timing and NFE',
      'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()});m.dump(p,info)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','train','eval']);ap.add_argument('--task',required=True)
    ap.add_argument('--n',type=int,default=50);ap.add_argument('--batch',type=int,default=10);ap.add_argument('--seed',type=int,default=13000000);ap.add_argument('--label',default='new12')
    a=ap.parse_args();ROOT.mkdir(parents=True,exist_ok=True);{'prepare':prepare,'train':train,'eval':evaluate}[a.mode](a)
