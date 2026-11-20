"""Train the vector adapter on actual cache12 states, including ages6/8/10."""
import argparse,contextlib,gc,hashlib,inspect,io,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import score_residual_adapter12_20261111 as s
from completion_timing_instrument_20261111 import instrument
m=s.m;H,DA,DO=s.H,s.DA,s.DO
ROOT=Path('/mnt/d/CPS-runtime/runs/onpolicy_score_adapter12_20261111')/m.TASK
CACHE=Path('/mnt/d/CPS-runtime/runs/cache_trajectories_plan12_20261111')/m.TASK/'train0'

def fit_box(sample,eps,target,bmax):
    ss=sample.reshape(-1).double();ee=eps.reshape(-1).double();tt=target.reshape(-1).double()
    aa=(ss*ss).sum().clamp(min=1e-15);bb=(ee*ee).sum().clamp(min=1e-15);ab=(ss*ee).sum();st=(ss*tt).sum();et=(ee*tt).sum()
    c=torch.linalg.lstsq(torch.stack([ss,-ee],1),tt[:,None]).solution[:,0];opts=[]
    if .95<=float(c[0])<=1.05 and 0<=float(c[1])<=bmax:opts.append(tuple(map(float,c)))
    for A in [.95,1.05]:opts.append((A,float(((A*ab-et)/bb).clamp(0,bmax))))
    for B in [0.,bmax]:opts.append((float(((st+B*ab)/aa).clamp(.95,1.05)),B))
    return min(opts,key=lambda z:float((z[0]*ss-z[1]*ee-tt).square().mean()))

@torch.no_grad()
def prepare(a):
    out=ROOT/'train0';out.mkdir(parents=True,exist_ok=True)
    if m.TASK in ['square','blockpush','pusht']:
        source=s.SOURCE/'train0/teacher_features.pt';data=torch.load(source,map_location='cpu')
        data['true_ages']=s.training_age(data);torch.save(data,out/'teacher_features.pt')
        m.dump(out/'selection.json',{'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
          'coverage':'actual cache12 ages2..10' if m.TASK!='pusht' else 'paired demonstration shifts1/2/4; PushT inpainting preparation retained',
          'selected':data['selection'],'samples':len(data['x'])});return
    d=torch.load(CACHE/'sequences.pt',map_location='cpu');orig=json.loads((CACHE/'origins.json').read_text())
    # Use whole original batches until at least20 scenes and enough held-out
    # episodes are present. Keep every slot to reproduce teacher random noise.
    first_seed=min(x['episode_seed'] for x in orig);batch=orig[0]['original_batch']
    available=sorted(set(d['episode_ids'].tolist()));count=batch
    while count<len(available):
        subset={e for e in available if first_seed<=e<first_seed+count}
        if len(subset)>=20 and len(subset.intersection(d['train_ids']))>=10 and len(subset.intersection(d['valid_ids']))>=3:break
        count+=batch
    groups={}
    for i,x in enumerate(orig):
        if first_seed<=x['episode_seed']<first_seed+count:groups.setdefault(x['teacher_seed'],[]).append(i)
    pr,_,_=m.load(0,'rti_clip',out/'coefficients',batch);aa,bb,ticks=s.f.o.coefficients(pr)
    del pr;gc.collect();torch.cuda.empty_cache()
    p,cfg,source=m.load(0,'dp',out/'teacher',batch);assert p.obs_as_global_cond
    aff={k:v.cuda() for k,v in d['affine'].items()};xs=[];samples=[];targets=[];ids=[];ages=[];eps_t={t:[] for t in ticks};t0=time.perf_counter();replay_error=0.
    for gi,(seed,ii) in enumerate(sorted(groups.items())):
        ii=sorted(ii,key=lambda i:orig[i]['slot']);assert [orig[i]['slot'] for i in ii]==list(range(batch))
        oo=d['obs'][ii].cuda();behavior=d['behavior_plans'][ii].cuda()
        if gi==0:
            repeat=m.plan_from(p,m.query(p,oo[:,0],seed));replay_error=float((repeat-behavior[:,0]).abs().max());assert replay_error<=1e-6,replay_error
        for j in range(1,6):
            old=behavior[:,j];full=torch.cat([behavior[:,j-1,1:2],old],1)
            target=m.plan_from(p,m.query(p,oo[:,j],seed))
            cond=p.normalizer['obs'].normalize(oo[:,j]).flatten(1)
            for tick in ticks:eps_t[tick].append(p.model(full,tick,global_cond=cond)[:,1:].cpu())
            xs.append(m.features(oo[:,j],oo[:,j-1],old,j*2,aff).cpu());samples.append(old.cpu());targets.append(target.cpu())
            ids.append(d['episode_ids'][ii]);ages.append(torch.full((batch,),float(j*2)))
        if gi%10==0:print('CACHE_DP_LABELS',gi+1,len(groups),round(time.perf_counter()-t0,1),flush=True)
    x=torch.cat(xs);sample=torch.cat(samples);target=torch.cat(targets);episode_ids=torch.cat(ids)
    used=set(episode_ids.tolist());train_ids=sorted(used.intersection(d['train_ids']));valid_ids=sorted(used.intersection(d['valid_ids']))
    assert len(train_ids)>=10 and len(valid_ids)>=3 and not used.intersection(range(13000000,13000050))
    tr=torch.from_numpy(np.isin(episode_ids.numpy(),train_ids));va=~tr;opts=[]
    for tick in ticks:
        eps=torch.cat(eps_t[tick]);A,B=fit_box(sample[tr][:,:2,m.CONT],eps[tr][:,:2,m.CONT],target[tr][:,:2,m.CONT],2*bb)
        base=(A*sample-B*eps).clamp(-1,1);err=float((base[va][:,:2,m.CONT]-target[va][:,:2,m.CONT]).square().mean())
        opts.append({'timestep':tick,'A':A,'B':B,'analytic_A':aa,'analytic_B':bb,'criterion':err,'validation_continuous_mse':err})
    spec=min(opts,key=lambda z:z['criterion']);eps=torch.cat(eps_t[spec['timestep']]);base=(spec['A']*sample-spec['B']*eps).clamp(-1,1)
    torch.save({'x':torch.cat([x,(base-sample).flatten(1)],1),'sample':sample,'target':target,'eps':eps,'true_ages':torch.cat(ages),
       'episode_ids':episode_ids,'train_ids':train_ids,'valid_ids':valid_ids,'affine':d['affine'],'selection':spec},out/'teacher_features.pt')
    m.dump(out/'selection.json',{'source':str(CACHE/'sequences.pt'),'source_sha256':hashlib.sha256((CACHE/'sequences.pt').read_bytes()).hexdigest(),
       'training_scenes':sorted(used),'train_ids':train_ids,'valid_ids':valid_ids,'samples':len(x),'times':[2,4,6,8,10],
       'teacher_source':source,'target':'fresh DP100 with exact original batch and sampling seed; no evaluation states or rewards',
       'max_initial_replay_error':replay_error,'selected':spec,'candidate_coefficients':opts,'seconds':time.perf_counter()-t0})

def train(a):
    ns=dict(s.__dict__);ns.update(ROOT=ROOT,SOURCE=ROOT,training_age=lambda d:d['true_ages'],f=SimpleNamespace(REPEAT_PREFIX=False))
    exec(compile(inspect.getsource(s.train),str(__file__)+'::train','exec'),ns);ns['train'](a)
    path=ROOT/'train0/training.json';info=json.loads(path.read_text());info.update({'training_distribution':'actual cache12 trajectories on disjoint training scenes; same full age range as deployment except PushT source-demonstration replay',
       'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()});m.dump(path,info)

Student=s.Student
def evaluate(a):
    a.variant='student';a.index=0;a.refresh=12;a.chunk=2;a.gain=.25;a.limit=.05
    ns=dict(m.__dict__);ns['ROOT']=ROOT;ns['Student']=lambda p,payload,refresh,chunk,gain,limit:Student(p,payload,a.batch)
    exec(compile(instrument(inspect.getsource(m.evaluate)),str(__file__)+'::eval','exec'),ns);ns['evaluate'](a)
    p=ROOT/a.label/'metadata.json';meta=json.loads(p.read_text());meta.update({'method':'DP100 refresh12 plus frozen legacy and learned score-conditioned temporal vector adapter',
       'training':'actual cached-policy trajectories, DP100 targets, disjoint training scenes',
       'extra_U-Net_calls':'one per intermediate2-control update, included in all timings and NFE',
       'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()});m.dump(p,meta)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','train','eval']);ap.add_argument('--task',required=True)
    ap.add_argument('--n',type=int,default=50);ap.add_argument('--batch',type=int,default=10);ap.add_argument('--seed',type=int,default=13000000);ap.add_argument('--label',default='new12')
    a=ap.parse_args();ROOT.mkdir(parents=True,exist_ok=True);{'prepare':prepare,'train':train,'eval':evaluate}[a.mode](a)
