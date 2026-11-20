"""Train one-pass gains against mode-aligned fresh DP100 targets, not RTI targets."""
import argparse,hashlib,inspect,json
from pathlib import Path
import torch
import onepass_groupgain12_20261111 as g
o=g.o;m=o.m
assert m.TASK in ['square','blockpush']
ROOT=Path('/mnt/d/CPS-runtime/runs/onepass_dpteacher12_20261111')/m.TASK
SOURCE=Path('/mnt/d/CPS-runtime/runs/onpolicy_plan12_20261110/v2')/m.TASK
o.ROOT=ROOT;g.ROOT=ROOT

def replace_once(src,a,b):
    assert src.count(a)==1,(a,src.count(a));return src.replace(a,b)

def bounded_fit(s,e,t,bmax):
    # Exact two-variable box-constrained least squares: the unconstrained
    # optimum or an optimum on one of the four edges must be globally optimal.
    aa=(s*s).sum().clamp(min=1e-15);bb=(e*e).sum().clamp(min=1e-15);ab=(s*e).sum();st=(s*t).sum();et=(e*t).sum()
    coef=torch.linalg.lstsq(torch.stack([s,-e],1),t[:,None]).solution[:,0]
    options=[]
    if .95<=float(coef[0])<=1.05 and 0<=float(coef[1])<=bmax:options.append((float(coef[0]),float(coef[1])))
    for A in [.95,1.05]:options.append((A,float(((A*ab-et)/bb).clamp(0,bmax))))
    for B in [0.,bmax]:options.append((float(((st+B*ab)/aa).clamp(.95,1.05)),B))
    return min(options,key=lambda c:float((c[0]*s-c[1]*e-t).square().mean()))

def prepare(a):
    src=inspect.getsource(o.prepare);ns=dict(o.__dict__);ns['SOURCE']=SOURCE;ns['bounded_fit']=bounded_fit
    src=replace_once(src,"pp=d['plans'][offset:offset+64].cuda();n=len(oo)","pp=d['plans'][offset:offset+64].cuda();behavior=d['behavior_plans'][offset:offset+64].cuda();n=len(oo)")
    src=replace_once(src,"if n<64:\n            oo=","if n<64:\n            behavior=torch.cat([behavior,behavior[-1:].expand(64-n,-1,-1,-1)])\n            oo=")
    src=replace_once(src,'previous=pp[:,j-1]','previous=behavior[:,j-1]')
    # Fit the skip and score coefficients together. This avoids assuming that a
    # clean cached plan is the noisy latent used in the native DDPM recurrence.
    old="fitted=float((xx*yy).sum()/xx.square().sum().clamp(min=1e-12));fitted=max(0.,min(2*B,fitted))"
    new="""ss=sample[trainmask][:,:2,m.CONT].reshape(-1).double();ee=xx.reshape(-1).double();tt=target[trainmask][:,:2,m.CONT].reshape(-1).double()
        fitted_A,fitted=bounded_fit(ss,ee,tt,2*B)"""
    src=replace_once(src,old,new)
    src=replace_once(src,'pred=(A*sample-fitted*eps)','pred=(fitted_A*sample-fitted*eps)')
    src=replace_once(src,"'A':A,'B':fitted","'A':fitted_A,'B':fitted")
    src=replace_once(src,"baseline=(A*sample-selected['B']*eps)","baseline=(selected['A']*sample-selected['B']*eps)")
    exec(compile(src,str(__file__)+'::prepare','exec'),ns);ns['prepare'](a)
    p=ROOT/'train0/selection.json';d=json.loads(p.read_text());d.update({'target_semantics':'fresh DP100 candidates on actual cache12 observations; candidate chosen by distance to cached plan before evaluating any task scores',
      'skip_coefficient':'exact two-variable constrained least squares on training episodes; A in[.95,1.05], B in[0,2*analyticB]',
      'calibration_revision':'v2 correct constrained fit; previous clipped fit archived before training or task evaluation',
      'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()});m.dump(p,d)

def train(a):
    g.train(a)
    p=ROOT/'train0/training.json';d=json.loads(p.read_text());d['teacher']='mode-aligned DP100, not localRTI';m.dump(p,d)

def evaluate(a):
    g.evaluate(a)
    p=ROOT/a.label/'metadata.json';d=json.loads(p.read_text());d['offline_target']='mode-aligned DP100 on disjoint cache-policy training trajectories';d['dpteacher_driver_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();m.dump(p,d)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','train','eval']);ap.add_argument('--task',required=True)
    ap.add_argument('--n',type=int,default=50);ap.add_argument('--batch',type=int,default=10);ap.add_argument('--seed',type=int,default=13000000)
    ap.add_argument('--label',default='new12');ap.add_argument('--base-only',action='store_true');a=ap.parse_args();ROOT.mkdir(parents=True,exist_ok=True)
    {'prepare':prepare,'train':train,'eval':evaluate}[a.mode](a)
