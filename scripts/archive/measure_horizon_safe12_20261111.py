"""Fresh matched timing for the vector adapter and unchanged DP/RTI baselines."""
import argparse,hashlib,inspect,json
from pathlib import Path
import torch
import horizon_gated_adapter12_20261111 as s
import benchmark_reuse_confirmation_20261110 as b
from completion_timing_instrument_20261111 import instrument
m=s.m;ROOT=s.ROOT;Student=s.Student
ap=argparse.ArgumentParser();ap.add_argument('--task',required=True)
ap.add_argument('--phase',choices=['latency','timing10'],required=True)
ap.add_argument('--method',choices=['dp','rti','student','reuse10'],required=True);a=ap.parse_args()
if a.phase=='latency':
    src=inspect.getsource(b.main);old="policy=m.Student(p,torch.load(model,map_location='cpu'),10,2,.25,.05) if a.method=='student' else p";assert src.count(old)==1
    src=src.replace(old,"policy=(Student(p,torch.load(model,map_location='cpu'),batch=1) if a.method=='student' else m.Student(p,torch.load(model,map_location='cpu')['legacy_payload'],10,2,.25,.05) if a.method=='reuse10' else p)")
    src=src.replace("if a.method=='student' else None","if a.method in ['student','reuse10'] else None")
    old="('small_update',[c for c in calls if c['nfe']==0])";assert src.count(old)==1
    src=src.replace(old,"('small_update',[c for c in calls if c['nfe']==0]),('local_refinement',[c for c in calls if c['nfe']==1])")
    ns=dict(b.__dict__);ns.update(ROOT=ROOT.parent,Student=Student)
    exec(compile(src,str(__file__)+'::latency','exec'),ns);ns['main'](a)
else:
    a.variant='student' if a.method=='reuse10' else a.method;a.index=0;a.refresh=10 if a.method=='reuse10' else 12;a.chunk=2;a.gain=.25;a.limit=.05
    a.label='timing10_'+a.method;a.seed=13000000;a.n=a.batch=10
    ns=dict(m.__dict__);ns['ROOT']=ROOT;ns['Student']=lambda p,payload,refresh,chunk,gain,limit:(m.Student(p,payload['legacy_payload'],10,2,.25,.05) if a.method=='reuse10' else Student(p,payload,batch=10))
    exec(compile(instrument(inspect.getsource(m.evaluate)),str(__file__)+'::timing','exec'),ns);ns['evaluate'](a)
    p=ROOT/a.label/'metadata.json';info=json.loads(p.read_text())
    info.update({'timing_protocol':'same first10 initial states, batch10, full original horizon, no rendering; all periodic full and local inference included',
      'completion_timing':'elapsed within the shared simulation batch to first success, action-chunk resolution; not standalone single-environment timing',
      'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()});m.dump(p,info)
