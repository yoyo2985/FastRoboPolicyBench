"""DP-aligned feedback with intact discrete-plan context and whole-residual gain.

Unlike original RTI's repeated discrete clipping, this controller retains the
global gripper schedule. Its denoiser therefore also receives that intact plan.
The learned scalar scales the entire proposed correction, so gain0 preserves
the old plan exactly instead of leaving a skip-coefficient bias.
"""
import argparse,hashlib,inspect,json,textwrap
from pathlib import Path
import torch
from completion_timing_instrument_20261111 import instrument
import onepass_groupgain12_20261111 as g
o=g.o;m=g.m
if m.TASK=='pusht':
    d=None;REPEAT_PREFIX=False
elif m.TASK in ['square','blockpush']:
    import onepass_dpteacher12_20261111 as d
    REPEAT_PREFIX=False
else:
    import onepass_dp_pairs12_20261111 as d
    REPEAT_PREFIX=True
ROOT=Path('/mnt/d/CPS-runtime/runs/fullplan_residual12_20261111')/m.TASK
o.ROOT=g.ROOT=ROOT
if d is not None:d.ROOT=ROOT

def intact_guess(p,raw):return p.normalizer['action'].normalize(raw)
o.rt_guess=intact_guess

def prepare(a):
    d.prepare(a)
    p=ROOT/'train0/selection.json';info=json.loads(p.read_text());info['input_gripper']='retain normalized global DP plan; no factor10 clipping';info['driver_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();m.dump(p,info)

def train(a):
    src=inspect.getsource(o.train)
    old="pred=(A*sample[ii]-B*eps[ii]*gain).clamp(-1,1)";assert src.count(old)==1
    src=src.replace(old,"direction=(A*sample[ii]-B*eps[ii]).clamp(-1,1)-sample[ii];pred=(sample[ii]+gain*direction).clamp(-1,1)")
    old="if m.GRIP:\n            value=value+.002*nn.functional.binary_cross_entropy_with_logits(20*pred[...,m.GRIP],(target[ii][...,m.GRIP]>0).float())";assert src.count(old)==1
    src=src.replace(old,'# Gripper is inherited from the global plan; no local classification loss.')
    old='if regularize:value=value+.001*(gain-1).square().mean()';assert src.count(old)==1
    src=src.replace(old,'if regularize:value=value+.01*(gain*direction)[...,m.CONT].square().mean()')
    ns=dict(o.__dict__);exec(compile(src,str(__file__)+'::train','exec'),ns);ns['train'](a)
    p=ROOT/'train0/training.json';info=json.loads(p.read_text());info.update({'teacher':'DP100 next-plan targets',
      'gain_semantics':'scale complete calibrated residual; gain0 keeps cached plan, gain1 uses calibrated direction',
      'regularization':'penalize actual continuous correction magnitude; do not force gain toward1',
      'input_gripper':'unchanged normalized DP plan','output_gripper':'unchanged global schedule','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()});m.dump(p,info)

src=textwrap.dedent(inspect.getsource(o.Student.predict_action))
old='shifted=m.shift(self.raw_full,2);guess=rt_guess(self.teacher,shifted)';assert src.count(old)==1
src=src.replace(old,'shifted=m.shift(self.raw_full,2)\n        if REPEAT_PREFIX:shifted[:,0]=shifted[:,1]\n        guess=rt_guess(self.teacher,shifted)')
# The replacement sits inside the else block of predict_action, with8 spaces.
old="prediction=self.spec['A']*guess-self.spec['B']*eps*all_gain";assert src.count(old)==1
src=src.replace(old,'prediction=guess+all_gain*(baseline-guess)')
old='self.raw_full=decode(self.teacher,prediction);self.plan=';assert src.count(old)==1
src=src.replace(old,'self.raw_full=decode(self.teacher,prediction)\n        if m.GRIP:self.raw_full[...,m.GRIP]=shifted[...,m.GRIP]\n        self.plan=')
ns=dict(o.__dict__);ns['REPEAT_PREFIX']=REPEAT_PREFIX;exec(compile(src,str(__file__)+'::predict','exec'),ns)
Student=type('FullPlanResidualStudent',(o.Student,),{'predict_action':ns['predict_action']})

def evaluate(a):
    a.variant='student';a.index=0;a.refresh=12;a.chunk=2;a.gain=None;a.limit=None
    ns=dict(m.__dict__);ns['ROOT']=ROOT;ns['Student']=lambda p,payload,refresh,chunk,gain,limit:Student(p,payload,batch=a.batch)
    exec(compile(instrument(inspect.getsource(m.evaluate)),str(__file__)+'::eval','exec'),ns);ns['evaluate'](a)
    p=ROOT/a.label/'metadata.json';meta=json.loads(p.read_text());meta.update({'method':'full-plan-conditioned one-pass feedback with learned whole-residual gain',
      'gripper':'intact as input context and retained as output schedule','repeat_prefix':REPEAT_PREFIX,
      'extra_big_network_calls':'one per local round plus100 per full refresh; included in timing andNFE',
      'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()});m.dump(p,meta)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','train','eval']);ap.add_argument('--task',required=True)
    ap.add_argument('--n',type=int,default=50);ap.add_argument('--batch',type=int,default=10);ap.add_argument('--seed',type=int,default=13000000);ap.add_argument('--label',default='new12')
    a=ap.parse_args();ROOT.mkdir(parents=True,exist_ok=True);{'prepare':prepare,'train':train,'eval':evaluate}[a.mode](a)
