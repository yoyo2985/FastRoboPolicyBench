"""Engineering repair: rebuild BlockPush per scene; frozen policy code unchanged.
All reconstruction cost remains inside the evaluator's recorded wall time.
"""
import hashlib,json,random,sys,time
from pathlib import Path
import numpy as np
import torch
from reproductions.evaluation import pusht as evaluation
from reproductions.phase2_optimization import cross_task_runner

class FreshEnvironment:
  def __init__(self,args,factory,events):self.args=args;self.factory=factory;self.events=events;self.env=None;self.current_seed=None
  def seed(self,seed):self.current_seed=int(seed)
  def reset(self):
   if self.current_seed is None:raise ValueError('Scene seed required')
   py=random.getstate();nr=np.random.get_state();tc=torch.random.get_rng_state();cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
   started=time.perf_counter()
   try:
    if self.env is not None:self.env.close()
    self.env=self.factory(self.args);self.env.seed(self.current_seed);obs=self.env.reset()
   finally:
    random.setstate(py);np.random.set_state(nr);torch.random.set_rng_state(tc)
    if cuda is not None:torch.cuda.set_rng_state_all(cuda)
   assert torch.equal(tc,torch.random.get_rng_state())
   if cuda is not None:assert all(torch.equal(x,y) for x,y in zip(cuda,torch.cuda.get_rng_state_all(),strict=True))
   arr=np.asarray(obs);self.events.append(dict(seed=self.current_seed,fresh_instance=True,reset_wall_seconds=time.perf_counter()-started,initial_observation_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),inference_rng_preserved=True))
   return obs
  def step(self,action):return self.env.step(action)
  def close(self):
   if self.env is not None:self.env.close();self.env=None
  def __getattr__(self,name):
   if self.env is None:raise AttributeError(name)
   return getattr(self.env,name)
def main():
 if sys.argv[sys.argv.index('--task')+1]!='blockpush':raise ValueError('Repair is restricted to BlockPush')
 original=evaluation.make_task_env;events=[]
 evaluation.make_task_env=lambda args:FreshEnvironment(args,original,events)
 try:cross_task_runner.main()
 finally:evaluation.make_task_env=original
 output=Path(sys.argv[sys.argv.index('--output')+1])
 (output/'reset_repair_receipt.json').write_text(json.dumps(dict(status='PER_SCENE_FRESH_ENVIRONMENT_AND_RNG_PRESERVATION',task='blockpush',resets=events,scope='Engineering reset isolation; no policy, NFE, chunk, success threshold, seed or backend retuning; reconstruction cost included in wall time'),indent=2))

if __name__=='__main__':main()
