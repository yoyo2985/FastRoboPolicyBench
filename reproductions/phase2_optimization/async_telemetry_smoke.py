"""CPU deterministic telemetry regression; no CUDA imports or execution."""
import numpy as np
from reproductions.phase2_optimization.async_control import AsyncPolicy
LEGACY = 'def predict(self,obs):\n    predict_start=time.perf_counter()-self.origin;state=np.atleast_2d(obs);single=obs.ndim==1;waited=False;age=0\n    if self.future is None:self._submit(state)\n    if self.future.done() or self.cache is None or self.cache.shape[1]<self.execute:\n        waited=not self.future.done();plan,stamp,latency,stats=self.future.result();self.completed_stats=stats;age=self.tick-stamp\n        if not self.alignment:age=0\n        disagreement=(float(np.max(np.abs(plan[:,age:age+1]-self.cache[:,:1])))/512. if self.cache is not None and self.cache.shape[1] and age<plan.shape[1] else 0.)\n        if age>=plan.shape[1] or (self.gate is not None and disagreement>self.gate):\n            self._submit(state);plan,stamp,latency,stats=self.future.result();self.completed_stats=stats;age=0;waited=True\n        self.cache=plan[:,age:];self.future=None\n    result=self.cache[:,:self.execute];self.cache=self.cache[:,self.execute:]\n    if self.future is None:self._submit(state)\n    self.events.append(dict(observation_age_steps=age,blocking_fallback=waited,returned_actions=result.shape[1],predict_start=predict_start,predict_end=time.perf_counter()-self.origin))\n    return result[0] if single else result\n'
ns={"np":np,"time":__import__("time")};exec(LEGACY,ns)
class Future:
    def __init__(self,plan,stamp):self.plan=plan;self.stamp=stamp;self.ready=False
    def done(self):return self.ready
    def result(self):self.ready=True;return self.plan.copy(),self.stamp,0.,dict(nfe=10,model_forward_calls=10)
class Base:
    def reset(self,*a):pass
class Probe(AsyncPolicy):
    def _submit(self,state):self.future=Future(np.arange(16,dtype=float).reshape(1,8,2),self.tick)
def run(legacy,alignment):
    p=Probe(Base(),alignment=alignment)
    if legacy:p.predict=ns['predict'].__get__(p,Probe)
    p.reset(1,42);actions=[]
    for i in range(4):
        if i==2:p.future.ready=True
        actions.append(p.predict(np.zeros((1,2))))
        p.observe(np.zeros((1,2)));p.observe(np.zeros((1,2)))
    p.pool.shutdown(wait=True)
    return p,actions
def main():
    for alignment in (True,False):
        old,a=run(True,alignment);new,b=run(False,alignment)
        assert old.events[1]['observation_age_steps']==0
        assert all(np.array_equal(x,y) for x,y in zip(a,b))
        assert [e['observation_age_steps'] for e in new.events]==[0,2,4,6]
        assert [e['plan_action_offset'] for e in new.events]==([0,2,4,6] if alignment else [0,2,0,2])
        assert [e['alignment_offset'] for e in new.events]==([0,0,4,4] if alignment else [0,0,0,0])
        assert all(e['group_id']==1 for e in new.events)
        new.reset(1,43);assert new.group_id==2
    print('PASS: legacy cache age=0 reproduced; actions identical; aligned/unaligned true ages and offsets correct; group reset tracked')
if __name__=='__main__':main()
