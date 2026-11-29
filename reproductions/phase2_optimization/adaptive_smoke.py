"""CPU mock tests of cache invalidation and single/batched output contracts."""
from types import SimpleNamespace
import numpy as np
from reproductions.phase2_optimization.adaptive import AdaptivePolicy
from reproductions.phase2_optimization.async_control import AsyncPolicy
import time

class Base:
    def __init__(self):self.execution={};self.dp=SimpleNamespace(num_inference_steps=20);self.calls=0
    def reset(self,batch,seed):self.calls=0
    def observe(self,x):pass
    def get_stats(self):return {}
    def predict(self,x):self.calls+=1;return np.ones((len(x),8,2))*self.calls

def main():
    b=Base();p=AdaptivePolicy(b,'state',6,20,.03,'interrupt');p.reset(2,42)
    x=np.zeros((2,20));assert p.predict(x).shape==(2,2,2);assert b.calls==1
    assert p.predict(x).shape==(2,2,2);assert b.calls==1
    p.predict(x+100);assert b.calls==2 and b.dp.num_inference_steps==20
    p.reset(1,42);assert p.predict(np.zeros(20)).shape==(2,2)
    b=Base();p=AdaptivePolicy(b,'disagreement',6,20,.03,'fixed');p.reset(2,42)
    p.newplan=np.repeat(np.arange(15)[None,:,None],2,axis=0).repeat(2,axis=2)
    p.predict(np.zeros((2,20)))
    assert p.cache.shape==(2,7,2) and p.cache[0,0,0]==8
    class ThreadBase(Base):
        def __init__(self):
            super().__init__();from collections import deque
            self.history=deque(maxlen=2);self.device='cpu'
        def get_stats(self):return dict(nfe=self.calls*10,model_forward_calls=self.calls*10,action_chunk=8)
        def predict(self,x):
            time.sleep(.01);self.calls+=1
            return np.repeat(np.arange(8,dtype=float)[None,:,None],len(x),axis=0).repeat(2,axis=2)
    b=ThreadBase();p=AsyncPolicy(b,2);p.reset(1,42)
    x=np.zeros((1,20));assert np.array_equal(p.predict(x)[0,:,0],[0,1])
    # In-flight jobs must not leak partially updated counter values.
    recorded=p.get_stats()['nfe'];assert recorded==10
    p.observe(x);p.observe(x);time.sleep(.03)
    assert p.get_stats()['nfe']==recorded
    assert np.array_equal(p.predict(x)[0,:,0],[2,3])
    p.close();assert p.get_stats()['nfe']==sum(j['nfe'] for j in p.jobs)
    print('CPU_CONTROLLER_CONTRACTS_PASSED; not policy quality')

if __name__=='__main__':main()
