"""Normalize only the batch rank of FamilyPolicy observations."""
import numpy as np

def batch_observe(policy):
    original=policy.observe
    policy.observe=lambda obs:original(np.atleast_2d(obs))
    return policy

def smoke():
    class MockFamily:
        def observe(self,x):
            assert x.shape==(1,20)
            self.observation=x.copy()
    p=batch_observe(MockFamily());p.observe(np.zeros(20));p.observe(np.ones((1,20)))
    assert np.array_equal(p.observation,np.ones((1,20)))
    print('FLOW_OBSERVE_SINGLE_BATCH_RANK_PASSED')

if __name__=='__main__':smoke()
