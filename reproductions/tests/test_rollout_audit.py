import unittest
import numpy as np
from reproductions.optimization.audit_step_rollout import AuditEnv


class Environment:
    def __init__(self): self.value=np.zeros(2)
    def seed(self,seed): self.value[:]=seed
    def reset(self): return self.value
    def step(self,action):
        self.value+=action
        return self.value,.25,False,{'known':True}
    def close(self): self.closed=True


class AuditTests(unittest.TestCase):
    def test_environment_results_and_actions_are_preserved(self):
        raw=Environment(); audit=AuditEnv(raw)
        audit.seed(3); np.testing.assert_array_equal(audit.reset(),[3,3])
        action=np.array([1.,2.]); obs,reward,done,info=audit.step(action)
        np.testing.assert_array_equal(obs,[4,5]); np.testing.assert_array_equal(action,[1,2])
        self.assertEqual((reward,done,info),(.25,False,{'known':True}))
        audit.close(); self.assertTrue(raw.closed)

    def test_snapshots_do_not_alias_environment_or_action_buffers(self):
        audit=AuditEnv(Environment()); audit.seed(0); audit.reset()
        action=np.array([1.,2.]); audit.step(action)
        action[:]=99; audit.step(np.ones(2))
        np.testing.assert_array_equal(audit.states[0],[0,0])
        np.testing.assert_array_equal(audit.states[1],[1,2])
        np.testing.assert_array_equal(audit.actions[0],[1,2])


if __name__=='__main__': unittest.main()
