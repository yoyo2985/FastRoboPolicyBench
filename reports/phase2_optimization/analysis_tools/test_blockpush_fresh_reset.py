import random,unittest
import numpy as np
import torch
from blockpush_fresh_reset_runner import FreshEnvironment

class HistoryDependentEnvironment:
 def __init__(self):self.history=0;self.closed=False;random.random();np.random.random();torch.rand(1)
 def seed(self,seed):self.scene=seed
 def reset(self):self.history+=1;return np.array([self.scene,self.history],dtype=np.float32)
 def step(self,action):self.history+=int(action)
 def close(self):self.closed=True;random.random();np.random.random();torch.rand(1)

class FreshResetTests(unittest.TestCase):
 def test_prior_actions_and_resets_cannot_change_initial_observation(self):
  made=[]
  def factory(args):e=HistoryDependentEnvironment();made.append(e);return e
  env=FreshEnvironment(None,factory,[]);env.seed(39113012)
  first=env.reset();env.step(37);second=env.reset()
  np.testing.assert_array_equal(first,second)
  self.assertTrue(made[0].closed);env.close();self.assertTrue(made[1].closed)
 def test_constructor_and_close_do_not_consume_policy_random_streams(self):
  random.seed(42);np.random.seed(42);torch.manual_seed(42)
  env=FreshEnvironment(None,lambda args:HistoryDependentEnvironment(),[]);env.seed(7);env.reset();env.reset()
  self.assertEqual(random.random(),random.Random(42).random())
  self.assertEqual(np.random.random(),np.random.RandomState(42).random())
  self.assertTrue(torch.equal(torch.rand(4),torch.rand(4,generator=torch.Generator().manual_seed(42))))
  env.close()
 def test_reset_requires_explicit_scene_seed(self):
  env=FreshEnvironment(None,lambda args:HistoryDependentEnvironment(),[])
  with self.assertRaises(ValueError):env.reset()

if __name__=='__main__':unittest.main()
