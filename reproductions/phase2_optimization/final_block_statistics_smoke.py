"""CPU fixture: dependent within-batch outcomes require batch-block inference."""
import numpy as np
from reproductions.phase2_optimization.final_statistics import cluster_interval,block_interval

def main():
 env=list(range(1000,1100));delta=np.repeat(np.array([-1,-1,-1,-1,0,0,1,1,1,1]),10)[:,None];delta=np.repeat(delta,2,axis=1)
 e=cluster_interval(delta);b=block_interval(delta,env,10)
 assert b[1]-b[0]>e[1]-e[0],(e,b)
 assert block_interval(delta,env,1)==e
 assert len(env)//10==10
 for seeds,size in [(env[:-1],10),(env[:50]+list(range(1100,1150)),10),(env,0)]:
  try:block_interval(delta[:len(seeds)],seeds,size)
  except ValueError:pass
  else:raise AssertionError('Invalid block setup accepted')
 print({'status':'CPU_FIXTURE_PASSED','environment_units':100,'independent_batch_blocks':10,'environment_CI':e,'block_CI':b})
if __name__=='__main__':main()
