"""Frozen evaluator with initial-observation receipts and step-time accounting."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
from reproductions.evaluation import pusht as evaluation

def main():
    # MuJoCo3.1.6/robosuite1.4.1 retains ~50 file descriptors per native reset.
    # Bounded evaluation jobs exceed Linux's inherited1024 soft limit. This
    # changes only this process's capacity; it does not claim to cure retention.
    import resource
    old_limits=resource.getrlimit(resource.RLIMIT_NOFILE)
    target=65536 if old_limits[1]==resource.RLIM_INFINITY else min(65536,old_limits[1])
    if old_limits[0]<target:resource.setrlimit(resource.RLIMIT_NOFILE,(target,old_limits[1]))
    records=[];step_times=[];original=evaluation.make_task_env
    class RecordingEnvironment:
        def __init__(self,env):self.env=env;self.current_seed=None
        def seed(self,seed):self.current_seed=int(seed);return self.env.seed(seed)
        def reset(self):
            obs=self.env.reset();arr=np.asarray(obs)
            records.append(dict(seed=self.current_seed,shape=list(arr.shape),dtype=str(arr.dtype),sha256=hashlib.sha256(arr.tobytes()).hexdigest(),observation=arr.tolist()))
            return obs
        def step(self,action):
            start=time.perf_counter();result=self.env.step(action);step_times.append(time.perf_counter()-start);return result
        def close(self):return self.env.close()
        def __getattr__(self,name):return getattr(self.env,name)
    evaluation.make_task_env=lambda args:RecordingEnvironment(original(args))
    evaluation.main()
    output=Path(sys.argv[sys.argv.index('--output')+1])
    (output/'process_resource_limits.json').write_text(json.dumps(dict(original=old_limits,effective=resource.getrlimit(resource.RLIMIT_NOFILE),scope='Per-process bounded-workload capacity workaround; native-reset descriptor retention remains'),indent=2))
    (output/'initial_observations.json').write_text(json.dumps(dict(scope='Initial observation equality only, not full simulator state serialization',records=records),indent=2))
    (output/'environment_step_timing.json').write_text(json.dumps(dict(scope='Host wall time within env.step; excludes policy and reset',count=len(step_times),sum_seconds=sum(step_times),p50_ms=float(np.percentile(step_times,50)*1000) if step_times else None,p95_ms=float(np.percentile(step_times,95)*1000) if step_times else None),indent=2))

if __name__=='__main__':main()
