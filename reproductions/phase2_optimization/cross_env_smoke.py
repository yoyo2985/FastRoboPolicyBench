"""Development-only simulator interface check; never a test policy result."""
import argparse,json
from pathlib import Path
import numpy as np
from reproductions.evaluation.task_envs import RoboSuiteStateEnv,BlockPushStateEnv
from reproductions.datasets.cps_tasks import TASKS

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=Path('runs/phase2_optimization/cross_env_smoke_20261128a.json'));args=parser.parse_args()
    rows=[]
    for task in ('blockpush','lift','tool_hang','transport'):
        env=None
        try:
            dataset=Path('local/phase2_assets')/(task+'_ph_low_dim_abs.hdf5')
            env=BlockPushStateEnv() if task=='blockpush' else RoboSuiteStateEnv(task,dataset)
            env.seed(28112890);obs=env.reset()
            if np.asarray(obs).shape!=(TASKS[task].obs_dim,):raise ValueError(str(np.asarray(obs).shape))
            rows.append(dict(task=task,status='ENV_RESET_INTERFACE_ONLY',observation_shape=list(np.asarray(obs).shape)))
        except Exception as exc:rows.append(dict(task=task,status='FAILED',error=repr(exc)))
        finally:
            if env is not None:env.close()
    target=args.output
    with target.open('x') as stream:json.dump(rows,stream,indent=2)
    print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
