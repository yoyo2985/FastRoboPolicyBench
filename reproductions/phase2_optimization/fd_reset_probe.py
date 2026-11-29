"""CPU-only repeated native simulator reset reproduction."""
import argparse,json,os,resource,traceback
from pathlib import Path
from reproductions.evaluation.task_envs import RoboSuiteStateEnv

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--soft',type=int);p.add_argument('--envs',type=int,default=10);p.add_argument('--rounds',type=int,default=3);a=p.parse_args()
 initial=resource.getrlimit(resource.RLIMIT_NOFILE)
 if a.soft:resource.setrlimit(resource.RLIMIT_NOFILE,(min(a.soft,initial[1]),initial[1]))
 rows=[];envs=[];error=None
 def record(phase,index):
  row=dict(phase=phase,index=index,fds=len(os.listdir('/proc/self/fd')));rows.append(row);print(json.dumps(row),flush=True)
 try:
  record('start',0)
  for i in range(a.envs):envs.append(RoboSuiteStateEnv('lift',Path('local/phase2_assets/lift_ph_low_dim_abs.hdf5')));record('construct',i)
  for r in range(a.rounds):
   for i,e in enumerate(envs):e.seed(28112900+r*10+i);e.reset();record('reset',r*a.envs+i)
 except Exception as exc:error=dict(error=repr(exc),traceback=traceback.format_exc());print(json.dumps(error),flush=True)
 finally:
  for e in envs:
   try:e.close()
   except Exception:pass
 result=dict(status='FAILED' if error else 'PASSED',initial_limits=initial,limits=resource.getrlimit(resource.RLIMIT_NOFILE),rows=rows,error=error,scope='CPU simulator reset only; zero policy episodes')
 a.output.write_text(json.dumps(result,indent=2))
 if error:raise SystemExit(1)

if __name__=='__main__':main()
