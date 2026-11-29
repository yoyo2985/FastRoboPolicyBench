"""Last matched-grid and backend checks; no independent scenarios."""
import json,os,subprocess,sys,time
from pathlib import Path

def main():
 root=Path.cwd();deadline=time.monotonic()+21600
 while not (root/'runs/phase2_optimization/remaining_20261129a/finished.json').exists():
  if time.monotonic()>deadline:raise TimeoutError('Development predecessor incomplete')
  time.sleep(10)
 out=root/'runs/phase2_optimization/final_development_checks_20261129a';out.mkdir(exist_ok=False)
 env=dict(os.environ,PYTHONPATH='.:third_party/rti-locked',CUDA_VISIBLE_DEVICES='0',PY=sys.executable,FLOW_CHECKPOINT='runs/acceleration_methods/sweep_20261126b/flow/best.pt')
 jobs=[('grid_ablation',[sys.executable,'-u','-m','reproductions.phase2_optimization.distill_grid_ablation_queue','--output','runs/phase2_optimization/C2_grid_ablation_20261129a'],{}),
       ('backend_microbench',['bash','reproductions/phase2_optimization/microbench_queue.sh'],dict(OUTPUT='runs/phase2_optimization/D1_microbench_20261129a'))]
 receipts=[]
 for name,argv,extra in jobs:
  with (out/(name+'.log')).open('x') as log:
   result=subprocess.run(argv,env=dict(env,**extra),stdout=log,stderr=subprocess.STDOUT)
  receipts.append(dict(job=name,returncode=result.returncode,argv=argv));(out/'receipts.json').write_text(json.dumps(receipts,indent=2))
 (out/'finished.json').write_text(json.dumps(dict(status='DEVELOPMENT_CHECKS_ATTEMPTED',receipts=receipts),indent=2))

if __name__=='__main__':main()
