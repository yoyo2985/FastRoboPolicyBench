"""Run the forty Flow-Graph validation episodes after the final microbench."""
import json,os,subprocess,sys,time
from pathlib import Path

def main():
 root=Path.cwd();deadline=time.monotonic()+21600
 while not (root/'runs/phase2_optimization/final_development_checks_20261129a/finished.json').exists():
  if time.monotonic()>deadline:raise TimeoutError('GPU predecessor incomplete')
  time.sleep(10)
 out=root/'runs/phase2_optimization/D1_flow_graph_followup_20261129a'
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PY=sys.executable,OUTPUT=str(out),PYTHONPATH='.:third_party/rti-locked',FLOW_CHECKPOINT='runs/acceleration_methods/sweep_20261126b/flow/best.pt')
 with out.with_suffix('.log').open('x') as log:
  proc=subprocess.run(['bash','reproductions/phase2_optimization/flow_graph_queue.sh'],env=env,stdout=log,stderr=subprocess.STDOUT)
 with out.with_suffix('.receipt.json').open('x') as stream:json.dump(dict(returncode=proc.returncode,status='PROCESS_FINISHED_REQUIRES_RESULT_REVIEW'),stream)

if __name__=='__main__':main()
