"""Retry only failed development jobs after the original eight-job queue ends."""
import argparse,json,os,subprocess
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 jobs=json.loads((a.source/'queue_receipts.json').read_text())
 if len(jobs)!=8:raise ValueError('Original cross development queue not complete')
 a.output.mkdir(parents=True,exist_ok=False);receipts=[]
 env=dict(os.environ,PYTHONPATH='third_party/phase2_robo_deps:third_party/phase2_bullet_deps:.:third_party/rti-locked',MUJOCO_GL='egl',CUDA_VISIBLE_DEVICES='0')
 for j in jobs:
  if not j['returncode']:continue
  argv=list(j['argv'])
  if 'reproductions.phase2_optimization.cross_task_runner' not in argv:raise ValueError('Unexpected original module')
  name=j['task']+'_'+j['label'];out=a.output/name;argv[argv.index('--output')+1]=str(out)
  with (a.output/(name+'.log')).open('x') as log:r=subprocess.run(argv,env=env,stdout=log,stderr=subprocess.STDOUT)
  receipts.append(dict(task=j['task'],label=j['label'],original_job=j,argv=argv,returncode=r.returncode))
  (a.output/'queue_receipts.json').write_text(json.dumps(receipts,indent=2))
 (a.output/'finished.json').write_text(json.dumps(dict(status='FAILED_JOBS_REATTEMPTED',receipts=receipts),indent=2))

if __name__=='__main__':main()
