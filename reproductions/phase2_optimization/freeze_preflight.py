"""Finish bounded compatibility retries and label audit before any test opens."""
import json,os,subprocess,sys,time
from pathlib import Path

def main():
 root=Path.cwd();deadline=time.monotonic()+21600
 sentinel=root/'runs/phase2_optimization/D1_flow_graph_followup_20261129a.receipt.json'
 while not sentinel.exists():
  if time.monotonic()>deadline:raise TimeoutError('Final development GPU stage incomplete')
  time.sleep(10)
 out=root/'runs/phase2_optimization/freeze_preflight_20261129a';out.mkdir(exist_ok=False)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONPATH='.:third_party/rti-locked')
 py=sys.executable;prefix=[py,'-u','-m'];train='runs/phase2_optimization/c_training_20261128b'
 jobs=[('teacher_label_audit',prefix+['reproductions.phase2_optimization.teacher_label_audit','--labels',train+'/student_labels/labels.npz','--decisions',train+'/flow_unweighted_eval_28112800/statistics/decisions.npz','--trajectories',train+'/flow_unweighted_eval_28112800/statistics/trajectories.npz','--limit','40','--output','runs/phase2_optimization/C3_teacher_quality_20261129a']),
       ('student_export',prefix+['reproductions.phase2_optimization.export_student','--source',train+'/distill_pilot/best.pt','--output','runs/phase2_optimization/C2_deployment_20261129a/student10.pt']),
       ('cross_retry',prefix+['reproductions.phase2_optimization.retry_cross_failed','--source','runs/phase2_optimization/B1_cross_dev_20261129a','--output','runs/phase2_optimization/B1_cross_retry_20261129a'])]
 receipts=[]
 for name,argv in jobs:
  with (out/(name+'.log')).open('x') as log:result=subprocess.run(argv,env=env,stdout=log,stderr=subprocess.STDOUT)
  receipts.append(dict(job=name,argv=argv,returncode=result.returncode));(out/'receipts.json').write_text(json.dumps(receipts,indent=2))
 (out/'finished.json').write_text(json.dumps(dict(status='PREFLIGHT_JOBS_ATTEMPTED_REQUIRES_REVIEW',receipts=receipts),indent=2))

if __name__=='__main__':main()
