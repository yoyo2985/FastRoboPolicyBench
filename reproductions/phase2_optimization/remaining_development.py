"""Serial remaining development and media; independent tests are never run here."""
import json,os,subprocess,sys
from pathlib import Path

def main():
 root=Path.cwd();out=root/'runs/phase2_optimization/remaining_20261129a';out.mkdir(exist_ok=False)
 prior=json.loads((root/'runs/phase2_optimization/post_training_status.json').read_text())
 if len(prior)!=2 or any(x['returncode'] for x in prior):raise ValueError('Predecessor requires review')
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONPATH='.:third_party/rti-locked',PY=sys.executable,FLOW_CHECKPOINT='runs/acceleration_methods/sweep_20261126b/flow/best.pt')
 receipts=[]
 def job(name,argv,changes=None):
  with (out/(name+'.log')).open('x') as log:
   p=subprocess.run(argv,env=dict(env,**(changes or {})),stdout=log,stderr=subprocess.STDOUT)
  receipts.append(dict(job=name,argv=argv,returncode=p.returncode));(out/'receipts.json').write_text(json.dumps(receipts,indent=2))
 py=sys.executable;prefix=[py,'-u','-m']
 job('student_seeds',prefix+['reproductions.phase2_optimization.distill_seed_queue','--output','runs/phase2_optimization/C2_seeds_20261129a'])
 job('fairness',['bash','runs/phase2_optimization/fairness_plan_20261129b/queue.sh'])
 job('wall_trace',['bash','reproductions/phase2_optimization/d2_timeline_queue.sh'],dict(OUTPUT='runs/phase2_optimization/D2_wall_20261129a'))
 media='runs/phase2_optimization/media'
 job('afdp_media',prefix+['reproductions.phase2_optimization.adaptive_media','--checkpoint','checkpoints/cps_repro/pusht-train0-ema.ckpt','--output',media+'/afdp_20261129a'])
 for label,model,nfe in [('dp100','dp',100),('fast20','fast',20),('ddim10','fast',10)]:
  job(label+'_media',prefix+['reproductions.phase2_optimization.media_roster','--model',model,'--nfe',str(nfe),'--chunk','8','--seed-start','28112800','--media','--checkpoint','checkpoints/cps_repro/pusht-train0-ema.ckpt','--upstream','third_party/mip_20261126','--output',media+'/'+label+'_20261129a'])
 job('student_media',prefix+['reproductions.phase2_optimization.distill_eval','--checkpoint','checkpoints/cps_repro/pusht-train0-ema.ckpt','--student','runs/phase2_optimization/c_training_20261128b/distill_pilot/best.pt','--media','--output',media+'/student10_20261129a'])
 job('flow_media',prefix+['reproductions.phase2_optimization.flow_eval','--solver','euler','--nfe','6','--checkpoint','runs/acceleration_methods/sweep_20261126b/flow/best.pt','--media','--output',media+'/flow6_20261129a'])
 job('cross_development',prefix+['reproductions.phase2_optimization.cross_dev_queue','--output','runs/phase2_optimization/B1_cross_dev_20261129a'])
 (out/'finished.json').write_text(json.dumps(dict(status='ALL_JOBS_ATTEMPTED',receipts=receipts),indent=2))

if __name__=='__main__':main()
