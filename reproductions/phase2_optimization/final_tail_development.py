"""Serial bounded E full-tail and D2 telemetry checks before final freeze."""
import json,os,subprocess,sys,time
from pathlib import Path

def main():
 root=Path.cwd();deadline=time.monotonic()+21600
 while not (root/'runs/phase2_optimization/freeze_preflight_20261129a/finished.json').exists():
  if time.monotonic()>deadline:raise TimeoutError('Preflight not finished; no overlapping GPU work allowed')
  time.sleep(10)
 output=root/'runs/phase2_optimization/final_tail_development_20261129a';output.mkdir(exist_ok=False)
 env=dict(os.environ,PYTHONPATH='.:third_party/rti-locked',CUDA_VISIBLE_DEVICES='0')
 source='runs/phase2_optimization/stage0_20261128a/fast20/statistics/trajectories.npz'
 flow='runs/acceleration_methods/sweep_20261126b/flow/best.pt';dp='checkpoints/cps_repro/pusht-train0-ema.ckpt';prefix=[sys.executable,'-u','-m'];jobs=[]
 for policy,checkpoint in [('fast',dp),('flow',flow)]:
  jobs.append(('fulltail_'+policy,prefix+['reproductions.phase2_optimization.oracle_full_tail','--policy',policy,'--source',source,'--checkpoint',checkpoint,'--output','runs/phase2_optimization/e_fulltail_'+policy+'_20261129a']))
 for policy,checkpoint in [('fast',dp),('flow',flow)]:
  jobs.append(('true_age_'+policy,prefix+['reproductions.phase2_optimization.async_runner','--policy',policy,'--checkpoint',checkpoint,'--output','runs/phase2_optimization/D2_actual_age_20261129a/'+policy+'_aligned','--episodes','10','--batch','10','--seed-start','28112800','--inference-seed','42','--nfe','10','--chunk','8','--precision','fp32']))
 receipts=[]
 for name,argv in jobs:
  with (output/(name+'.log')).open('x') as log:r=subprocess.run(argv,env=env,stdout=log,stderr=subprocess.STDOUT)
  receipts.append(dict(job=name,argv=argv,returncode=r.returncode));(output/'receipts.json').write_text(json.dumps(receipts,indent=2))
 (output/'finished.json').write_text(json.dumps(dict(status='DEVELOPMENT_TAIL_ATTEMPTED_REQUIRES_REVIEW',receipts=receipts),indent=2))

if __name__=='__main__':main()
