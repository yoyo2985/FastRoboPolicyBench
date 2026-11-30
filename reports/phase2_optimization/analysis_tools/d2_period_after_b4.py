"""Measured100ms observation sleeps, serial after the compute-matched control."""
import json,os,subprocess,sys,time
from pathlib import Path

deadline=time.monotonic()+21600
while not Path('runs/phase2_optimization/B4_compute_match_20261129a.receipt.json').exists():
 if time.monotonic()>deadline:raise TimeoutError('Prior GPU control not finished')
 time.sleep(10)
records=[]
for policy,checkpoint in [('fast','checkpoints/cps_repro/pusht-train0-ema.ckpt'),('flow','runs/acceleration_methods/sweep_20261126b/flow/best.pt')]:
 argv=[sys.executable,'-u','-m','reproductions.phase2_optimization.async_runner','--policy',policy,'--checkpoint',checkpoint,'--output','runs/phase2_optimization/D2_period100_20261129a/'+policy,'--period','.1','--nfe','10','--chunk','8','--episodes','10','--batch','10','--seed-start','28112800','--inference-seed','42','--precision','fp32']
 with Path('runs/phase2_optimization/D2_period100_'+policy+'_20261129a.log').open('x') as log:
  result=subprocess.run(argv,env=dict(os.environ,PYTHONPATH='.:third_party/rti-locked',CUDA_VISIBLE_DEVICES='0'),stdout=log,stderr=subprocess.STDOUT)
 records.append(dict(policy=policy,returncode=result.returncode,argv=argv))
with Path('runs/phase2_optimization/D2_period100_20261129a.receipt.json').open('x') as f:
 json.dump(dict(status='PROCESS_FINISHED_REQUIRES_REVIEW',records=records,scope='100ms sleep after observe plus actual physics/wait; not a hard real-time fixed-period scheduler'),f,indent=2)
