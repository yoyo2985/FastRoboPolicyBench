"""Run the preregistered approximate total-compute control after GPU tail jobs."""
import json,os,subprocess,sys,time
from pathlib import Path

deadline=time.monotonic()+21600
while not Path('runs/phase2_optimization/final_tail_development_20261129a/finished.json').exists():
 if time.monotonic()>deadline:raise TimeoutError('GPU tail not finished')
 time.sleep(10)
argv=[sys.executable,'-u','-m','reproductions.phase2_optimization.runner','--checkpoint','checkpoints/cps_repro/pusht-train0-ema.ckpt','--output','runs/phase2_optimization/fairness_20261129a/B4_compute_matched_nfe14_c4','--nfe','14','--chunk','4','--episodes','40','--batch','10','--seed-start','28112800','--inference-seed','42','--precision','fp32']
with Path('runs/phase2_optimization/B4_compute_match_20261129a.log').open('x') as log:
 result=subprocess.run(argv,env=dict(os.environ,PYTHONPATH='.:third_party/rti-locked',CUDA_VISIBLE_DEVICES='0'),stdout=log,stderr=subprocess.STDOUT)
with Path('runs/phase2_optimization/B4_compute_match_20261129a.receipt.json').open('x') as f:
 json.dump(dict(status='PROCESS_FINISHED_REQUIRES_REVIEW',returncode=result.returncode,argv=argv,pretest_record='reports/phase2_optimization/pretest_B4_compute_match_20261129.json'),f,indent=2)
