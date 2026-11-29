"""CPU fixture for outcome verifier; creates no scientific evaluations."""
import tempfile,json
from pathlib import Path
import numpy as np
from reproductions.phase2_optimization.verify_final_results import verify
from reproductions.phase2_optimization.final_evaluate import sha

def main():
 with tempfile.TemporaryDirectory(dir='runs') as td:
  r=Path(td);reg=dict(status='SEALED',pusht_environment_seeds=[39112800],cross_task_environment_seeds=[39113000],inference_seeds=[42,123]);rp=r/'reg.json';rp.write_text(json.dumps(reg));jobs=[]
  for c in range(4):
   for inf in (42,123):jobs.append(dict(id=f'c{c}_{inf}',candidate_id=f'c{c}',task='pusht',precision='fp32',tf32_matmul=False,tf32_cudnn=False,inference_seed=inf,environment_seeds=[39112800],argv=['python','--seed-start','39112800','--episodes','1','--inference-seed',str(inf)]))
  mp=r/'manifest.json';mp.write_text(json.dumps(dict(status='FROZEN',registry_path=str(rp),registry_sha256=sha(rp),files={},jobs=jobs)));h=sha(mp);out=r/'results';out.mkdir()
  for j in jobs:
   p=out/j['id'];p.mkdir();(p/'request.json').write_text(json.dumps(dict(precision='fp32',graph=False,compile=False,inference_mode=False,batch=10)));receipt=dict(job_id=j['id'],candidate_id=j['candidate_id'],task='pusht',manifest_sha256=h,registry_sha256=sha(rp));(p/'frozen_job_receipt.json').write_text(json.dumps(receipt));(p/'summary.json').write_text(json.dumps(dict(receipt,precision='fp32',tf32_matmul=False,tf32_cudnn=False,graph=False,compile=False,rollout_batch=10,status='DONE',scope='INDEPENDENT_FROZEN_TEST',episodes=1,inference_seed=j['inference_seed'])));(p/'episodes.json').write_text(json.dumps([dict(seed=39112800,steps=1,success=False)]));(p/'initial_observations.json').write_text(json.dumps([dict(seed=39112800,initial_observation_sha256='fixture_same_observable')]));np.savez(p/'trajectories_by_seed.npz',seed_39112800_actions=np.zeros((1,2)),seed_39112800_states=np.zeros((2,20)),seed_39112800_rewards=np.zeros(1),seed_39112800_terminations=np.zeros(1,dtype=bool))
  d=verify(mp,h,out);assert d['jobs']==8 and d['episodes']==8
  altered=out/jobs[-1]['id']/'initial_observations.json';altered.write_text(json.dumps([dict(seed=39112800,initial_observation_sha256='fixture_changed')]))
  try:verify(mp,h,out)
  except ValueError:pass
  else:raise AssertionError('Observable mismatch not rejected')
 print('CPU_FINAL_RESULTS_VERIFIER_FIXTURE_PASS; no scientific test episodes')
if __name__=='__main__':main()
