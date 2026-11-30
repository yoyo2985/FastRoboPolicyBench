"""Freeze and execute only a documented, configuration-preserving reset repair."""
import copy,hashlib,json,os,subprocess,sys
from pathlib import Path
from reproductions.phase2_optimization.final_evaluate import read,sha,write

def main():
 original=Path('reports/phase2_optimization/selection_cross_20261130a.json');s=read(original);s=copy.deepcopy(s)
 wrapper='reports/phase2_optimization/analysis_tools/blockpush_fresh_reset_runner.py'
 record='reports/phase2_optimization/initial_reset_repair_20261130a/engineering_repair_record.json'
 assert read(record)['reevaluation_episodes']==100 and read(record)['selection_uses_test_outcomes'] is False
 s['jobs']=[j for j in s['jobs'] if j['task']=='blockpush']
 assert len(s['jobs'])==2 and all(j['inference_seed']==42 for j in s['jobs'])
 for j in s['jobs']:
  old=j['argv'];assert old[:3]==['{PYTHON}','-m','reproductions.phase2_optimization.cross_task_runner']
  j['argv']=['{PYTHON}',wrapper]+old[3:]
 s['source_files']=sorted(set(s['source_files']+[wrapper,record,'reports/phase2_optimization/initial_reset_repair_20261130a/hard_rebuild_50seed.json','reports/phase2_optimization/initial_reset_repair_20261130a/reproduction.json','reports/phase2_optimization/analysis_tools/test_blockpush_fresh_reset.py']))
 s['expected_candidate_counts']={'blockpush':2};s['selection_origin']='Original pretest configurations, restricted engineering reevaluation. No outcome-based selection or threshold change.'
 selection=Path('reports/phase2_optimization/selection_blockpush_reset_repair_20261130b.json');write(selection,s)
 manifest=Path('reports/phase2_optimization/frozen_blockpush_reset_repair_20261130b.json')
 env=dict(os.environ,PYTHONPATH='third_party/phase2_robo_deps:third_party/phase2_bullet_deps:.:third_party/rti-locked',CUDA_VISIBLE_DEVICES='0',MUJOCO_GL='egl')
 prefix=[sys.executable,'-u','-m'];subprocess.run(prefix+['reproductions.phase2_optimization.final_evaluate','freeze','--selection',str(selection),'--registry','runs/phase2_optimization/test_registry_20261128.json','--output',str(manifest),'--code-commit','63a1b5b'],env=env,check=True)
 digest=sha(manifest);output=Path('runs/phase2_optimization/F_blockpush_reset_repair_20261130b');output.mkdir(exist_ok=False);receipts=[]
 for j in s['jobs']:
  argv=prefix+['reproductions.phase2_optimization.final_evaluate','run','--manifest',str(manifest),'--manifest-sha256',digest,'--job',j['id'],'--output',str(output/j['id'])]
  with (output/(j['id']+'.driver.log')).open('x') as log:r=subprocess.run(argv,env=env,stdout=log,stderr=subprocess.STDOUT)
  receipts.append(dict(job=j['id'],returncode=r.returncode,argv=argv));(output/'receipts.json').write_text(json.dumps(receipts,indent=2))
  if r.returncode:raise RuntimeError('Reset repair stopped; retain all original data')
 subprocess.run(prefix+['reproductions.phase2_optimization.verify_final_results','--manifest',str(manifest),'--manifest-sha256',digest,'--results',str(output),'--output',str(output/'verification.json')],env=env,check=True)
 write(output/'finished.json',dict(status='ENGINEERING_REPAIR_JOBS_AND_INITIALS_VERIFIED',manifest=str(manifest),manifest_sha256=digest,episodes=100,receipts=receipts,control_implementation_commit='fa787b78c32151c4130b02b9ddd69414db73d020',reset_wrapper_commit='63a1b5b',additional_independent_environments=0))

if __name__=='__main__':main()
