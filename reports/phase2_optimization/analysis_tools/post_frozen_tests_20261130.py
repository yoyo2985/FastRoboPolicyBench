"""Postprocess only fully verified frozen tests. Never changes selected policies."""
import json,os,subprocess,sys,time
from pathlib import Path

root=Path('runs/phase2_optimization/F_frozen_20261130a');deadline=time.monotonic()+28800
while not (root/'finished.json').exists():
 if time.monotonic()>deadline:raise TimeoutError('Frozen tests not complete; no analysis claim')
 time.sleep(10)
completion=json.loads((root/'finished.json').read_text())
if completion['status']!='ALL_FROZEN_JOBS_AND_COVERAGE_VERIFIED':raise ValueError('Frozen coverage not verified')
for scope,n in [('pusht',800),('cross',400)]:
 receipt=json.loads((root/(scope+'_verification.json')).read_text())
 if receipt['status']!='VERIFIED' or receipt['episodes']!=n:raise ValueError('Coverage mismatch '+scope)
out=Path('reports/phase2_optimization/post_frozen_20261130a');out.mkdir(exist_ok=False)
env=dict(os.environ,PYTHONPATH='.:third_party/rti-locked',MPLCONFIGDIR=str(out/'mpl_cache'));prefix=[sys.executable,'-u','-m'];jobs=[]
for reference in ['fast20','dp100']:
 jobs.append(('statistics_pusht_'+reference,prefix+['reproductions.phase2_optimization.final_statistics',str(root/'pusht'),'--output','runs/phase2_optimization/F_analysis_20261130a/pusht_vs_'+reference,'--task','pusht','--reference',reference,'--expected-environments','100','--expected-inference-seeds','42,123','--cluster-block-size','10']))
for task in ['blockpush','lift','tool_hang','transport']:
 jobs.append(('statistics_'+task,prefix+['reproductions.phase2_optimization.final_statistics',str(root/'cross'),'--output','runs/phase2_optimization/F_analysis_20261130a/'+task,'--task',task,'--reference','fast_baseline','--expected-environments','50','--expected-inference-seeds','42','--cluster-block-size','1']))
jobs.extend([
 ('census',prefix+['reproductions.phase2_optimization.update_status','--runs','runs/phase2_optimization','--output','reports/phase2_optimization/final_census_20261130a']),
 ('consolidation',prefix+['reproductions.phase2_optimization.consolidate','--runs','runs/phase2_optimization','--output','reports/phase2_optimization/final_consolidated_20261130a']),
 ('full_hash_snapshot',prefix+['reproductions.phase2_optimization.evidence_snapshot','--runs','runs/phase2_optimization','--output','reports/phase2_optimization/final_snapshot_20261130a'])])
receipts=[]
for name,argv in jobs:
 with (out/(name+'.log')).open('x') as log:result=subprocess.run(argv,env=env,stdout=log,stderr=subprocess.STDOUT)
 receipts.append(dict(job=name,returncode=result.returncode,argv=argv));(out/'receipts.json').write_text(json.dumps(receipts,indent=2))
 if result.returncode:raise RuntimeError('Postprocessing stopped, raw results retained: '+name)
(out/'finished.json').write_text(json.dumps(dict(status='POSTPROCESSING_COMPLETE_REQUIRES_SCIENTIFIC_REVIEW',receipts=receipts),indent=2))
