"""Validate a multi-manifest repair collection, then produce auditable artifacts.
Original failed-pair outputs are retained and counted as executed, not accepted.
"""
import csv,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
from reproductions.phase2_optimization.final_evaluate import read,sha,write,validate_job
from reproductions.phase2_optimization.verify_final_results import verify_backend

R=Path('reports/phase2_optimization');U=Path('runs/phase2_optimization')
repair=U/'F_blockpush_reset_repair_20261130b';deadline=time.monotonic()+7200
while not (repair/'finished.json').exists():
 if time.monotonic()>deadline:raise TimeoutError('Repair did not finish; no false completion')
 time.sleep(10)
assert read(repair/'finished.json')['status']=='ENGINEERING_REPAIR_JOBS_AND_INITIALS_VERIFIED'
out=R/'post_repair_20261130b';out.mkdir(exist_ok=False)
parents={k:(R/name) for k,name in [('pusht','frozen_pusht_20261130a.json'),('cross','frozen_cross_20261130a.json'),('repair','frozen_blockpush_reset_repair_20261130b.json')]}
manifests={k:read(p) for k,p in parents.items()};digests={k:sha(p) for k,p in parents.items()}
expected_files={}
for k,m in manifests.items():
 assert m['status']=='FROZEN' and sha(m['registry_path'])==m['registry_sha256']
 for name,h in m['files'].items():
  assert name not in expected_files or expected_files[name]==h
  expected_files[name]=h
for name,h in expected_files.items():assert sha(name)==h,('Source/asset drift',name)
reg=read(manifests['pusht']['registry_path']);assert len({m['registry_sha256'] for m in manifests.values()})==1
original_block={j['id']:j for j in manifests['cross']['jobs'] if j['task']=='blockpush'}
for j in manifests['repair']['jobs']:
 old=original_block[j['id']]
 assert {k:v for k,v in j.items() if k!='argv'}=={k:v for k,v in old.items() if k!='argv'}
 assert j['argv'][2:]==old['argv'][3:] and j['argv'][1].endswith('blockpush_fresh_reset_runner.py')
selected=[]
for k,m in manifests.items():
 for j in m['jobs']:
  if k=='cross' and j['task']=='blockpush':continue
  source=(repair/j['id']) if k=='repair' else (U/'F_frozen_20261130a'/k/j['id'])
  selected.append((k,j,source))
assert len(selected)==16
initials={};records=[];keys=set();accepted=set()
for parent,j,directory in selected:
 cid=validate_job(j,reg);s=read(directory/'summary.json');episodes=read(directory/'episodes.json');receipt=read(directory/'frozen_job_receipt.json')
 assert s['status']=='DONE' and len(episodes)==len(j['environment_seeds'])==s['episodes']
 assert sorted(e['seed'] for e in episodes)==j['environment_seeds']
 for d in (s,receipt):
  assert d['scope']=='INDEPENDENT_FROZEN_TEST' and d['candidate_id']==cid and d['task']==j['task'] and d['job_id']==j['id']
  assert d['manifest_sha256']==digests[parent] and d['registry_sha256']==manifests[parent]['registry_sha256']
 assert s['inference_seed']==j['inference_seed']
 def value(flag):return j['argv'][j['argv'].index(flag)+1]
 assert s['checkpoint_sha256']==expected_files[value('--checkpoint')]
 if j['task']=='pusht':verify_backend(s,j,directory)
 else:
  assert s['num_inference_steps']==int(value('--ddim-steps')) and s['action_chunk']==int(value('--action-chunk')) and s['rollout_batch']==int(value('--rollout-batch'))
 data=read(directory/'initial_observations.json');data=data if isinstance(data,list) else data['records']
 hashes={int(r['seed']):r.get('initial_observation_sha256',r.get('sha256')) for r in data}
 assert len(data)==len(hashes)==len(episodes) and sorted(hashes)==j['environment_seeds'] and all(hashes.values())
 key=(j['task'],j['inference_seed']);assert key not in initials or initials[key]==hashes;initials[key]=hashes
 trace=directory/'trajectories_by_seed.npz'
 if j['task']=='pusht':
  with np.load(trace,allow_pickle=False) as z:
   for e in episodes:
    seed=e['seed'];aa=z[f'seed_{seed}_actions'];ss=z[f'seed_{seed}_states'];rr=z[f'seed_{seed}_rewards'];dd=z[f'seed_{seed}_terminations']
    assert len(ss)==len(aa)+1 and len(aa)==len(rr)==len(dd)==e['steps'] and all(np.isfinite(v).all() for v in (aa,ss,rr))
 if parent=='repair':
  reset=read(directory/'reset_repair_receipt.json')['resets'];assert len(reset)==50
  assert all(r['fresh_instance'] and r['inference_rng_preserved'] and r['initial_observation_sha256']==hashes[r['seed']] for r in reset)
 for e in episodes:
  key=(j['task'],cid,j['inference_seed'],e['seed']);assert key not in keys;keys.add(key)
 accepted.add(str(directory.relative_to(U)))
 records.append(dict(parent_manifest=str(parents[parent]),parent_manifest_sha256=digests[parent],task=j['task'],candidate_id=cid,inference_seed=j['inference_seed'],job_id=j['id'],source_directory=str(directory),episodes=len(episodes),source_files={str(p):sha(p) for p in directory.iterdir() if p.is_file()}))
assert len(keys)==1200 and {task:sum(r['episodes'] for r in records if r['task']==task) for task in {r['task'] for r in records}}==dict(pusht=800,blockpush=100,lift=100,tool_hang=100,transport=100)
rejected={str((U/'F_frozen_20261130a/cross'/j).relative_to(U)) for j in original_block}
collection=R/'final_verified_collection_20261130b';collection.mkdir(exist_ok=False)
for parent,j,directory in selected:shutil.copytree(directory,collection/('pusht' if j['task']=='pusht' else 'cross')/j['id'])
verification=dict(status='VERIFIED_MULTI_MANIFEST_ENGINEERING_REPAIR_COLLECTION',accepted_episodes=1200,original_executed_F_episodes=1200,repair_executed_episodes=100,rejected_original_pair_episodes=100,additional_independent_environment_scenes=0,rejected_original_run_ids=sorted(rejected),records=records,initial_equality_scope='Exact initial observable hashes; not full physical simulator serialization',repair_scope='BlockPush native reset isolation only; same pretest candidate, seeds, weights, budgets, backend and decision rules')
write(collection/'verification.json',verification)
env=dict(os.environ,PYTHONPATH='.:third_party/rti-locked',MPLCONFIGDIR=str(out/'mpl_cache'));py=sys.executable;prefix=[py,'-u','-m'];tools=R/'analysis_tools';receipts=[]
def run(name,argv):
 with (out/(name+'.log')).open('x') as f:r=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT)
 receipts.append(dict(job=name,returncode=r.returncode,argv=argv));(out/'receipts.json').write_text(json.dumps(receipts,indent=2))
 if r.returncode:raise RuntimeError('Postprocessing stopped, all raw results retained: '+name)
for ref in ['fast20','dp100']:
 run('statistics_pusht_'+ref,prefix+['reproductions.phase2_optimization.final_statistics',str(collection/'pusht'),'--output',str(U/'F_analysis_20261130b'/('pusht_vs_'+ref)),'--reference',ref,'--task','pusht','--expected-environments','100','--expected-inference-seeds','42,123','--cluster-block-size','10'])
for task in ['blockpush','lift','tool_hang','transport']:
 run('statistics_'+task,prefix+['reproductions.phase2_optimization.final_statistics',str(collection/'cross'),'--output',str(U/'F_analysis_20261130b'/task),'--reference','fast_baseline','--task',task,'--expected-environments','50','--expected-inference-seeds','42','--cluster-block-size','1'])
run('descriptive_metrics',[py,str(tools/'summarize_frozen_metrics.py'),'--root',str(collection),'--output',str(R/'final_metrics_20261130b')])
run('census',prefix+['reproductions.phase2_optimization.update_status','--runs',str(U),'--output',str(R/'final_census_20261130b')])
raw=R/'final_consolidated_raw_20261130b';run('raw_consolidation',prefix+['reproductions.phase2_optimization.consolidate','--runs',str(U),'--output',str(raw)])
derived=R/'final_consolidated_20261130b';derived.mkdir(exist_ok=False);counts={}
for path in raw.glob('*.csv'):
 with path.open() as f:reader=csv.DictReader(f);fields=list(reader.fieldnames);rows=list(reader)
 fields+=['independent_pairing_status']
 for r in rows:
  rid=r.get('run_id');r['independent_pairing_status']='REJECTED_INITIAL_RESET_DRIFT' if rid in rejected else ('APPROVED_FROZEN_COLLECTION' if rid in accepted else ('APPROVED_FROZEN_STATISTICS' if 'F_analysis_20261130b' in r.get('source','') else 'DEVELOPMENT_OR_NOT_APPLICABLE'))
  if path.stem=='training_costs' and r.get('resume_from') in ('','None','null'):
   r['incremental_training_seconds']=r['reported_training_seconds'];r['training_loop_gpu_hours']=float(r['reported_training_seconds'])/3600
 with (derived/path.name).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 counts[path.stem]=len(rows)
 if path.stem=='episodes':
  assert len(rows)==5388 and sum(r['independent_pairing_status']=='APPROVED_FROZEN_COLLECTION' for r in rows)==1200 and sum(r['independent_pairing_status']=='REJECTED_INITIAL_RESET_DRIFT' for r in rows)==100
write(derived/'consolidation_receipt.json',dict(status='DERIVED_WITH_PAIRING_VALIDITY',raw_receipt=read(raw/'consolidation_receipt.json'),row_counts=counts,actual_executed_full_episodes=5388,development_episodes=4088,accepted_frozen_episodes=1200,rejected_original_pair_episodes=100,source_files={str(p):sha(p) for p in raw.iterdir() if p.is_file()},training_cost_rule='Normalize literal None resume marker; recorded loop time, no kernel or total-project claim'))
fig=R/'final_figures_20261130b';fig.mkdir(exist_ok=False)
run('merged_microbench',[py,str(tools/'merge_microbench_metrics.py'),'--runs',str(U),'--full-metrics',str(derived/'benchmark_metrics.csv'),'--output',str(fig/'benchmark_metrics_with_micro.csv')])
census=read(R/'final_census_20261130b/progress.json');census['completed']=[r for r in census['completed'] if str(Path(r['path']).parent.relative_to(U)) not in rejected];census['excluded_rejected_initial_reset_run_ids']=sorted(rejected);census['status']='PLOT_CENSUS_EXCLUDING_FAILED_PAIRING';census['completed_full_episodes']=sum(r['episodes'] for r in census['completed']);census['completed_full_runs']=len(census['completed']);write(out/'plot_census.json',census)
run('all_measured_figures',prefix+['reproductions.phase2_optimization.collect_figures','--census',str(out/'plot_census.json'),'--output',str(fig/'all_measured')])
run('cross_heatmap',prefix+['reproductions.phase2_optimization.final_missing_figures','--root',str(collection),'--output',str(fig/'cross_reviewed')])
run('actual_budgets',[py,str(tools/'plot_final_afdp_budgets.py'),'--runs',str(collection),'--output',str(fig/'afdp_actual')])
run('paired_trajectories',[py,str(tools/'plot_final_paired_trajectories.py'),'--runs',str(collection),'--output',str(fig/'paired_trajectories')])
videos=U/'media/annotated_20261130b'
run('annotated_video',prefix+['reproductions.phase2_optimization.annotate_video_manifest','--manifest',str(R/'video_manifest_verified_metadata_20261129a.json'),'--output',str(videos),'--render','--ffmpeg','/usr/bin/ffmpeg'])
run('video_decode',[py,str(tools/'verify_annotated_videos.py'),'--index',str(videos/'video_index.json'),'--output',str(R/'final_video_qa_20261130b')])
run('full_hash_snapshot',prefix+['reproductions.phase2_optimization.evidence_snapshot','--runs',str(U),'--output',str(R/'final_snapshot_20261130b')])
assert read(R/'final_snapshot_20261130b/snapshot_receipt.json')['final_usable']
write(out/'finished.json',dict(status='REPAIRED_COLLECTION_AND_POSTPROCESSING_COMPLETE_REQUIRES_REVIEW',verification=str(collection/'verification.json'),receipts=receipts,actual_executed_full_episodes=5388,accepted_frozen_episodes=1200,rejected_original_pair_episodes=100))
print('REPAIRED_COLLECTION_AND_POSTPROCESSING_COMPLETE_REQUIRES_REVIEW',flush=True)
