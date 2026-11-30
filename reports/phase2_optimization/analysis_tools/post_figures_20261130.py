"""Wait for verified F analysis, then render derived artifacts without inference."""
from pathlib import Path
import json,os,subprocess,sys,time,hashlib

done=Path('reports/phase2_optimization/post_frozen_20261130a/finished.json')
deadline=time.monotonic()+28800
while not done.exists():
 if time.monotonic()>deadline:raise TimeoutError('No verified analysis completion')
 time.sleep(10)
if json.loads(done.read_text())['status']!='POSTPROCESSING_COMPLETE_REQUIRES_SCIENTIFIC_REVIEW':raise ValueError('Unexpected analysis status')
out=Path('reports/phase2_optimization/final_figures_20261130a');out.mkdir(exist_ok=False)
env=dict(os.environ,PYTHONPATH='.:third_party/rti-locked',MPLCONFIGDIR=str(out/'mpl_cache'))
py=sys.executable;tools=Path('reports/phase2_optimization/analysis_tools');runs='runs/phase2_optimization';frozen=runs+'/F_frozen_20261130a'
jobs=[
 ('merged_metrics',[py,str(tools/'merge_microbench_metrics.py'),'--runs',runs,'--full-metrics','reports/phase2_optimization/final_consolidated_20261130a/benchmark_metrics.csv','--output',str(out/'benchmark_metrics_with_micro.csv')]),
 ('all_measured',[py,'-m','reproductions.phase2_optimization.collect_figures','--census','reports/phase2_optimization/final_census_20261130a/progress.json','--output',str(out/'all_measured')]),
 ('final_missing',[py,'-m','reproductions.phase2_optimization.final_missing_figures','--root',runs,'--output',str(out/'reviewed_panels')]),
 ('actual_budgets',[py,str(tools/'plot_final_afdp_budgets.py'),'--runs',frozen,'--output',str(out/'afdp_actual')]),
 ('paired_trajectories',[py,str(tools/'plot_final_paired_trajectories.py'),'--runs',frozen,'--output',str(out/'paired_trajectories')]),
 ('annotated_video',[py,'-m','reproductions.phase2_optimization.annotate_video_manifest','--manifest','reports/phase2_optimization/video_manifest_verified_metadata_20261129a.json','--output','runs/phase2_optimization/media/annotated_20261130a','--render','--ffmpeg','/usr/bin/ffmpeg'])]
receipts=[]
for name,argv in jobs:
 with (out/(name+'.log')).open('x') as f:r=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT)
 receipts.append(dict(job=name,returncode=r.returncode,argv=argv))
 (out/'receipts.json').write_text(json.dumps(receipts,indent=2))
 # Independent pure-analysis failures must not hide other deliverables.
files=[dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in out.rglob('*') if p.is_file() and 'mpl_cache' not in str(p)]
(out/'finished.json').write_text(json.dumps(dict(status='DERIVED_ARTIFACTS_REQUIRE_REVIEW',all_commands_passed=all(r['returncode']==0 for r in receipts),receipts=receipts,files=files),indent=2))
print('DERIVED_ARTIFACTS_REQUIRE_REVIEW',flush=True)
