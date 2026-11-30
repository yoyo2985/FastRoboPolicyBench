"""Resume only rendering after the scientific collection and statistics passed."""
import json,os,subprocess,sys
from pathlib import Path
from reproductions.phase2_optimization.final_evaluate import read,write,sha
R=Path('reports/phase2_optimization');U=Path('runs/phase2_optimization');collection=R/'final_verified_collection_20261130b'
assert read(collection/'verification.json')['status']=='VERIFIED_MULTI_MANIFEST_ENGINEERING_REPAIR_COLLECTION'
base=R/'post_repair_20261130b';out=base/'resume_artifacts_20261130c';out.mkdir(exist_ok=False);fig=R/'final_figures_20261130b';tools=R/'analysis_tools';py=sys.executable;prefix=[py,'-u','-m'];receipts=[]
c=read(base/'plot_census.json');c['budget_actual']={k:sum(r['episodes'] for r in c['completed'] if r['direction']==k) for k in c['budget_actual']};c.update(status='REVIEWED_PLOT_CENSUS_EXCLUDING_REJECTED_PAIRING',actual_executed_episodes_unfiltered=5388,scope='5288 approved or development episodes plotted;100 rejected original BlockPush episodes preserved in raw census and CSV');write(out/'plot_census_reviewed.json',c)
env=dict(os.environ,PYTHONPATH='.:third_party/rti-locked',MPLCONFIGDIR=str(out/'mpl_cache'))
def run(name,argv):
 with (out/(name+'.log')).open('x') as f:r=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT)
 receipts.append(dict(job=name,returncode=r.returncode,argv=argv));(out/'receipts.json').write_text(json.dumps(receipts,indent=2))
 if r.returncode:raise RuntimeError('Artifact resume stopped: '+name)
run('all_measured_figures_compat',[py,str(tools/'collect_figures_compat.py'),'--census',str(out/'plot_census_reviewed.json'),'--output',str(fig/'all_measured_compat')])
run('cross_heatmap',prefix+['reproductions.phase2_optimization.final_missing_figures','--root',str(collection),'--output',str(fig/'cross_reviewed')])
run('actual_budgets',[py,str(tools/'plot_final_afdp_budgets.py'),'--runs',str(collection),'--output',str(fig/'afdp_actual')])
run('paired_trajectories',[py,str(tools/'plot_final_paired_trajectories.py'),'--runs',str(collection),'--output',str(fig/'paired_trajectories')])
videos=U/'media/annotated_20261130b'
run('annotated_video',prefix+['reproductions.phase2_optimization.annotate_video_manifest','--manifest',str(R/'video_manifest_verified_metadata_20261129a.json'),'--output',str(videos),'--render','--ffmpeg','/usr/bin/ffmpeg'])
run('video_decode',[py,str(tools/'verify_annotated_videos.py'),'--index',str(videos/'video_index.json'),'--output',str(R/'final_video_qa_20261130b')])
run('full_hash_snapshot',prefix+['reproductions.phase2_optimization.evidence_snapshot','--runs',str(U),'--output',str(R/'final_snapshot_20261130b')])
assert read(R/'final_snapshot_20261130b/snapshot_receipt.json')['final_usable']
write(base/'finished.json',dict(status='REPAIRED_COLLECTION_AND_POSTPROCESSING_COMPLETE_REQUIRES_REVIEW',verification=str(collection/'verification.json'),prior_receipts_sha256=sha(base/'receipts.json'),resume_receipts=receipts,superseded_rendering_failure='Matplotlib renamed boxplot labels keyword; compatibility-only rendering shim, scientific arrays unchanged',actual_executed_full_episodes=5388,accepted_frozen_episodes=1200,rejected_original_pair_episodes=100))
print('REPAIRED_COLLECTION_AND_POSTPROCESSING_COMPLETE_REQUIRES_REVIEW',flush=True)
