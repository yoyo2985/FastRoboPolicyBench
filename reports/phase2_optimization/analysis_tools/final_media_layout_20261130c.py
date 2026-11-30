"""Finish visual-QA correction, then hash the final static binary source set."""
import json,os,subprocess,sys
from pathlib import Path
R=Path('reports/phase2_optimization');U=Path('runs/phase2_optimization');out=R/'final_media_layout_20261130c';out.mkdir(exist_ok=False);tools=R/'analysis_tools';py=sys.executable
assert json.loads((R/'post_repair_20261130b/finished.json').read_text())['status']=='REPAIRED_COLLECTION_AND_POSTPROCESSING_COMPLETE_REQUIRES_REVIEW'
env=dict(os.environ,PYTHONPATH='.:third_party/rti-locked');receipts=[]
for name,argv in [
 ('readable_video',[py,str(tools/'annotate_videos_readable.py'),'--manifest',str(R/'video_manifest_verified_metadata_20261129a.json'),'--output',str(U/'media/annotated_20261130c')]),
 ('decode',[py,str(tools/'verify_annotated_videos.py'),'--index',str(U/'media/annotated_20261130c/video_index.json'),'--output',str(R/'final_video_qa_20261130c')]),
 ('snapshot',[py,'-m','reproductions.phase2_optimization.evidence_snapshot','--runs',str(U),'--output',str(R/'final_snapshot_20261130c')])]:
 with (out/(name+'.log')).open('x') as f:r=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT)
 receipts.append(dict(job=name,returncode=r.returncode,argv=argv));(out/'receipts.json').write_text(json.dumps(receipts,indent=2))
 if r.returncode:raise RuntimeError(name)
assert json.loads((R/'final_snapshot_20261130c/snapshot_receipt.json').read_text())['final_usable']
(out/'finished.json').write_text(json.dumps(dict(status='FINAL_MEDIA_DECODE_AND_FULL_HASH_SNAPSHOT_COMPLETE_VISUAL_REVIEW_PENDING',receipts=receipts,earlier_banner_retained='annotated_20261130b',reason='Visual QA found clipped scope text on256px source; measured384px canvas preserves all required metadata and original image; no experimental results changed'),indent=2))
