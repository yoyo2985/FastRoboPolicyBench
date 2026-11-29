"""Execute already frozen manifests serially. Never selects or freezes policies."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from reproductions.phase2_optimization.final_evaluate import read,sha,write

def main():
 p=argparse.ArgumentParser();p.add_argument('--pusht-manifest',type=Path,required=True);p.add_argument('--pusht-sha256',required=True);p.add_argument('--cross-manifest',type=Path,required=True);p.add_argument('--cross-sha256',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 scopes=[('pusht',a.pusht_manifest,a.pusht_sha256),('cross',a.cross_manifest,a.cross_sha256)]
 for scope,path,digest in scopes:
  if sha(path)!=digest:raise ValueError('Manifest mismatch '+scope)
 a.output.mkdir(parents=True,exist_ok=False);receipts=[]
 for scope,path,digest in scopes:
  manifest=read(path);directory=a.output/scope;directory.mkdir()
  pythonpath='.:third_party/rti-locked'
  if scope=='cross':pythonpath='third_party/phase2_robo_deps:third_party/phase2_bullet_deps:'+pythonpath
  env=dict(os.environ,PYTHONPATH=pythonpath,CUDA_VISIBLE_DEVICES='0',MUJOCO_GL='egl',MPLCONFIGDIR=str(a.output/'mpl_cache'))
  for job in manifest['jobs']:
   argv=[sys.executable,'-u','-m','reproductions.phase2_optimization.final_evaluate','run','--manifest',str(path),'--manifest-sha256',digest,'--job',job['id'],'--output',str(directory/job['id'])]
   with (directory/(job['id']+'.driver.log')).open('x') as log:r=subprocess.run(argv,env=env,stdout=log,stderr=subprocess.STDOUT)
   receipts.append(dict(scope=scope,job_id=job['id'],returncode=r.returncode,argv=argv))
   (a.output/'receipts.json').write_text(json.dumps(receipts,indent=2))
   if r.returncode:raise RuntimeError('Frozen job failed; retain artifacts and review '+job['id'])
  argv=[sys.executable,'-u','-m','reproductions.phase2_optimization.verify_final_results','--manifest',str(path),'--manifest-sha256',digest,'--results',str(directory),'--output',str(a.output/(scope+'_verification.json'))]
  with (a.output/(scope+'_verification.log')).open('x') as log:r=subprocess.run(argv,env=env,stdout=log,stderr=subprocess.STDOUT)
  if r.returncode:raise RuntimeError('Frozen result verification failed '+scope)
 write(a.output/'finished.json',dict(status='ALL_FROZEN_JOBS_AND_COVERAGE_VERIFIED',receipts=receipts,manifests=[dict(scope=s,path=str(p),sha256=h) for s,p,h in scopes]))

if __name__=='__main__':main()
