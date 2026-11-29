"""Cross-task development queue; all assets byte/SHA gated, no independent seeds."""
import argparse,json,subprocess,sys,os,time,hashlib
from pathlib import Path
from reproductions.phase2_optimization.final_evaluate import sha

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,default=Path('local/phase2_assets'));p.add_argument('--output',type=Path,required=True);p.add_argument('--wait-seconds',type=int,default=43200);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);entries=json.loads((a.assets/'manifest.json').read_text(encoding='utf-8-sig'));deadline=time.time()+a.wait_seconds
 while True:
  missing=[e['name'] for e in entries if not(a.assets/e['name']).is_file() or (a.assets/e['name']).stat().st_size!=e['bytes']]
  if not missing:break
  if time.time()>deadline:raise TimeoutError('Assets incomplete '+str(missing))
  time.sleep(10)
 for e in entries:
  if sha(a.assets/e['name'])!=e['sha256']:raise ValueError('Asset hash mismatch '+e['name'])
 (a.output/'asset_verification.json').write_text(json.dumps(dict(status='VERIFIED',assets=entries),indent=2),encoding='utf-8')
 env=dict(os.environ,PYTHONPATH='third_party/phase2_robo_deps:third_party/phase2_bullet_deps:.:third_party/rti-locked',MUJOCO_GL='egl',CUDA_VISIBLE_DEVICES='0')
 specs=[('blockpush','block-pushing-official.zip',10,4,6,4),('lift','lift_ph_low_dim_abs.hdf5',10,8,6,8),('tool_hang','tool_hang_ph_low_dim_abs.hdf5',20,8,10,8),('transport','transport_ph_low_dim_abs.hdf5',20,8,10,8)]
 receipts=[]
 for task,dataset,n,c,cn,cc in specs:
  for label,nfe,chunk in [('fast',n,c),('candidate',cn,cc)]:
   output=a.output/(task+'_'+label);argv=[sys.executable,'-m','reproductions.phase2_optimization.cross_task_runner','--task',task,'--method','ddim','--checkpoint',str(a.assets/(task+'-train0-ema.ckpt')),'--dataset',str(a.assets/dataset),'--output',str(output),'--episodes','20','--seed-start','28112900','--inference-seed','42','--rollout-batch','2' if task in ('tool_hang','transport') else '10','--device','cuda','--ddim-steps',str(nfe),'--action-chunk',str(chunk)]
   with (a.output/(task+'_'+label+'.log')).open('x',encoding='utf-8') as log:r=subprocess.run(argv,env=env,stdout=log,stderr=subprocess.STDOUT)
   receipts.append(dict(task=task,label=label,argv=argv,returncode=r.returncode,status='PROCESS_EXIT_ZERO_REQUIRES_SUMMARY' if not r.returncode else 'FAILED'));(a.output/'queue_receipts.json').write_text(json.dumps(receipts,indent=2),encoding='utf-8')
if __name__=='__main__':main()
