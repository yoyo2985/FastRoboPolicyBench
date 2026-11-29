"""CPU/read-only environment evidence; imports torch only, not simulators.
No CUDA availability probing, allocations, context initialization or model work.
"""
import argparse,hashlib,importlib.metadata,importlib.util,json,os,subprocess,sys
from pathlib import Path

def command(argv):
 try:
  r=subprocess.run(argv,capture_output=True,text=True,timeout=15,errors='replace');return dict(argv=argv,returncode=r.returncode,stdout=r.stdout.strip(),stderr=r.stderr.strip())
 except Exception as exc:return dict(argv=argv,status='UNAVAILABLE',error=repr(exc))
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def discover(root):
 files=[];skipped=[];errors=[]
 for relative in ('reproductions','scripts/archive','third_party/rti-locked'):
  base=root/relative
  if base.is_symlink():skipped.append(str(base));continue
  if not base.exists():errors.append(dict(path=str(base),error='NOT_PRESENT'));continue
  for directory,dirs,names in os.walk(base,followlinks=False):
   p=Path(directory)
   for name in list(dirs):
    if (p/name).is_symlink():skipped.append(str(p/name));dirs.remove(name)
   for name in names:
    path=p/name
    if path.is_symlink():skipped.append(str(path));continue
    if path.suffix!='.py':continue
    try:files.append(dict(path=str(path.relative_to(root)),bytes=path.stat().st_size,sha256=sha(path)))
    except Exception as exc:errors.append(dict(path=str(path),error=repr(exc)))
 return dict(files=sorted(files,key=lambda x:x['path']),skipped_symlinks=skipped,errors=errors,scope='Project reproductions, scripts/archive, third_party/rti-locked Python source; no symlinks followed')
def capture(root,no_torch=False):
 packages=[];package_errors=[]
 try:
  for d in importlib.metadata.distributions():packages.append(dict(name=d.metadata.get('Name','UNKNOWN'),version=d.version))
 except Exception as exc:package_errors.append(repr(exc))
 sources={}
 for name in ('numpy','diffusers','gym','mujoco','robosuite','torch'):
  try:
   s=importlib.util.find_spec(name);sources[name]=dict(status='FOUND' if s else 'NOT_AVAILABLE',origin=s.origin if s else None,search_locations=list(s.submodule_search_locations or []) if s else [])
  except Exception as exc:sources[name]=dict(status='ERROR',error=repr(exc))
 torch_info=dict(status='SKIPPED_CPU_FIXTURE' if no_torch else 'NOT_AVAILABLE')
 if not no_torch:
  try:
   import torch
   torch_info=dict(status='IMPORTED_NO_GPU_WORK',version=torch.__version__,compiled_cuda=torch.version.cuda,cudnn_version=torch.backends.cudnn.version(),tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,default_dtype=str(torch.get_default_dtype()),gpu_work_executed=False)
  except Exception as exc:torch_info=dict(status='IMPORT_FAILED',error=repr(exc),gpu_work_executed=False)
 return dict(status='ENVIRONMENT_EVIDENCE_REQUIRES_REVIEW',python=dict(version=sys.version,executable=sys.executable,prefix=sys.prefix),packages=sorted(packages,key=lambda x:x['name'].lower()),package_errors=package_errors,pythonpath=os.environ.get('PYTHONPATH',''),selected_environment={k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','MUJOCO_GL','OMP_NUM_THREADS','MKL_NUM_THREADS')},module_sources=sources,torch=torch_info,hardware_driver=command(['nvidia-smi','--query-gpu=index,name,uuid,driver_version,memory.total','--format=csv,noheader']),git_head=command(['git','-C',str(root),'rev-parse','HEAD']),git_status=command(['git','-C',str(root),'status','--short','--untracked-files=no']),source_manifest=discover(root),sensitive_env_excluded=True,scope='Exact invocation import path/default flags. Runner may explicitly override flags; use actual summary/request receipt for effective runtime settings. No simulator import or CUDA workload.')
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--no-torch-fixture',action='store_true');a=p.parse_args();result=capture(a.root.resolve(),a.no_torch_fixture)
 with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
 print(json.dumps(dict(status=result['status'],packages=len(result['packages']),source_files=len(result['source_manifest']['files']),torch_status=result['torch']['status'])))
if __name__=='__main__':main()
