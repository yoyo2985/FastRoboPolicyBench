"""Additional historical seed audit; never modifies sealed proposed seeds."""
import argparse,json,re,zipfile,hashlib
from pathlib import Path
import numpy as np
PAT=re.compile(rb'(?<![0-9])(?:391128[0-9]{2}|391130[0-4][0-9])(?![0-9])')
SUFFIX={'.json','.jsonl','.csv','.yaml','.yml','.md','.txt','.py','.sh'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--output',type=Path,required=True);p.add_argument('--top-archives',type=Path);a=p.parse_args();collisions=[];unreadable=[];scanned=[];npz=[];seen=set()
 def check(content,name):
  scanned.append(name)
  if PAT.search(content):collisions.append(name)
 def archive(path):
  try:
   with zipfile.ZipFile(path) as z:
    for name in z.namelist():
     if Path(name).suffix.lower() in SUFFIX:check(z.read(name),str(path)+'::'+name)
  except Exception as e:unreadable.append(dict(path=str(path),error=repr(e)))
 paths=[]
 for base in ('docs','reports','records','runs','local/archives'):
  paths.extend((a.root/base).rglob('*'))
 if a.top_archives:paths.extend(a.top_archives.glob('*.zip'))
 for path in paths:
  if not path.is_file() or path.resolve() in seen or 'phase2_optimization' in path.parts:continue
  seen.add(path.resolve())
  try:
   if path.suffix.lower() in SUFFIX:check(path.read_bytes(),str(path))
   elif path.suffix.lower()=='.zip':archive(path)
   elif path.suffix.lower()=='.npz':
    with np.load(path,allow_pickle=False) as z:
     keys=[key for key in z.files if 'seed' in key.lower()]
     for key in keys:
      values=np.asarray(z[key]);npz.append(dict(path=str(path),key=key,shape=list(values.shape)))
      check(str(values.tolist()).encode(),str(path)+'::'+key)
  except Exception as e:unreadable.append(dict(path=str(path),error=repr(e)))
 result=dict(status='VERIFIED_SCOPED_AUDIT' if not collisions and not unreadable else 'PARTIAL_OR_COLLISION',scanned_text_or_seed_members=len(scanned),npz_seed_members=npz,collisions=collisions,unreadable=unreadable,scope='Historical docs/reports/records/runs and archive text; excludes all phase2 proposals/results; NPZ only named seed members; no claim about arbitrary binary-encoded seeds',root=str(a.root),sources=scanned,proposed_ranges=[[39112800,39112899],[39113000,39113049]])
 with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
 print(json.dumps({k:result[k] for k in ('status','scanned_text_or_seed_members','collisions','unreadable')},ensure_ascii=False))
if __name__=='__main__':main()
