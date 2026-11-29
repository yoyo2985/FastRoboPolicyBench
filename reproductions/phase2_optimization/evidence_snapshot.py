"""Read-only phase2 evidence snapshot, relative runs paths, no symlink traversal.
Intermediate --skip-binary-hashes explicitly leaves binary SHA blank; final
snapshots must omit that switch. Raw binary evidence always remains at source.
"""
import argparse,csv,hashlib,json,os,tarfile
from pathlib import Path
from datetime import datetime,timezone
TEXT={'.json','.csv','.jsonl','.log','.md','.yaml','.yml'}
IMAGES={'.png','.svg'}

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def snapshot(root,output,skip_binary_hashes=False):
 root=root.resolve()
 if root.name!='phase2_optimization' or root.parent.name!='runs':raise ValueError('Source must be runs/phase2_optimization, never reports')
 output=output.resolve()
 if output==root or root in output.parents:raise ValueError('Output must be outside source tree')
 output.mkdir(parents=True,exist_ok=False);rows=[];skipped=[];archive=output/'evidence.tar.gz'
 with tarfile.open(archive,'x:gz',dereference=False) as tar:
  for directory,dirs,files in os.walk(root,followlinks=False):
   base=Path(directory)
   for name in list(dirs):
    if (base/name).is_symlink():skipped.append(str((base/name).relative_to(root)));dirs.remove(name)
   for name in sorted(files):
    path=base/name;relative=path.relative_to(root);arcname=Path('runs/phase2_optimization')/relative
    if path.is_symlink():skipped.append(str(relative));continue
    before=path.stat();included=path.suffix.lower() in TEXT|IMAGES;hash_skipped=skip_binary_hashes and not included
    digest='' if hash_skipped else sha(path)
    if included:tar.add(path,arcname=arcname.as_posix(),recursive=False)
    after=path.stat();stable=(before.st_size==after.st_size and before.st_mtime_ns==after.st_mtime_ns)
    rows.append(dict(path=arcname.as_posix(),bytes=after.st_size,sha256=digest,hash_status='SKIPPED_INTERMEDIATE_BINARY' if hash_skipped else 'HASHED',included_in_text_archive=included,stable_during_capture=stable,mtime_ns=after.st_mtime_ns))
 with (output/'inventory.csv').open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['path','bytes','sha256','hash_status','included_in_text_archive','stable_during_capture','mtime_ns']);w.writeheader();w.writerows(rows)
 receipt=dict(status='INTERMEDIATE_SNAPSHOT' if skip_binary_hashes else 'FULL_HASH_SNAPSHOT',captured_utc=datetime.now(timezone.utc).isoformat(),source_root=str(root),archive_sha256=sha(archive),inventory_sha256=sha(output/'inventory.csv'),files=len(rows),archived_files=sum(r['included_in_text_archive'] for r in rows),skipped_symlinks=skipped,changed_during_capture=[r['path'] for r in rows if not r['stable_during_capture']],source_mutated=False,binary_source_preserved=True,final_usable=not skip_binary_hashes and all(r['stable_during_capture'] for r in rows),scope='Per-file best-effort capture, not filesystem atomic snapshot. Stop writers before final verification.')
 with (output/'snapshot_receipt.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
 return receipt

def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--skip-binary-hashes',action='store_true');a=p.parse_args();print(json.dumps(snapshot(a.runs,a.output,a.skip_binary_hashes),indent=2))
if __name__=='__main__':main()
