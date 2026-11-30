"""Verify actual deployed source hashes against a local committed code projection."""
import argparse,hashlib,json,subprocess,tarfile
from pathlib import Path

def digest(data):return hashlib.sha256(data).hexdigest()
def blob(commit,path):return subprocess.run(['git','show',commit+':'+path],capture_output=True,check=True).stdout
p=argparse.ArgumentParser();p.add_argument('--environment',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--commit',required=True);p.add_argument('--mapping',type=Path,default=Path('reproductions/phase2_optimization/deployed_core_20261129/origin_mapping.json'));p.add_argument('--output',type=Path,required=True);a=p.parse_args()
environment=json.loads(a.environment.read_text(encoding='utf-8-sig'));mapping=json.loads(a.mapping.read_text(encoding='utf-8-sig'));remap={r['runtime_path']:r['preserved_copy'] for r in mapping['records']};actual={r['path']:r['sha256'] for r in environment['source_manifest']['files']};records=[];failures=[];packaged=set()
with tarfile.open(a.archive) as archive:
 for member in archive.getmembers():
  if not member.isfile() or not member.name.endswith('.py'):continue
  data=archive.extractfile(member).read();expected=digest(data);committed=blob(a.commit,member.name);packaged.add(member.name)
  valid=digest(committed)==expected and actual.get(member.name)==expected
  records.append(dict(runtime_path=member.name,commit_path=member.name,status='EXACT_COMMITTED_BYTES' if valid else 'FAILED',actual_sha256=actual.get(member.name),expected_sha256=expected))
  if not valid:failures.append(member.name)
upstream=[]
for path,actual_hash in sorted(actual.items()):
 if path in packaged:continue
 if path.startswith('third_party/') or path in ('reproductions/train/continue_reflow.py','reproductions/train/train_reflow.py'):
  upstream.append(dict(path=path,sha256=actual_hash,kind='LOCKED_UPSTREAM' if path.startswith('third_party/') else 'PREEXISTING_UNTRACKED_REFLOW_NOT_USED_BY_F'));continue
 committed_path=remap.get(path,path)
 try:
  committed=blob(a.commit,committed_path);local=Path(committed_path).read_bytes();expected=digest(committed)
  if actual_hash==expected:status='EXACT_COMMITTED_BYTES'
  elif digest(local)==actual_hash and committed.replace(b'\r\n',b'\n')==local.replace(b'\r\n',b'\n'):status='EOL_ONLY_REPRESENTATION_DIFFERENCE'
  else:status='FAILED';failures.append(path)
  records.append(dict(runtime_path=path,commit_path=committed_path,status=status,actual_sha256=actual_hash,commit_blob_sha256=expected))
 except Exception as exc:failures.append(path);records.append(dict(runtime_path=path,status='FAILED',error=repr(exc)))
receipt=dict(status='VERIFIED_COMMITTED_DEPLOYMENT_PROJECTION' if not failures and not environment['source_manifest']['errors'] else 'FAILED',code_commit=a.commit,remote_repository_head=environment['git_head'],environment_sha256=digest(a.environment.read_bytes()),archive_sha256=digest(a.archive.read_bytes()),packaged_python_files=len(packaged),records=records,upstream_hash_frozen_separately=upstream,failures=failures,scope='Runtime phase2 Python equals Git archive bytes. Four pre-existing core variants map to preserved committed copies. Other core paths may differ only in recorded line endings; upstream source remains separately hash-frozen. Remote repository HEAD is not asserted equal to the local implementation commit.')
receipt['analysis_code_sha256']=digest(Path(__file__).read_bytes())
with a.output.open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
print(json.dumps({k:receipt[k] for k in ('status','code_commit','packaged_python_files','failures')}))
if receipt['status']=='FAILED':raise SystemExit(1)
