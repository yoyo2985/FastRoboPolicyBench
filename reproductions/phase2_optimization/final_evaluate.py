"""Freeze explicitly selected candidates and execute hash-gated independent jobs.
No candidate selection is performed here. Registry sealing requires separate audit evidence.
"""
import argparse,hashlib,json,subprocess,sys,datetime
from pathlib import Path

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path,value):
 with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)

def validate_job(j,reg):
 task=j['task'];expected=reg.get('tasks',{}).get(task)
 if expected is None:expected=dict(environment_seeds=reg['pusht_environment_seeds'] if task=='pusht' else reg['cross_task_environment_seeds'],inference_seeds=reg['inference_seeds'] if task=='pusht' else [42])
 seeds=j['environment_seeds'];argv=j['argv']
 if seeds!=expected['environment_seeds'] or j['inference_seed'] not in expected['inference_seeds']:raise ValueError('Job outside registered seeds')
 if not isinstance(argv,list):raise ValueError('Require argv list')
 def value(flag):
  if argv.count(flag)!=1:raise ValueError('Missing/duplicate '+flag)
  return argv[argv.index(flag)+1]
 if seeds!=list(range(int(value('--seed-start')),int(value('--seed-start'))+int(value('--episodes')))) or int(value('--inference-seed'))!=j['inference_seed']:raise ValueError('CLI seeds differ from registry')
 if '--task' in argv and value('--task')!=task:raise ValueError('CLI task mismatch')
 cid=j.get('candidate_id',j.get('candidate',{}).get('id'))
 if not cid:raise ValueError('Explicit candidate_id required, independent of inference job id')
 return cid

def main():
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True)
 f=sub.add_parser('freeze');f.add_argument('--selection',type=Path,required=True);f.add_argument('--registry',type=Path,required=True);f.add_argument('--output',type=Path,required=True);f.add_argument('--code-commit',required=True)
 r=sub.add_parser('run');r.add_argument('--manifest',type=Path,required=True);r.add_argument('--manifest-sha256',required=True);r.add_argument('--job',required=True);r.add_argument('--output',type=Path,required=True);r.add_argument('--dry-run',action='store_true')
 a=p.parse_args()
 if a.mode=='freeze':
  reg=read(a.registry);selection=read(a.selection)
  if reg.get('status')!='SEALED':raise ValueError('Independent registry not SEALED')
  if 'audit_evidence' in reg:
   audit=Path(reg['audit_evidence'])
   if sha(audit)!=reg['audit_sha256'] or read(audit).get('status')!='VERIFIED':raise ValueError('Seed audit absent or modified')
  elif reg.get('collisions')!=[] or reg.get('unreadable')!=[] or reg.get('scanned_text_files',0)<=0:
   raise ValueError('Self-contained seed audit missing or failed')
  if selection.get('status')!='DEVELOPMENT_SELECTION_FINAL':raise ValueError('Selection not explicitly final')
  jobs=selection['jobs'];ids=[j['id'] for j in jobs]
  if len(ids)!=len(set(ids)):raise ValueError('Duplicate job id')
  for j in jobs:
   task=j['task'];expected=reg.get('tasks',{}).get(task)
   if expected is None:expected=dict(environment_seeds=reg['pusht_environment_seeds'] if task=='pusht' else reg['cross_task_environment_seeds'],inference_seeds=reg['inference_seeds'] if task=='pusht' else [42])
   if j['inference_seed'] not in expected['inference_seeds']:raise ValueError('Unregistered inference seed')
   if j['environment_seeds']!=expected['environment_seeds']:raise ValueError('Job seeds differ from sealed task scope')
   if not isinstance(j['argv'],list) or not j['argv']:raise ValueError('Require structured command argv')
  grouped={}
  for j in jobs:
   cid=validate_job(j,reg);grouped.setdefault((j['task'],cid),[]).append(j['inference_seed'])
  for (task,cid),inferences in grouped.items():
   expected_inferences=reg.get('tasks',{}).get(task,{}).get('inference_seeds',reg['inference_seeds'] if task=='pusht' else [42])
   if sorted(inferences)!=sorted(expected_inferences):raise ValueError('Incomplete/duplicate candidate inference matrix '+str((task,cid)))
  counts={task:len({cid for t,cid in grouped if t==task}) for task,cid in grouped}
  expected_counts=selection.get('expected_candidate_counts',{})
  amended=any(expected_counts.get(task,4 if task=='pusht' else 2)!=(4 if task=='pusht' else 2) for task in counts)
  budget_path=None
  if amended:
   budget_path=selection.get('budget_change_record')
   if not budget_path or sha(budget_path)!=selection.get('budget_change_record_sha256'):raise ValueError('Nondefault candidate matrix requires hash-bound pretest budget amendment')
   amendment=read(budget_path)
   if amendment.get('status')!='PRETEST_BUDGET_AMENDMENT' or amendment.get('expected_candidate_counts')!=expected_counts:raise ValueError('Budget amendment does not match declared candidate matrix')
  if any(count!=expected_counts.get(task,4 if task=='pusht' else 2) for task,count in counts.items()):raise ValueError('Final matrix candidate coverage differs from explicit/default budget')
  files=set(selection['source_files']+selection['asset_files'])
  if budget_path:files.add(budget_path)
  protocol_path=selection.get('analysis_protocol_record')
  if protocol_path:
   if sha(protocol_path)!=selection.get('analysis_protocol_record_sha256'):raise ValueError('Analysis protocol record hash differs')
   if read(protocol_path).get('status')!='PRETEST_ANALYSIS_AMENDMENT' or read(protocol_path).get('independent_test_opened') is not False:raise ValueError('Analysis protocol was not recorded before test')
   files.add(protocol_path)
  result=dict(status='FROZEN',frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),code_commit=a.code_commit,registry_path=str(a.registry),registry_sha256=sha(a.registry),selection_path=str(a.selection),selection_sha256=sha(a.selection),files={str(x):sha(x) for x in sorted(files)},jobs=jobs,expected_candidate_counts={task:expected_counts.get(task,4 if task=='pusht' else 2) for task in counts},budget_change_record=budget_path,noninferiority_margin=-.05,primary_metric='paired_success_rate_difference',bootstrap_unit='environment_cluster_retaining_inference_seeds')
  if protocol_path:result.update(analysis_protocol_record=protocol_path,analysis_protocol_record_sha256=sha(protocol_path),analysis_protocol=read(protocol_path))
  write(a.output,result);print(sha(a.output));return
 if sha(a.manifest)!=a.manifest_sha256:raise ValueError('Frozen manifest changed')
 m=read(a.manifest)
 if m['status']!='FROZEN' or sha(m['registry_path'])!=m['registry_sha256']:raise ValueError('Frozen registry changed')
 for path,expected in m['files'].items():
  if sha(path)!=expected:raise ValueError('Frozen source/asset drift '+path)
 matches=[j for j in m['jobs'] if j['id']==a.job]
 if len(matches)!=1:raise ValueError('Unknown/duplicate frozen job')
 job=matches[0];candidate_id=validate_job(job,read(m['registry_path']));argv=[x.replace('{OUTPUT}',str(a.output)).replace('{PYTHON}',sys.executable) for x in job['argv']]
 if a.output.exists():raise FileExistsError(a.output)
 if a.dry_run:print(json.dumps(argv));return
 a.output.parent.mkdir(parents=True,exist_ok=True)
 launch=a.output.with_suffix('.launch.json');write(launch,dict(status='STARTED',manifest_sha256=a.manifest_sha256,job=job,argv=argv))
 with a.output.with_suffix('.log').open('x') as log:
  result=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT)
 if result.returncode:raise RuntimeError('Job failed; original launch/log retained')
 summaries=list(a.output.glob('summary.json'))+list(a.output.glob('statistics/summary.json'))
 if len(summaries)!=1:raise ValueError('Expected one actual outcome summary')
 summary=summaries[0];d=read(summary)
 receipt=dict(candidate_id=candidate_id,task=job['task'],job_id=job['id'],scope='INDEPENDENT_FROZEN_TEST',manifest_sha256=a.manifest_sha256,registry_sha256=m['registry_sha256'],argv=argv)
 d.update(receipt);summary.write_text(json.dumps(d,indent=2),encoding='utf-8')
 write(a.output/'frozen_job_receipt.json',receipt)
 write(a.output.with_suffix('.completion.json'),dict(status='PROCESS_EXIT_ZERO_REQUIRES_RESULT_VERIFICATION',returncode=0,manifest_sha256=a.manifest_sha256))
if __name__=='__main__':main()
