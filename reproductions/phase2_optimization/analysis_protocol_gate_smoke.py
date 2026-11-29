"""CPU fixture: the pretest analysis rule must be hash-bound to execution."""
import json,subprocess,sys,tempfile
from pathlib import Path
from reproductions.phase2_optimization.final_evaluate import sha

def main():
 with tempfile.TemporaryDirectory(dir='runs') as temporary:
  root=Path(temporary);registry=root/'registry.json';protocol=root/'protocol.json';selection=root/'selection.json';manifest=root/'manifest.json'
  registry.write_text(json.dumps(dict(status='SEALED',pusht_environment_seeds=[39112800],cross_task_environment_seeds=[39113000],inference_seeds=[42,123],collisions=[],unreadable=[],scanned_text_files=1)))
  protocol.write_text(json.dumps(dict(status='PRETEST_ANALYSIS_AMENDMENT',independent_test_opened=False,block_size=10)))
  jobs=[]
  for candidate in range(4):
   for inference in (42,123):
    jobs.append(dict(id=f'candidate{candidate}_{inference}',candidate_id=f'candidate{candidate}',task='pusht',inference_seed=inference,environment_seeds=[39112800],argv=['{PYTHON}','fixture_only','--output','{OUTPUT}','--episodes','1','--seed-start','39112800','--inference-seed',str(inference)]))
  selection.write_text(json.dumps(dict(status='DEVELOPMENT_SELECTION_FINAL',jobs=jobs,source_files=[],asset_files=[],analysis_protocol_record=str(protocol),analysis_protocol_record_sha256=sha(protocol))))
  prefix=[sys.executable,'-m','reproductions.phase2_optimization.final_evaluate']
  subprocess.run(prefix+['freeze','--selection',str(selection),'--registry',str(registry),'--output',str(manifest),'--code-commit','CPU_FIXTURE_ONLY'],check=True,capture_output=True)
  result=json.loads(manifest.read_text());assert result['files'][str(protocol)]==sha(protocol) and result['analysis_protocol']['block_size']==10
  protocol.write_text(json.dumps(dict(status='PRETEST_ANALYSIS_AMENDMENT',independent_test_opened=False,block_size=1)))
  rejected=subprocess.run(prefix+['run','--manifest',str(manifest),'--manifest-sha256',sha(manifest),'--job',jobs[0]['id'],'--output',str(root/'never_created'),'--dry-run'],capture_output=True)
  assert rejected.returncode and not (root/'never_created').exists()
 print('PRETEST_ANALYSIS_RULE_HASH_BINDING_PASSED; no scientific episodes')

if __name__=='__main__':main()
