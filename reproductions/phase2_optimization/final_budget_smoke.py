"""CPU-only fixture: seed mismatch rejection and candidate provenance preservation."""
import tempfile,json,subprocess,sys
from pathlib import Path
from reproductions.phase2_optimization.final_evaluate import validate_job,sha

def main():
 with tempfile.TemporaryDirectory(dir='runs') as temp:
  r=Path(temp);reg=dict(status='SEALED',pusht_environment_seeds=[39112800,39112801],cross_task_environment_seeds=[39113000],inference_seeds=[42,123],collisions=[],unreadable=[],scanned_text_files=1);rp=r/'registry.json';rp.write_text(json.dumps(reg))
  fixture=r/'fixture.py';fixture.write_text("import sys,json;from pathlib import Path;p=Path(sys.argv[sys.argv.index('--output')+1]);p.mkdir();(p/'summary.json').write_text(json.dumps(dict(status='DONE',success_count=1,mean_score=.25,episodes=2)))")
  job=dict(id='ddim10_infer42',candidate_id='ddim10',task='pusht',inference_seed=42,environment_seeds=reg['pusht_environment_seeds'],argv=['{PYTHON}',str(fixture),'--output','{OUTPUT}','--seed-start','39112800','--episodes','2','--inference-seed','42'])
  validate_job(job,reg);bad=dict(job,argv=job['argv'][:-1]+['123'])
  try:validate_job(bad,reg)
  except ValueError:pass
  else:raise AssertionError('Mismatched CLI inference seed accepted')
  jobs=[]
  for c in range(5):
   for inf in (42,123):
    jj=dict(job,id='candidate'+str(c)+'_infer'+str(inf),candidate_id='ddim10' if c==0 else 'candidate'+str(c),inference_seed=inf,argv=job['argv'][:-1]+[str(inf)]);jobs.append(jj)
  jobs[0]['id']=job['id']
  sel=r/'selection.json';sel.write_text(json.dumps(dict(status='DEVELOPMENT_SELECTION_FINAL',jobs=jobs,source_files=[str(fixture)],asset_files=[])))
  prefix=[sys.executable,'-m','reproductions.phase2_optimization.final_evaluate']
  rejected=subprocess.run(prefix+['freeze','--selection',str(sel),'--registry',str(rp),'--output',str(r/'must_not_exist.json'),'--code-commit','CPU_FIXTURE_ONLY'],capture_output=True)
  assert rejected.returncode!=0 and not (r/'must_not_exist.json').exists(),'Unamended five-candidate matrix was accepted'
  budget=r/'budget.json';budget.write_text(json.dumps(dict(status='PRETEST_BUDGET_AMENDMENT',expected_candidate_counts=dict(pusht=5))))
  selection=json.loads(sel.read_text());selection.update(expected_candidate_counts=dict(pusht=5),budget_change_record=str(budget),budget_change_record_sha256=sha(budget));sel.write_text(json.dumps(selection))
  manifest=r/'frozen.json';prefix=[sys.executable,'-m','reproductions.phase2_optimization.final_evaluate'];subprocess.run(prefix+['freeze','--selection',str(sel),'--registry',str(rp),'--output',str(manifest),'--code-commit','CPU_FIXTURE_ONLY'],check=True)
  out=r/'result';subprocess.run(prefix+['run','--manifest',str(manifest),'--manifest-sha256',sha(manifest),'--job',job['id'],'--output',str(out)],check=True)
  data=json.loads((out/'summary.json').read_text());assert data['candidate_id']=='ddim10' and data['task']=='pusht' and data['scope']=='INDEPENDENT_FROZEN_TEST' and data['success_count']==1 and data['mean_score']==.25
 print('CPU_FIVE_CANDIDATE_FIXTURE_PASS; ten frozen jobs, no scientific evaluation episodes')
if __name__=='__main__':main()
