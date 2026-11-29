"""CPU builder fixture: common backend, two manifests and review gate."""
import json,subprocess,sys,tempfile
from pathlib import Path

def main():
 with tempfile.TemporaryDirectory(dir='runs') as td:
  r=Path(td);reg=r/'registry.json';reg.write_text(json.dumps(dict(pusht_environment_seeds=list(range(39112800,39112900)),cross_task_environment_seeds=list(range(39113000,39113050)),inference_seeds=[42,123])));review=r/'review.json'
  push=[dict(id='dp100',task='pusht',checkpoint='dp.ckpt',policy='dp',nfe=100),dict(id='fast20',task='pusht',checkpoint='dp.ckpt',policy='fast',nfe=20),dict(id='ddim10',task='pusht',checkpoint='dp.ckpt',policy='fast',nfe=10),dict(id='student10_seed42',task='pusht',checkpoint='dp.ckpt',policy='distilled',nfe=10,student='student.pt',development_gate_passed=True),dict(id='afdp_joint',task='pusht',checkpoint='dp.ckpt',policy='fast',nfe=20,extra_argv=['--mode','state','--low','6','--chunk-mode','plan','--threshold','.06'])]
  cross=[]
  for t,n,chunk,cn in [('blockpush',10,4,6),('lift',10,8,6),('tool_hang',20,8,10),('transport',20,8,10)]:
   for label,nfe in [('fast',n),('candidate',cn)]:cross.append(dict(id=t+'_'+label,task=t,checkpoint=t+'.ckpt',dataset=t+'.dataset',nfe=nfe,chunk=chunk))
  d=dict(status='REVIEWED_FOR_FREEZE',pusht_candidates=push,cross_candidates=cross,frozen_core_source_files=['core.py'],upstream_source_files=['upstream.py'],budget_change_record='budget.json',budget_change_record_sha256='FIXTURE_SHA');review.write_text(json.dumps(d))
  for scope,num,episodes in [('pusht',10,1000),('cross',8,400)]:
   out=r/(scope+'.json');subprocess.run([sys.executable,'-m','reproductions.phase2_optimization.build_final_selection','--review',str(review),'--registry',str(reg),'--scope',scope,'--output',str(out)],check=True);s=json.loads(out.read_text());assert len(s['jobs'])==num and sum(len(j['environment_seeds']) for j in s['jobs'])==episodes
   for j in s['jobs']:
    argv=j['argv'];assert '--inference-mode' not in argv and '--graph' not in argv
    if scope=='pusht':assert argv[argv.index('--precision')+1]=='fp32' and argv[argv.index('--batch')+1]=='10' and '--record-trajectories' in argv
  d['pusht_candidates']=[c for c in push if c['policy']!='distilled'];review.write_text(json.dumps(d));four=r/'pusht_four.json'
  subprocess.run([sys.executable,'-m','reproductions.phase2_optimization.build_final_selection','--review',str(review),'--registry',str(reg),'--scope','pusht','--output',str(four)],check=True)
  fourdata=json.loads(four.read_text());assert len(fourdata['jobs'])==8 and 'expected_candidate_counts' not in fourdata and 'budget_change_record' not in fourdata
  d['status']='NOT_REVIEWED';review.write_text(json.dumps(d));bad=subprocess.run([sys.executable,'-m','reproductions.phase2_optimization.build_final_selection','--review',str(review),'--registry',str(reg),'--scope','pusht','--output',str(r/'bad.json')],capture_output=True);assert bad.returncode and not (r/'bad.json').exists()
 print('CPU_BUILDER_TWO_MANIFEST_FIXTURE_PASS; no scientific test episodes')
if __name__=='__main__':main()
