"""Build reviewed selections only; never execute or open independent scenes."""
import argparse,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--review',type=Path,required=True);p.add_argument('--registry',type=Path,required=True);p.add_argument('--scope',choices=['pusht','cross'],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=json.loads(a.review.read_text(encoding='utf-8-sig'));g=json.loads(a.registry.read_text(encoding='utf-8-sig'))
 if r.get('status')!='REVIEWED_FOR_FREEZE':raise ValueError('Human review required')
 jobs=[];assets=[];candidates=r[a.scope+'_candidates'];expected=(4,5) if a.scope=='pusht' else (8,)
 if len(candidates) not in expected:raise ValueError('Candidate count incomplete')
 if a.scope=='pusht':
  students=[c for c in candidates if c.get('policy')=='distilled']
  if len(candidates)==4 and students:raise ValueError('Four-candidate fallback must exclude gated student')
  if len(candidates)==5 and (len(students)!=1 or not students[0].get('development_gate_passed')):raise ValueError('Five candidates require one reviewed gate-passing student')
 for c in candidates:
  task=c['task'];seeds=g['pusht_environment_seeds'] if task=='pusht' else g['cross_task_environment_seeds'];infs=g['inference_seeds'] if task=='pusht' else [42];assets+=[c['checkpoint']]+([c['student']] if c.get('student') else [])+([c['dataset']] if c.get('dataset') else [])
  if c.get('policy')=='distilled' and not c.get('development_gate_passed'):raise ValueError('Student gate unreviewed')
  if task=='pusht' and any(x in c.get('extra_argv',[]) for x in ('--precision','--graph','--compile','--inference-mode','--batch','--policy','--seed-start','--inference-seed','--episodes','--output')):raise ValueError('Candidate extras override common backend or scope')
  for inf in infs:
   common=['--checkpoint',c['checkpoint'],'--output','{OUTPUT}','--episodes',str(len(seeds)),'--seed-start',str(seeds[0]),'--inference-seed',str(inf)]
   if task=='pusht':
    argv=['{PYTHON}','-m','reproductions.phase2_optimization.runner']+common+['--policy',c['policy'],'--batch','10','--precision','fp32','--chunk','8','--nfe',str(c.get('nfe',20)),'--record-trajectories']+c.get('extra_argv',[])
    if c.get('student'):argv+=['--student',c['student']]
   else:argv=['{PYTHON}','-m','reproductions.phase2_optimization.cross_task_runner']+common+['--task',task,'--method','ddim','--dataset',c['dataset'],'--rollout-batch','2' if task in ('tool_hang','transport') else '10','--device','cuda','--ddim-steps',str(c['nfe']),'--action-chunk',str(c['chunk'])]
   jobs.append(dict(id=task+'_'+c['id']+'_infer'+str(inf),candidate_id=c['id'],task=task,inference_seed=inf,environment_seeds=seeds,argv=argv,candidate=c,precision='fp32',tf32_matmul=False if task=='pusht' else 'common_official_default',tf32_cudnn=False if task=='pusht' else 'common_official_default'))
 source=list(str(x) for x in Path('reproductions/phase2_optimization').glob('*.py'))+r['frozen_core_source_files']+r['upstream_source_files']
 value=dict(status='DEVELOPMENT_SELECTION_FINAL',review_path=str(a.review),source_files=sorted(set(source+[str(a.review)])),asset_files=sorted(set(assets)),jobs=jobs)
 if r.get('analysis_protocol_record'):
  value.update(analysis_protocol_record=r['analysis_protocol_record'],analysis_protocol_record_sha256=r['analysis_protocol_record_sha256'])
 if a.scope=='pusht' and len(candidates)==5:value.update(expected_candidate_counts=dict(pusht=5),budget_change_record=r['budget_change_record'],budget_change_record_sha256=r['budget_change_record_sha256'])
 with a.output.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
 print(json.dumps(dict(jobs=len(jobs),episodes=sum(len(j['environment_seeds']) for j in jobs))))
if __name__=='__main__':main()
