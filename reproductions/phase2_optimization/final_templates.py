"""Build immutable F command jobs from already selected candidate definitions.
Supports existing seven-task DP100/DDIM CLI; other methods require an explicit
reviewed argv in candidate file. No test or candidate selection occurs here.
"""
import argparse,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--candidates',type=Path,required=True);p.add_argument('--registry',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 candidates=json.loads(a.candidates.read_text(encoding='utf-8-sig'));reg=json.loads(a.registry.read_text(encoding='utf-8-sig'))
 jobs=[]
 for c in candidates['candidates']:
  task=c['task']
  scope=reg.get('tasks',{}).get(task)
  if scope is None:scope=dict(environment_seeds=reg['pusht_environment_seeds'] if task=='pusht' else reg['cross_task_environment_seeds'],inference_seeds=reg['inference_seeds'] if task=='pusht' else [42])
  seeds=scope['environment_seeds']
  if seeds!=list(range(seeds[0],seeds[0]+len(seeds))):raise ValueError('CLI requires contiguous sealed scenes')
  for inf in scope['inference_seeds']:
   argv=['{PYTHON}','-m','reproductions.evaluation.pusht','--task',task,'--method',c['method'],'--checkpoint',c['checkpoint'],'--dataset',c['dataset'],'--output','{OUTPUT}','--episodes',str(len(seeds)),'--seed-start',str(seeds[0]),'--inference-seed',str(inf),'--rollout-batch',str(c['batch']),'--device','cuda']
   if c['method']=='ddim':argv+=['--ddim-steps',str(c['nfe']),'--action-chunk',str(c['chunk'])]
   if c['method'] not in ('ddim','dp','new12'):raise ValueError('Unsupported official runner method')
   jobs.append(dict(id=c['id']+'_infer'+str(inf),task=task,inference_seed=inf,environment_seeds=seeds,argv=argv,candidate=c))
 result=dict(status='DEVELOPMENT_SELECTION_FINAL',source_files=candidates['source_files'],asset_files=candidates['asset_files'],jobs=jobs)
 with a.output.open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps(dict(jobs=len(jobs),planned_episodes=sum(len(j['environment_seeds']) for j in jobs))))
if __name__=='__main__':main()
