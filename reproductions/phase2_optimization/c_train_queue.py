"""Bounded serial C1/C2/C3 queue. Parent owns GPU scheduling."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--training-budget-seconds',type=float,default=10800);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=False);jobs=[];used=0
 py=sys.executable;teacher='checkpoints/cps_repro/pusht-train0-ema.ckpt';archive='datasets/cps_repro/pusht-official.zip';up='third_party/mip_20261126'
 def job(name,module,args,training=False):
  nonlocal used
  if training and used>=a.training_budget_seconds:
   jobs.append(dict(name=name,status='SKIPPED_BUDGET',training_seconds=0));save();return None
  output=a.output/name
  command=[py,'-u','-m',module]+list(map(str,args))+['--output',str(output)]
  begin=time.perf_counter()
  with (a.output/(name+'.log')).open('w') as f:code=subprocess.call(command,stdout=f,stderr=subprocess.STDOUT)
  wall=time.perf_counter()-begin;cost=0
  if training:
   for path in [output/'manifest.json',output/'completion.json']:
    if path.exists():
     value=json.loads(path.read_text());cost=max(cost,float(value.get('training_seconds',value.get('seconds',0))))
   if cost==0:cost=wall
   used+=cost
  jobs.append(dict(name=name,command=command,exit_code=code,status='DONE' if code==0 else 'FAILED',wall_seconds=wall,training_seconds=cost));save()
  return output if code==0 else None
 def save():
  (a.output/'training_costs.json').write_text(json.dumps(dict(training_seconds=used,budget_seconds=a.training_budget_seconds,jobs=jobs),indent=2))
 def train(name,weight=1,seed=42,labels=None,mix=.25,init=False):
  cap=min(1800,max(0,a.training_budget_seconds-used))
  if cap<60:return None
  args=['--method','flow','--upstream',up,'--archive',archive,'--teacher',teacher,'--steps',10000,'--stop-after',10000,'--max-seconds',cap,'--seed',seed,'--prefix-weight',weight]
  if init and not labels:args+=['--init-family','runs/acceleration_methods/sweep_20261126b/flow/best.pt']
  if labels:args+=['--student-labels',labels,'--mixture',mix,'--init-family','runs/acceleration_methods/sweep_20261126b/flow/best.pt']
  return job(name,'reproductions.phase2_optimization.train_student_states' if labels else 'reproductions.phase2_optimization.train_flow_phase2',args,True)
 def evaluate(name,checkpoint,seed_start=28112800,distilled=False):
  summaries=[]
  for seed in [seed_start,seed_start+10]:
   args=['--checkpoint',teacher,'--student',checkpoint] if distilled else ['--checkpoint',checkpoint,'--solver','euler','--nfe',10]
   directory=job(name+'_'+str(seed),'reproductions.phase2_optimization.distill_eval' if distilled else 'reproductions.phase2_optimization.flow_eval',args+['--seed-start',seed])
   if directory:summaries.append(json.loads((directory/'statistics'/'summary.json').read_text()))
  if len(summaries)!=2:return None
  return dict(successes=sum(x['success_count'] for x in summaries),mean_score=sum(x['mean_score'] for x in summaries)/2)
 results={}
 for name,w in [('flow_unweighted',1),('flow_prefix4',4)]:
  trained=train(name,w)
  if trained and (trained/'best.pt').exists():results[name]=evaluate(name+'_eval',trained/'best.pt')
 # Distillation pilot precedes optional seed expansion.
 cap=min(900,max(0,a.training_budget_seconds-used))
 if cap>=60:
  trained=job('distill_pilot','reproductions.phase2_optimization.distill',['--checkpoint',teacher,'--archive',archive,'--updates',1000,'--max-seconds',cap],True)
  if trained and (trained/'best.pt').exists():
   results['distill_pilot']=evaluate('distill_eval',trained/'best.pt',distilled=True)
   if results['distill_pilot'] and results['distill_pilot']['successes']>=7:
    cap=min(900,max(0,a.training_budget_seconds-used))
    if cap>=60:
     stage5=job('distill5_pilot','reproductions.phase2_optimization.distill',['--checkpoint',teacher,'--archive',archive,'--teacher-student',trained/'best.pt','--updates',1000,'--max-seconds',cap],True)
     if stage5 and (stage5/'best.pt').exists():results['distill5_pilot']=evaluate('distill5_eval',stage5/'best.pt',distilled=True)
     for seed in [28112800,28112810]:
      job('ddim5_'+str(seed),'reproductions.phase2_optimization.evaluate',['--scheduler','ddim','--nfe',5,'--seed-start',seed,'--checkpoint',teacher])
 # Student states are explicitly training data after labeling, so use different development environments.
 old=None
 source='runs/acceleration_methods/sweep_20261126b/development/flow_10/statistics'
 # Require caller to identify a verified OLD development source; never guess an independent path.
 source=os.environ.get('C3_DEVELOPMENT_STATISTICS','')
 generated=a.output/'flow_unweighted_eval_28112800'/'statistics'
 if not source and (generated/'decisions.npz').exists():source=str(generated)
 if source:
  labels=job('student_labels','reproductions.phase2_optimization.student_state_labels',['--checkpoint',teacher,'--decisions',str(Path(source)/'decisions.npz'),'--trajectories',str(Path(source)/'trajectories.npz'),'--limit',256])
  if labels:
   baseline_run=train('aggregate_matched_baseline',init=True)
   if baseline_run and (baseline_run/'best.pt').exists():results['aggregate_baseline']=evaluate('aggregate_baseline_eval',baseline_run/'best.pt',28112840)
   for mix in [.1,.25,.5]:
    trained=train('aggregate_'+str(mix),labels=labels/'labels.npz',mix=mix)
    if trained and (trained/'best.pt').exists():results['aggregate_'+str(mix)]=evaluate('aggregate_eval_'+str(mix),trained/'best.pt',28112840)
 else:jobs.append(dict(name='student_labels',status='BLOCKED_NEEDS_VERIFIED_DEVELOPMENT_SOURCE'));save()
 base=results.get('flow_unweighted');prefix=results.get('flow_prefix4')
 if base and prefix and prefix['successes']>=base['successes'] and prefix['mean_score']>=.8:
  for seed in [123,2027]:
   trained=train('prefix_seed'+str(seed),4,seed)
   if trained and (trained/'best.pt').exists():results['prefix_seed'+str(seed)]=evaluate('prefix_seed_eval'+str(seed),trained/'best.pt')
 if results.get('distill_pilot') and results['distill_pilot']['successes']>=7:
  jobs.append(dict(name='distill_10000',status='GATE_PASSED_NEXT_COMPRESSION_PILOT_ATTEMPTED_NOT_BLIND_LONG_TRAINING'))
 else:jobs.append(dict(name='distill_10000',status='STOPPED_DEVELOPMENT_GATE_OR_BUDGET'))
 (a.output/'results.json').write_text(json.dumps(results,indent=2));save()
if __name__=='__main__':main()
