"""Infer delivered action counts from frozen per-environment episode lengths.
No runtime/source mutation. Batch decision NFE is never labeled per robot.
"""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def derive(summary,episodes,calls):
 batch=int(summary['rollout_batch']);steps={int(e['seed']):int(e['steps']) for e in episodes};ticks={};derived=[];deliveries=[]
 if len(steps)!=len(episodes):raise ValueError('Duplicate episode seeds')
 for index,call in enumerate(calls):
  group=int(call['seed']);members=sorted(s for s in steps if group<=s<group+batch)
  if not members:raise ValueError('Unknown call group')
  tick=ticks.get(group,0);horizon=max(steps[s] for s in members);offered=int(call['actions_offered']);actual=min(offered,horizon-tick)
  if actual<=0:raise ValueError('Call after group horizon')
  perenv={s:max(0,min(actual,steps[s]-tick)) for s in members}
  if sum(perenv.values())!=int(call['actions_executed']):raise ValueError('Derived executed count differs at call '+str(index))
  row=dict(call_index=index,group_seed=group,group_batch_size=len(members),control_tick=tick,provided_C=offered,actual_group_C=actual,actions_executed=sum(perenv.values()),actual_nfe_per_batch_decision=int(call['nfe']))
  derived.append(row)
  for seed,length in perenv.items():
   if length>0:deliveries.append(dict(call_index=index,group_seed=group,environment_seed=seed,control_tick=tick,active_environment_delivery_C=length))
  ticks[group]=tick+actual
 for group,tick in ticks.items():
  if tick!=max(v for seed,v in steps.items() if group<=seed<group+batch):raise ValueError('Group final tick differs from max actual steps')
 if set(steps)!={s for group in ticks for s in steps if group<=s<group+batch}:raise ValueError('Missing episode call group')
 if sum(r['actions_executed'] for r in derived)!=sum(steps.values()):raise ValueError('Total executed counts differ from episode lengths')
 return derived,deliveries

def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);allrows=[];allenv=[];sources=[]
 for sp in a.runs.rglob('summary.json'):
  s=read(sp)
  if s.get('scope')!='INDEPENDENT_FROZEN_TEST' or s.get('candidate_id')!='afdp_joint':continue
  if s.get('status')!='DONE':raise ValueError('AFDP final result not DONE')
  ep=sp.parent/'episodes.json';cp=sp.parent/'calls.csv'
  with cp.open(encoding='utf-8-sig') as f:calls=list(csv.DictReader(f))
  rows,env=derive(s,read(ep),calls);common=dict(source=str(sp),inference_seed=s['inference_seed'],candidate_id=s['candidate_id']);allrows.extend(dict(common,**r) for r in rows);allenv.extend(dict(common,**r) for r in env);sources.extend(dict(path=str(x),sha256=sha(x)) for x in (sp,ep,cp))
 if not allrows:
  (a.output/'status.json').write_text(json.dumps(dict(status='PENDING_NO_FROZEN_AFDP_RESULTS',scientific_evaluation_episodes_added=0)),encoding='utf-8');return
 for name,rows in [('derived_batch_calls',allrows),('derived_active_environment_deliveries',allenv)]:
  with (a.output/(name+'.csv')).open('x',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,3,figsize=(14,4.5))
 def bars(ax,values,label):
  x,count=np.unique(values,return_counts=True);ax.bar(x,count,width=.65);ax.set(xlabel=label,ylabel='Count');ax.set_xticks(x)
 bars(axes[0],[r['actual_nfe_per_batch_decision'] for r in allrows],'NFE per batch decision (recorded delta)')
 x=sorted({r[k] for r in allrows for k in ('provided_C','actual_group_C')});provided=[sum(r['provided_C']==v for r in allrows) for v in x];actual=[sum(r['actual_group_C']==v for r in allrows) for v in x];axes[1].bar(np.array(x)-.18,provided,width=.36,label='Provided C');axes[1].bar(np.array(x)+.18,actual,width=.36,label='Actual group C');axes[1].set(xlabel='Actions per group decision interval',ylabel='Batch decision count',xticks=x);axes[1].legend()
 bars(axes[2],[r['active_environment_delivery_C'] for r in allenv],'Delivered C per active environment/call')
 fig.suptitle('Frozen AF-DP actual budget: batch decisions and environment deliveries differ');fig.tight_layout()
 for ext in ('png','svg','pdf'):fig.savefig(a.output/('afdp_actual_budgets.'+ext),dpi=180)
 plt.close(fig)
 receipt=dict(status='VERIFIED_DERIVATION',sources=sources,batch_decisions=len(allrows),active_environment_delivery_records=len(allenv),total_executed_actions=sum(r['actions_executed'] for r in allrows),definitions=dict(provided_C='actions offered by policy',actual_group_C='min(provided C, longest remaining episode steps in this batch group)',active_environment_delivery_C='positive min(actual group C, own remaining steps); zero/inactive environments excluded',nfe='Actual network calls for one whole batch decision, already delta; not divided by batch'),invariants='Every call execution sum and every final group tick verified against episode lengths',scientific_evaluation_episodes_added=0)
 (a.output/'source_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
if __name__=='__main__':main()
