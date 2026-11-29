"""Plot only available measured evidence; catalogue missing requested figures."""
import argparse,json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
TITLES=['quality_latency_pareto','solver_nfe_success','solver_nfe_latency','timestep_arrays','adaptive_nfe_distribution','chunk_distribution','afdp_ablation','flow_training_closedloop','distillation_stages','expert_student_states','student_retraining','gpu_latency_box','batch_throughput','batch_memory','async_timing','candidate_ranking','independent_confidence','cross_task_heatmap','training_cost_benefit','success_failure_trajectories']

def main():
 p=argparse.ArgumentParser();p.add_argument('--census',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();d=json.loads(a.census.read_text());a.output.mkdir(parents=True,exist_ok=False);available={}
 def save(name):
  plt.tight_layout();plt.savefig(a.output/(name+'.png'),dpi=160);plt.close();available[name]='GENERATED_FROM_MEASURED_DATA'
 runs=d['completed']
 good=[r for r in runs if r['summary'].get('prediction_ms_all_calls',{}).get('p95') is not None]
 if good:
  plt.figure(figsize=(10,6))
  for direction in sorted({r['direction'] for r in good}):
   values=[r for r in good if r['direction']==direction];plt.scatter([r['summary']['prediction_ms_all_calls']['p95'] for r in values],[100*r['successes']/r['episodes'] for r in values],label=direction,alpha=.65)
  plt.xlabel('Synchronized batch decision P95 (ms; batch sizes differ)');plt.ylabel('Observed success (%)');plt.title('Measured quality/latency; scopes and batches require separate comparison');plt.legend();save(TITLES[0])
 b=[r for r in runs if r['direction']=='D3']
 for title,key,ylabel in [(TITLES[12],'evaluation_wall_seconds','Executed environment steps per wall second'),(TITLES[13],'peak_cuda_allocated_bytes','Peak allocated GPU bytes')]:
  vals=[]
  for r in b:
   s=r['summary'];value=s.get(key)
   if value and key=='evaluation_wall_seconds':
    ep=json.loads((Path(r['path']).parent/'episodes.json').read_text());value=sum(x.get('steps',0) for x in ep)/value
   if value is not None:vals.append((r['batch'],value))
  if vals:
   plt.figure();plt.scatter(*zip(*vals));plt.xlabel('Actual configured batch');plt.ylabel(ylabel);plt.title('D3 measured points (policy/configuration must be read with source)');save(title)
 g=[r for r in runs if r['direction']=='D1'];samples=[];labels=[]
 for r in g:
  path=Path(r['path']).parent/'calls.csv'
  with path.open() as f:values=[float(x['prediction_ms']) for x in csv.DictReader(f)]
  if values:samples.append(values);labels.append(Path(r['path']).parent.name)
 if samples:
  plt.figure(figsize=(max(10,len(samples)*.5),6));plt.boxplot(samples,labels=labels,showfliers=False);plt.xticks(rotation=70);plt.ylabel('Synchronized batch decision ms');plt.title('D1 actual calls; includes startup unless source states otherwise');save(TITLES[11])
 for name,field,label in [(TITLES[4],'nfe','Actual NFE per controller call (cache calls may be zero)'),(TITLES[5],'actions_offered','Actions offered per decision (not necessarily executed)')]:
  values=[]
  for r in runs:
   if r['direction'] not in ('B3','B4'):continue
   with (Path(r['path']).parent/'calls.csv').open() as f:rows=list(csv.DictReader(f))
   nums=[float(x[field]) for x in rows if x.get(field) not in ('',None,'None')]
   values.extend(nums)
  if values:
   plt.figure();plt.hist(values,bins=min(40,len(set(values))));plt.xlabel(label);plt.ylabel('Decision count');plt.title('B3/B4 measured distribution; offers differ from actual execution');save(name)
 catalogue={name:available.get(name,'NOT_GENERATED_REQUIRES_DIRECTION_SPECIFIC_REVIEWED_EVIDENCE') for name in TITLES}
 (a.output/'figure_catalogue.json').write_text(json.dumps(dict(figures=catalogue,sources=[r['path'] for r in runs],no_missing_figure_is_fabricated=True),indent=2))
 print(json.dumps(catalogue,indent=2))
if __name__=='__main__':main()
