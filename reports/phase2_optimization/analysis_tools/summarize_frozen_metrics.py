"""Descriptive frozen-run metrics. No inference, selection, or new test claims."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False);groups={};sources={}
for path in a.root.rglob('summary.json'):
 d=json.loads(path.read_text())
 if d.get('scope')!='INDEPENDENT_FROZEN_TEST' or d.get('status')!='DONE':continue
 ep=path.parent/'episodes.json';cp=path.parent/'calls.csv'
 episodes=json.loads(ep.read_text());calls=list(csv.DictReader(cp.open()))
 assert len(episodes)==d['episodes']
 groups.setdefault((d['task'],d['candidate_id']),[]).append((d,episodes,calls))
 for f in (path,ep,cp):sources[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
rows=[];by_seed=[]
for (task,candidate),runs in sorted(groups.items()):
 episodes=[e for d,es,cs in runs for e in es];calls=[c for d,es,cs in runs for c in cs]
 pairs=[(e['seed'],d['inference_seed']) for d,es,cs in runs for e in es]
 assert len(pairs)==len(set(pairs))
 latency=np.array([float(c['prediction_ms']) for c in calls]);steps=sum(e['steps'] for e in episodes)
 scores=np.array([e['score'] for e in episodes]);rates=[d['success_rate'] for d,es,cs in runs]
 for d,es,cs in sorted(runs,key=lambda r:r[0]['inference_seed']):
  by_seed.append(dict(task=task,candidate=candidate,inference_seed=d['inference_seed'],episodes=len(es),successes=d['success_count'],success_rate=d['success_rate'],mean_score=d['mean_score'],wall_seconds=d['evaluation_wall_seconds'],first_process_prediction_ms=d.get('first_ms','')))
 rows.append(dict(task=task,candidate=candidate,environments=len(set(e['seed'] for e in episodes)),inference_seeds=','.join(str(d['inference_seed']) for d,es,cs in sorted(runs,key=lambda r:r[0]['inference_seed'])),episodes=len(episodes),successes=sum(bool(e['success']) for e in episodes),success_rate=float(np.mean([e['success'] for e in episodes])),mean_score=float(scores.mean()),median_score=float(np.median(scores)),actual_control_steps=steps,mean_episode_steps=steps/len(episodes),adapter_calls=len(calls),p50_batch_adapter_ms=float(np.percentile(latency,50)),p95_batch_adapter_ms=float(np.percentile(latency,95)),p99_batch_adapter_ms=float(np.percentile(latency,99)),max_batch_adapter_ms=float(latency.max()),threshold_100ms_exceedance_fraction=float((latency>100).mean()),adapter_ms_per_actual_environment_control_step=float(latency.sum()/steps),evaluation_wall_seconds=sum(d['evaluation_wall_seconds'] for d,es,cs in runs),executed_environment_steps_per_wall_second=steps/sum(d['evaluation_wall_seconds'] for d,es,cs in runs),mean_nfe_per_batch_call=float(np.mean([float(c['nfe']) for c in calls])),peak_cuda_allocated_MiB=max(d['peak_cuda_allocated_bytes'] for d,es,cs in runs)/2**20,inference_success_rate_sample_variance=float(np.var(rates,ddof=1)) if len(rates)>1 else '',scope='Frozen descriptive metrics; 100ms threshold is not a hard-real-time claim; whole-batch adapter includes IO; inference-seed variance is not training-seed variance'))
for name,data in [('frozen_metrics',rows),('inference_seed_metrics',by_seed)]:
 assert data
 with (a.output/(name+'.csv')).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
(a.output/'source_receipt.json').write_text(json.dumps(dict(source_sha256=sources,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scientific_evaluation_episodes_added=0,scope='Descriptive aggregation; coverage and confirmatory decisions require separate frozen verification/statistics'),indent=2))
print(json.dumps(rows,indent=2))
