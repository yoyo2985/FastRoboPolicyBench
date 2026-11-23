"""Recompute common metrics from preserved evaluator artifacts; no unavailable scores."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--root',type=Path,default=Path('reports/acceleration_methods/baselines/baselines_20261123a'))
    p.add_argument('--output',type=Path,default=Path('reports/acceleration_methods'))
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    rows=[];scenes=[]
    for name,label,c in [('dp','DP-100',8),('new12','New12',2),('fast20_c8','FastDP-20-C8',8),
                         ('fast20_c2','FastDP-20-C2',2),('step4_3000','STEP-4-3000',2),('rti','RTI-DP',1)]:
        root=a.root/name;s=json.loads((root/'summary.json').read_text())
        episodes=json.loads((root/'episodes.json').read_text())
        calls=list(csv.DictReader((root/'calls.csv').open()))
        timing=np.array([float(x['prediction_ms']) for x in calls]);nfe=np.array([int(x['nfe']) for x in calls])
        assert len(episodes)==10 and {e['seed'] for e in episodes}==set(range(13600000,13600010))
        if name=='rti':
            assert nfe[0]==100 and np.all(nfe[1:]==3)
        elif name=='new12':
            assert set(nfe)=={1,100}
        else:
            assert np.all(nfe==({'dp':100,'step4_3000':4}.get(name,20)))
        rows.append(dict(method=label,status='VERIFIED',C=c,batch=10,success=s['success_count'],episodes=10,
             success_rate=s['success_rate'],wilson_low=s['wilson_95'][0],wilson_high=s['wilson_95'][1],
             mean_score=s['mean_score'],model_ms_control=s['amortized_ms_per_executed_control'],
             decision_p50_ms=float(np.percentile(timing,50)),decision_p95_ms=float(np.percentile(timing,95)),
             decision_p99_ms=float(np.percentile(timing,99)),decision_max_ms=float(timing.max()),
             cumulative_model_ms=float(timing.sum()),wall_seconds=s['evaluation_wall_seconds'],
             wall_minus_model_seconds=s['evaluation_wall_seconds']-float(timing.sum())/1000,
             original_unet_calls=int(nfe.sum()),nfe_min=int(nfe.min()),nfe_max=int(nfe.max()),
             online_full_dp100_plans=int((nfe==100).sum()),gpu_peak_allocated_bytes=s['peak_cuda_allocated_bytes'],
             training_gpu_hours_this_round=0,
             historical_measured_student_gpu_hours=(53.57706625002902+81.87467603897676)/3600 if name=='step4_3000' else '',
             source_file=str(root/'summary.json')))
        for e in episodes:
            scenes.append(dict(method=label,seed=e['seed'],success=e['success'],score=e['score'],steps=e['steps'],
                               first_success_step=e['first_success_step'],failure_cause='UNKNOWN' if not e['success'] else '',source=str(root/'episodes.json')))
    for label in ('ConsistencyPolicy','OneDP','FlowPolicy'):
        row={k:'' for k in rows[0]};row.update(method=label,status='NOT_AVAILABLE');rows.append(row)
    write(a.output/'benchmark_metrics.csv',rows);write(a.output/'per_scenario_results.csv',scenes)
    definitions=dict(scope='observed development scenes13600000..13600009; eager GPU1 batch10',
        online_teacher_calls='Explicitly report online_full_dp100_plans and original_unet_calls separately; no ambiguous single count',
        wall_minus_model='Includes simulation/reset/observation/logging, not a separately instrumented simulator timer',
        missing='NOT_AVAILABLE methods have empty metrics, not zeros',
        quality='No independent-test or noninferiority claim; historical graph timing not mixed')
    (a.output/'metric_definitions.json').write_text(json.dumps(definitions,indent=2))
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
