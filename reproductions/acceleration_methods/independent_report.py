"""Aggregate frozen paired groups; never use these results to select weights."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np


def wilson(wins,n):
    z=1.959963984540054;p=wins/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0,center-half),min(1,center+half)


def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    registry=json.loads((a.root/'independent_preregistration.json').read_text())
    all_rows=[];metrics=[];by_method={}
    for method in ('dp','fast20_c8','flow10_c8','new12'):
        episodes=[];calls=[];summaries=[]
        for group in range(5):
            folder=a.root/'independent'/method/str(group)/'statistics'
            summary=json.loads((folder/'summary.json').read_text())
            if summary['scope']!='independent_frozen_test':raise ValueError('Missing independent registry scope')
            summaries.append(summary)
            episodes.extend(json.loads((folder/'episodes.json').read_text()))
            with (folder/'calls.csv').open() as stream:calls.extend(csv.DictReader(stream))
        seeds=[r['seed'] for r in episodes]
        if seeds!=registry['seeds'] or len(set(seeds))!=50:raise ValueError('Not the pre-registered paired50')
        by_method[method]={r['seed']:r for r in episodes}
        for row in episodes:
            all_rows.append(dict(method=method,seed=row['seed'],success=row['success'],score=row['score'],
                                 steps=row['steps'],first_success_step=row['first_success_step']))
        times=np.array([float(r['prediction_ms']) for r in calls]);wins=sum(r['success'] for r in episodes)
        original=sum(int(r['nfe']) for r in calls) if method!='flow10_c8' else 0
        low,high=wilson(wins,50)
        metrics.append(dict(method=method,scope='independent_frozen_test',success=wins,episodes=50,
                            success_rate=wins/50,wilson_low=low,wilson_high=high,
                            mean_score=float(np.mean([r['score'] for r in episodes])),C=summaries[0]['action_chunk'],
                            batch=10,decision_p50_ms=float(np.percentile(times,50)),
                            decision_p95_ms=float(np.percentile(times,95)),decision_p99_ms=float(np.percentile(times,99)),
                            decision_max_ms=float(times.max()),cumulative_model_ms=float(times.sum()),
                            model_ms_control=float(times.sum()/sum(int(r['actions_executed']) for r in calls)),
                            wall_seconds=sum(r['evaluation_wall_seconds'] for r in summaries),
                            nfe_min=min(int(r['nfe']) for r in calls),nfe_max=max(int(r['nfe']) for r in calls),
                            original_dp_unet_calls=original,full_dp100_plans=sum(int(r['nfe'])==100 for r in calls) if original else 0))
    pairs=[];rng=np.random.default_rng(42);indices=rng.integers(0,50,size=(20000,50))
    flow=by_method['flow10_c8']
    for baseline in ('dp','fast20_c8','new12'):
        other=by_method[baseline]
        diff=np.array([int(flow[s]['success'])-int(other[s]['success']) for s in registry['seeds']])
        score=np.array([flow[s]['score']-other[s]['score'] for s in registry['seeds']])
        ci=np.percentile(diff[indices].mean(1),[2.5,97.5]);score_ci=np.percentile(score[indices].mean(1),[2.5,97.5])
        pairs.append(dict(candidate='flow10_c8',baseline=baseline,paired_scenes=50,
                          success_difference=float(diff.mean()),paired_wins=int((diff>0).sum()),
                          paired_losses=int((diff<0).sum()),paired_ties=int((diff==0).sum()),
                          paired_bootstrap_95_low=float(ci[0]),paired_bootstrap_95_high=float(ci[1]),
                          mean_score_difference=float(score.mean()),score_bootstrap_low=float(score_ci[0]),
                          score_bootstrap_high=float(score_ci[1]),same_C=baseline!='new12'))
    write(a.output/'independent_metrics.csv',metrics);write(a.output/'independent_episodes.csv',all_rows)
    write(a.output/'independent_paired.csv',pairs)
    lines=['# Frozen independent paired evaluation','',
           '50 preregistered scenes per policy; five batch10 groups. Models/configurations were selected before testing. '
           'C2 New12 is a different feedback frequency. Bootstrap intervals are exploratory percentile estimates, not proof of equivalence.',
           '', '|Method|C|Success/50|Mean score|Decision P95 ms|Model ms/control|Wall s|',
           '|---|---:|---:|---:|---:|---:|---:|']
    for row in metrics:
        lines.append(f"|{row['method']}|{row['C']}|{row['success']}/50|{row['mean_score']:.4f}|{row['decision_p95_ms']:.2f}|{row['model_ms_control']:.3f}|{row['wall_seconds']:.2f}|")
    lines+=['','Paired Flow differences:','']
    for row in pairs:lines.append(f"- vs {row['baseline']}: wins/losses {row['paired_wins']}/{row['paired_losses']}, success difference {row['success_difference']:+.1%}, paired bootstrap95 [{row['paired_bootstrap_95_low']:+.1%}, {row['paired_bootstrap_95_high']:+.1%}].")
    (a.output/'independent_results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':main()
