"""Aggregate phase2 run directories; paired intervals are descriptive development evidence."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('roots',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    runs={}
    for root in a.roots:
        for path in root.rglob('statistics/summary.json'):
            summary=json.loads(path.read_text())
            episodes=json.loads((path.parent/'episodes.json').read_text())
            key=str(path.parent.parent)
            if key in runs:continue
            if summary.get('status')!='DONE':continue
            seeds=[r['seed'] for r in episodes]
            if len(set(seeds))!=len(seeds):raise ValueError('Duplicate episode seeds: '+key)
            runs[key]=(summary,{r['seed']:r for r in episodes})
    rows=[]
    for key,(s,e) in runs.items():
        rows.append(dict(run=key,episodes=len(e),successes=sum(bool(x['success']) for x in e.values()),mean_score=np.mean([x['score'] for x in e.values()]),p95_ms=s['prediction_ms_all_calls']['p95'],model_ms_control=s['amortized_ms_per_executed_control'],nfe=s.get('nfe_per_decision'),chunk=s.get('action_chunk'),scope=s.get('scope')))
    paired=[]
    keys=list(runs)
    for i,left in enumerate(keys):
        for right in keys[i+1:]:
            ls,le=runs[left]; rs,re=runs[right]
            if set(le)!=set(re) or ls.get('inference_seed')!=rs.get('inference_seed'):continue
            seeds=sorted(le)
            ds=np.array([int(re[k]['success'])-int(le[k]['success']) for k in seeds])
            score=np.array([re[k]['score']-le[k]['score'] for k in seeds])
            rng=np.random.default_rng(20261128)
            ix=rng.integers(0,len(seeds),size=(10000,len(seeds)))
            ci=np.quantile(ds[ix].mean(axis=1),[.025,.975])
            sci=np.quantile(score[ix].mean(axis=1),[.025,.975])
            paired.append(dict(reference=left,candidate=right,n=len(seeds),success_difference=float(ds.mean()),success_ci_low=float(ci[0]),success_ci_high=float(ci[1]),score_difference=float(score.mean()),score_ci_low=float(sci[0]),score_ci_high=float(sci[1]),wins=int((ds>0).sum()),losses=int((ds<0).sum()),scope='DEVELOPMENT_ONLY; same environment seed paired; differing C must remain explicit',reference_chunk=ls.get('action_chunk'),candidate_chunk=rs.get('action_chunk')))
    for name,data in [('benchmark_metrics',rows),('paired_results',paired)]:
        with (a.output/(name+'.csv')).open('w',newline='') as f:
            if data:
                writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    (a.output/'manifest.json').write_text(json.dumps(dict(runs=len(runs),new_episodes=sum(len(e) for _,e in runs.values()),scope='development_only',bootstrap_unit='environment; requires one inference seed per run'),indent=2))

if __name__=='__main__':main()
