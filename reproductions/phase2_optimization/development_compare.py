"""DDIM development comparison with environment-clustered paired bootstrap."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('roots',type=Path,nargs='+')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bootstrap',type=int,default=20000)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    data={}; sources=[]; skipped=[]
    for root in a.roots:
        for path in root.rglob('statistics/summary.json'):
            s=json.loads(path.read_text())
            method=s.get('method','')
            if method not in ('phase2-ddim-6','phase2-ddim-10','phase2-ddim-20') or s.get('status')!='DONE':continue
            nfe=int(method.split('-')[-1]); inf=int(s['inference_seed'])
            episodes=json.loads((path.parent/'episodes.json').read_text())
            for r in episodes:
                key=(nfe,int(r['seed']),inf)
                value=dict(success=int(r['success']),score=float(r['score']))
                if key in data:
                    if data[key]!=value:raise ValueError('Conflicting duplicate episode '+str(key))
                    skipped.append(dict(key=list(key),path=str(path)));continue
                data[key]=value
            sources.append(dict(path=str(path),nfe=nfe,inference_seed=inf,episodes=len(episodes),p95_ms=s['prediction_ms_all_calls']['p95'],model_ms_control=s['amortized_ms_per_executed_control']))
    paired=[]
    for candidate in (6,10):
        cand={(env,inf):v for (n,env,inf),v in data.items() if n==candidate}
        ref={(env,inf):v for (n,env,inf),v in data.items() if n==20}
        if not cand or not ref:continue
        if set(cand)!=set(ref):raise ValueError('Unmatched environment/inference records for '+str(candidate))
        envs=sorted({env for env,inf in cand})
        inference_sets={env:tuple(sorted(inf for e,inf in cand if e==env)) for env in envs}
        if len(set(inference_sets.values()))!=1:raise ValueError('Unbalanced inference seeds across environments')
        infs=list(inference_sets[envs[0]])
        success=np.array([[cand[(e,i)]['success']-ref[(e,i)]['success'] for i in infs] for e in envs])
        score=np.array([[cand[(e,i)]['score']-ref[(e,i)]['score'] for i in infs] for e in envs])
        # Resample environments, keeping every inference seed together.
        rng=np.random.default_rng(20261128)
        ix=rng.integers(0,len(envs),size=(a.bootstrap,len(envs)))
        sci=np.quantile(success.mean(axis=1)[ix].mean(axis=1),[.025,.975])
        qci=np.quantile(score.mean(axis=1)[ix].mean(axis=1),[.025,.975])
        paired.append(dict(candidate_nfe=candidate,reference_nfe=20,environments=len(envs),inference_seeds=','.join(map(str,infs)),paired_episodes=int(success.size),success_difference=float(success.mean()),success_ci_low=float(sci[0]),success_ci_high=float(sci[1]),score_difference=float(score.mean()),score_ci_low=float(qci[0]),score_ci_high=float(qci[1]),wins=int((success>0).sum()),losses=int((success<0).sum()),scope='DEVELOPMENT_ONLY',bootstrap_unit='environment cluster retaining inference seeds'))
    groups=[]
    for nfe in (6,10,20):
        infs=sorted({i for n,e,i in data if n==nfe})
        for inf in infs:
            values=[v for (n,e,i),v in data.items() if n==nfe and i==inf]
            groups.append(dict(nfe=nfe,inference_seed=inf,episodes=len(values),successes=sum(v['success'] for v in values),mean_score=float(np.mean([v['score'] for v in values])),scope='DEVELOPMENT_ONLY'))
    for name,rows in [('paired_comparison',paired),('group_metrics',groups)]:
        with (a.output/(name+'.csv')).open('w',newline='') as f:
            if rows:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (a.output/'analysis.json').write_text(json.dumps(dict(scope='DEVELOPMENT_ONLY; no independent noninferiority claim',unique_episodes=len(data),sources=sources,identical_duplicates_skipped=skipped,comparisons=paired,groups=groups,bootstrap_replicates=a.bootstrap),indent=2))
    print(json.dumps(paired,indent=2))

if __name__=='__main__':main()
