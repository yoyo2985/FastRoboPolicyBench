"""Static phase2 development figures derived from saved summary files."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser()
    p.add_argument('roots',type=Path,nargs='+')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    records=[];seen=set()
    for root in a.roots:
        for path in root.rglob('statistics/summary.json'):
            s=json.loads(path.read_text())
            if s.get('status')!='DONE':continue
            if s.get('rollout_batch') != 10 or s.get('action_chunk') != 8:
                raise ValueError('This plot requires batch10 C8: '+str(path))
            method=s.get('method','')
            if not method.startswith('phase2-'):continue
            nfe=s.get('nfe_per_decision')
            if nfe is None:continue
            solver=method[len('phase2-'):].rsplit('-',1)[0]
            identity=(solver,nfe,s['seed_start'],s.get('seed_end'),s['inference_seed'])
            if identity in seen:continue
            seen.add(identity)
            records.append(dict(solver=solver,nfe=int(nfe),infer=int(s['inference_seed']),successes=int(s['success_count']),episodes=int(s['episodes']),p95=float(s['prediction_ms_all_calls']['p95']),chunk=s.get('action_chunk'),path=str(path)))
    if not records:raise ValueError('No completed phase2 summaries')
    solvers=sorted({r['solver'] for r in records})
    colors={s:plt.get_cmap('tab10')(i%10) for i,s in enumerate(solvers)}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    groups={}
    for r in records:groups.setdefault((r['solver'],r['nfe'],r['infer'],r['chunk']),[]).append(r)
    aggregate=[]
    for (solver,nfe,infer,chunk),rows in sorted(groups.items()):
        n=sum(r['episodes'] for r in rows)
        aggregate.append(dict(solver=solver,nfe=nfe,infer=infer,chunk=chunk,n=n,rate=sum(r['successes'] for r in rows)/n,p95=float(np.median([r['p95'] for r in rows]))))
    fig,ax=plt.subplots(figsize=(9,6))
    for r in aggregate:
        ax.scatter(r['p95'],100*r['rate'],color=colors[r['solver']],marker='o' if r['infer']==42 else '^',s=55)
        if r['solver']=='ddim' and r['nfe'] in (6,10,20):
            offset=(5,8 if r['infer']==42 else -15)
            ax.annotate(f"DDIM{r['nfe']} seed{r['infer']} n={r['n']}",(r['p95'],100*r['rate']),xytext=offset,textcoords='offset points',fontsize=7)
    from matplotlib.lines import Line2D
    handles=[Line2D([0],[0],marker='o',linestyle='',color=colors[s],label=s) for s in solvers]
    ax.legend(handles=handles,fontsize=8,loc='upper left')
    ax.set(xlabel='Synchronized batch decision P95 (ms; median across groups)',ylabel='Development success rate (%)',ylim=(-5,105),title='Development quality vs latency — descriptive only')
    ax.grid(alpha=.2)
    fig.text(.5,.01,'Batch10 / C8 expected; symbols: circle inference42, triangle other. Not single-robot latency.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.035,1,1));fig.savefig(a.output/'development_quality_latency.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for solver in solvers:
        for infer in sorted({r['infer'] for r in aggregate if r['solver']==solver}):
            rows=sorted([r for r in aggregate if r['solver']==solver and r['infer']==infer],key=lambda r:r['nfe'])
            ax.plot([r['nfe'] for r in rows],[100*r['rate'] for r in rows],marker='o',linestyle='-' if infer==42 else '--',color=colors[solver],label=f'{solver} inference{infer}')
    ax.set(xlabel='Actual NFE per decision',ylabel='Development success rate (%)',ylim=(-5,105),title='NFE screening — DEVELOPMENT_ONLY')
    ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(a.output/'development_nfe_success.png',dpi=180);plt.close(fig)
    (a.output/'plot_sources.json').write_text(json.dumps(dict(scope='DEVELOPMENT_ONLY',records=records,aggregates=aggregate,p95_aggregation='median of recorded group P95; not pooled call quantile'),indent=2))

if __name__=='__main__':main()
