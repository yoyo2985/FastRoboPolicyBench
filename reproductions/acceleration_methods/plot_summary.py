"""Plot measured development points only, never unavailable theoretical scores."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,default=Path('reports/acceleration_methods'))
    a=p.parse_args()
    rows=[r for r in csv.DictReader((a.root/'benchmark_metrics.csv').open()) if r['status']=='VERIFIED']
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for r in rows:
        x=float(r['model_ms_control']);y=float(r['success_rate'])
        axes[0].errorbar(x,y,yerr=[[y-float(r['wilson_low'])],[float(r['wilson_high'])-y]],fmt='o',capsize=3)
        shift=(4,14) if r['method']=='STEP-4-3000' else ((4,-18) if r['method']=='FastDP-20-C8' else (4,4))
        axes[0].annotate(r['method'],(x,y),xytext=shift,textcoords='offset points',fontsize=8)
    axes[0].set(xlabel='Model ms / actual executed control (batch10 amortized)',ylabel='Success fraction + Wilson 95% CI',
                xscale='log',xlim=(2.6,25),ylim=(0,1),title='Observed development tradeoffs (10 scenes)')
    names=[r['method'] for r in rows];y=list(range(len(rows)))
    axes[1].barh([v-.17 for v in y],[float(r['decision_p95_ms']) for r in rows],height=.32,label='P95')
    axes[1].barh([v+.17 for v in y],[float(r['decision_max_ms']) for r in rows],height=.32,label='Maximum incl. startup')
    axes[1].set(yticks=y,yticklabels=names,xscale='log',xlabel='Synchronized batch10 decision ms')
    axes[1].legend();fig.tight_layout();fig.savefig(a.root/'development_pareto_latency.png',dpi=180)


if __name__=='__main__':main()
