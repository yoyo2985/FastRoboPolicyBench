"""Exploratory report plots from real sweep records, with explicit protocols."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reproductions.acceleration_methods.independent_report import wilson


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    rows=list(csv.DictReader((a.report/'benchmark_metrics.csv').open()))
    dev=[r for r in rows if r.get('success') and r.get('scope')=='observed_development_only']
    fig,ax=plt.subplots(figsize=(9,max(4,len(dev)*.42+1.6)))
    for index,row in enumerate(dev):
        wins,n=int(row['success']),int(row['episodes']);rate=wins/n;low,high=wilson(wins,n)
        ax.barh(index,rate,color='#467c9b' if int(float(row['C']))==8 else '#9c9993')
        ax.errorbar(rate,index,xerr=[[rate-low],[high-rate]],fmt='none',color='#222222',capsize=2)
    ax.set(yticks=range(len(dev)),yticklabels=[r['run_id']+f" / C{r['C']}" for r in dev],
           xlim=(0,1.03),xlabel='Success fraction; Wilson 95% interval',
           title='Observed development only — 10 paired scenes per configuration')
    ax.invert_yaxis();fig.tight_layout();fig.savefig(a.report/'development_success.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    for ax,method in zip(axes.flat,('mip','flow','psd','mf')):
        path=a.root/method/'train.jsonl'
        if not path.exists():continue
        entries=[json.loads(line) for line in path.read_text().splitlines()]
        ax.plot([r['step'] for r in entries],[r['loss'] for r in entries],color='#467c9b')
        ax.set(title=method.upper()+' — own objective units',xlabel='Updates',ylabel='Training objective',yscale='log')
    fig.suptitle('Within-run training diagnostics; loss values differ across objectives',fontsize=11)
    fig.tight_layout();fig.savefig(a.report/'training_curves.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for method in ('mip','flow','psd','mf'):
        path=a.root/method/'validation.jsonl'
        if not path.exists():continue
        entries=[json.loads(line) for line in path.read_text().splitlines()]
        ax.plot([r['step'] for r in entries],[r['validation_masked_mse'] for r in entries],label=method.upper())
    ax.set(xlabel='Updates',ylabel='Normalized validation MSE',ylim=(0,.16),
           title='Matched validation data; each policy evaluated at its deployment NFE')
    ax.legend(frameon=False);fig.tight_layout();fig.savefig(a.report/'validation_curves.png',dpi=160);plt.close(fig)
    path=a.report/'independent_metrics.csv'
    if path.exists():
        entries=list(csv.DictReader(path.open()))
        fig,ax=plt.subplots(figsize=(7,4.5))
        for index,row in enumerate(entries):
            x,y=float(row['model_ms_control']),float(row['success_rate'])
            low,high=float(row['wilson_low']),float(row['wilson_high'])
            ax.errorbar(x,y,yerr=[[y-low],[high-y]],fmt='s' if int(row['C'])==2 else 'o',capsize=4)
            names={'dp':'DP-100','fast20_c8':'Fast DP-20','flow10_c8':'Flow-10','new12':'New12'}
            offset=(-8,-22) if row['method']=='dp' else ((-12,10) if row['method']=='new12' else (7,9 if index%2==0 else -15))
            ax.annotate(names.get(row['method'],row['method'])+f" / C{row['C']}",(x,y),xytext=offset,
                        ha='right' if offset[0]<0 else 'left',textcoords='offset points')
        ax.set(xscale='log',ylim=(0,1.03),xlabel='Model ms / executed control (batch10 amortized)',
               ylabel='Success fraction; Wilson 95% interval',title='Independent Push-T — 50 paired scenes')
        fig.tight_layout();fig.savefig(a.report/'independent_pareto.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
