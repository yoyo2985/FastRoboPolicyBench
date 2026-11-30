"""Full-tail replay diagnostic figures; never substitute short-horizon data."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);sources=[];figures=[]
for path in a.root.rglob('clustered_gain_intervals.csv'):
 if not any('e_fulltail_' in s for s in path.parts):continue
 ranking=path.parent/'ranking.csv';branches=path.parent/'branches.csv'
 if not ranking.exists() or not branches.exists():continue
 ci=list(csv.DictReader(path.open()));rank=list(csv.DictReader(ranking.open()));branch=list(csv.DictReader(branches.open()));fig,axs=plt.subplots(1,2,figsize=(12,5))
 for ax,metric in zip(axs,['success','score']):
  rows=[r for r in ci if r['metric'] in (metric,metric+'_gain')];rows.sort(key=lambda r:int(r['k']))
  for r in rows:
   k=int(r['k']);m=float(r['mean']);lo=float(r['ci_low']);hi=float(r['ci_high']);ax.errorbar(k,m,yerr=[[m-lo],[hi-m]],fmt='o',color='tab:blue')
  ks=sorted({int(r['k']) for r in rank});upper=[]
  for k in ks:
   groups={}
   for r in rank:
    if int(r['k'])==k:groups.setdefault(r['seed'],[]).append(float(r['fulltail_oracle_'+metric])-float(r['random_expected_'+metric]))
   upper.append(np.mean([np.mean(v) for v in groups.values()]))
  ax.plot(ks,upper,'s--',color='tab:orange',label='Full-tail oracle upper bound');ax.axhline(0,color='gray',lw=1);ax.set_xticks([1,2,4,8]);ax.set(xlabel='Candidates K',ylabel=f'Full-tail {metric} gain vs random',title=f'Short8 selection vs full-tail oracle ({metric})');ax.legend(fontsize=8)
 fig.suptitle(f'{path.parent.name}: privileged replay diagnostic; {len(branch)} branches, 0 new full policy episodes\nBlue: short8-ranked gain with environment-cluster95% CI; not deployable oracle performance',fontsize=10);fig.tight_layout();name='E_fulltail_'+path.parent.name
 for ext in ['png','svg','pdf']:fig.savefig(a.output/(name+'.'+ext),dpi=180)
 plt.close(fig);figures.append(name);sources.extend([path,ranking,branches])
(a.output/'source.json').write_text(json.dumps(dict(status='OBSERVED_FULL_TAIL_DIAGNOSTIC' if figures else 'PENDING_FULL_TAIL_DATA',figures=figures,sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
