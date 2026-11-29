import json,csv,hashlib,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','E:/CPS/mplconfig')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
o=Path('reports/phase2_optimization/newfigures_20261129b');p=o/'ranking.csv';rows=list(csv.DictReader(p.open()));ks=sorted({int(r['k']) for r in rows});fig,ax=plt.subplots(figsize=(9,4))
for k in ks:
 group={}
 for r in rows:
  if int(r['k'])==k:group.setdefault(r['seed'],[]).append(float(r['selected_minus_random']))
 vals=np.array([np.mean(v) for v in group.values()]);rng=np.random.default_rng(42);boot=np.mean(rng.choice(vals,(10000,len(vals)),replace=True),axis=1);lo,hi=np.quantile(boot,[.025,.975]);m=vals.mean();ax.errorbar(k,m,yerr=[[m-lo],[hi-m]],fmt='o');ax.annotate(f'{len(vals)} environments',(k,m),fontsize=8)
ax.axhline(0,color='gray');ax.set(xlabel='Number of candidates K',ylabel='Selected minus random long-horizon gain',title='Privileged oracle diagnostic: short8 ranks long64; environment bootstrap');fig.tight_layout();fig.savefig(o/'candidate_ranking.png',dpi=180);fig.savefig(o/'candidate_ranking.svg')
sources=[p];fig,axs=plt.subplots(2,2,figsize=(10,8))
for col,method in enumerate(['dp100','fast20']):
 root=Path('reports/phase2_optimization/stage0_20261128a')/method/'statistics';npz=root/'trajectories.npz';z=np.load(npz);episodes=json.loads((root/'episodes.json').read_text());sources.extend([npz,root/'episodes.json'])
 for row,success in enumerate([True,False]):
  slot=next(i for i,e in enumerate(episodes) if bool(e['success'])==success);s=z[f'{slot}_states'][:,:20];cent=s[:,:18].reshape(-1,9,2).mean(1);ax=axs[row,col];ax.plot(s[:,-2],s[:,-1],label='Observed agent');ax.plot(cent[:,0],cent[:,1],label='Observed keypoint centroid');ax.set(aspect='equal',title=f'{method}; slot{slot}; success={success}',xlabel='Observed x',ylabel='Observed y');ax.legend(fontsize=7)
fig.suptitle('Recorded observations, not reconstructed physics states; examples are descriptive');fig.tight_layout();fig.savefig(o/'success_failure_trajectories.png',dpi=180);fig.savefig(o/'success_failure_trajectories.svg')
(o/'diagnostic_source_hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2))
