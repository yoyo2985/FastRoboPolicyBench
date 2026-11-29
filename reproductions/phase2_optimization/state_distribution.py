"""CPU only training-demonstration vs development student observation diagnostic."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reproductions.datasets.episodes import load_pusht,episode_split
p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--labels',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
train,_=episode_split(load_pusht(a.archive),42,.1);expert=np.concatenate([e.obs for e in train]);student=np.load(a.labels)['observations'];rng=np.random.default_rng(42);expert=expert[rng.choice(len(expert),min(5000,len(expert)),replace=False)];mean=expert.mean(0);scale=np.maximum(expert.std(0),1e-6);x=(expert-mean)/scale;y=(student-mean)/scale;_,_,v=np.linalg.svd(x,full_matrices=False);xp=x@v[:2].T;yp=y@v[:2].T;nearest=np.concatenate([np.sqrt(((y[i:i+16,None]-x[None])**2).sum(-1)).min(1) for i in range(0,len(y),16)])
fig,axs=plt.subplots(1,2,figsize=(10,4));axs[0].scatter(*xp.T,s=2,alpha=.2,label=f'Train demos n={len(x)}');axs[0].scatter(*yp.T,s=6,label=f'Development student n={len(y)}');axs[0].legend();axs[0].set(xlabel='Expert-fit PC1',ylabel='Expert-fit PC2');axs[1].hist(nearest,bins=20);axs[1].set(xlabel='20D standardized distance to nearest sampled expert',ylabel='Student observations');fig.suptitle('Descriptive state distribution; PCA/distance does not establish failure cause');fig.tight_layout();fig.savefig(a.output/'expert_student_states.png',dpi=180);fig.savefig(a.output/'expert_student_states.svg')
(a.output/'source.json').write_text(json.dumps({'scope':'training demos only versus development labels; no final test states','train_episode_ids':[e.episode_id for e in train],'expert_samples':len(x),'student_samples':len(y),'nearest_mean':float(nearest.mean()),'sources':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [a.archive,a.labels]}},indent=2))
