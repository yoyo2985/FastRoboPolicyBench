"""Readable cross-task figure from the reviewed final paired statistics."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('reports/phase2_optimization');out=R/'final_cross_readable_20261130';out.mkdir(exist_ok=False)
metrics=R/'final_metrics_20261130b/frozen_metrics.csv';rows=list(csv.DictReader(metrics.open()));data={(r['task'],r['candidate']):r for r in rows};tasks=['blockpush','lift','tool_hang','transport'];labels=['BlockPush | B10, C4','Lift | B10, C8','ToolHang | B2, C8','Transport | B2, C8'];candidates=['fast_baseline','candidate_fixed_ddim'];matrix=np.array([[float(data[t,c]['success_rate']) for c in candidates] for t in tasks]);sources=[metrics];stats={}
for task in tasks:
 p=R/'F_analysis_20261130b'/task/'statistical_analysis.csv';sources.append(p);stats[task]=next(r for r in csv.DictReader(p.open()) if r['candidate']=='candidate_fixed_ddim')
fig,ax=plt.subplots(figsize=(8.2,5.4));im=ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis',aspect='auto')
ax.set_xticks([0,1],['Frozen Fast DP','Lower-NFE candidate']);ax.set_yticks(range(4),labels)
for i,t in enumerate(tasks):
 for j,c in enumerate(candidates):
  r=data[t,c];ax.text(j,i,f'{r["successes"]}/{r["episodes"]}\nNFE {float(r["mean_nfe_per_batch_call"]):g}',ha='center',va='center',color='black' if matrix[i,j]>=.5 else 'white',fontsize=12)
ax.set_title('Independent cross-task test: 50 paired environments/task\nOne checkpoint and inference seed42; batches differ by task',fontsize=11,pad=12);fig.colorbar(im,ax=ax,label='Observed success fraction',fraction=.045,pad=.04)
fig.text(.5,.025,'Colors describe observed success, not noninferiority. Lift has a degenerate empirical interval.',ha='center',fontsize=8);fig.tight_layout(rect=(0,.055,1,1))
for ext in ['png','svg','pdf']:fig.savefig(out/('cross_task_heatmap.'+ext),dpi=180)
(out/'source.json').write_text(json.dumps(dict(status='REVIEWED_FROZEN_DESCRIPTIVE_HEATMAP',sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},paired_statistics=stats,scope='Original1100+fresh-reset BlockPush100; rejected original BlockPush not plotted; heatmap is not superiority or NI evidence'),indent=2))
