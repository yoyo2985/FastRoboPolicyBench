"""Separate requested NFE and executed-chunk figures, using verified call data."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('reports/phase2_optimization');base=R/'final_figures_20261130b/afdp_actual';out=R/'final_afdp_budget_panels_20261130';out.mkdir(exist_ok=False)
cp=base/'derived_batch_calls.csv';ep=base/'derived_active_environment_deliveries.csv';calls=list(csv.DictReader(cp.open()));envs=list(csv.DictReader(ep.open()))
def histogram(ax,values,label):
 x,n=np.unique(values,return_counts=True);ax.bar(x,n,color='#0072B2');ax.set(xticks=x,xlabel=label,ylabel='Observed count');ax.grid(axis='y',alpha=.2)
fig,ax=plt.subplots(figsize=(7,4.5));nfe=[float(r['actual_nfe_per_batch_decision']) for r in calls];histogram(ax,nfe,'Actual NFE per whole-batch decision (recorded delta)');ax.set_title(f'Frozen AF-DP | {len(calls)} calls, mean NFE {np.mean(nfe):.3f}');fig.tight_layout()
for ext in ['png','svg','pdf']:fig.savefig(out/('adaptive_nfe_distribution.'+ext),dpi=180)
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4.5));x=sorted({float(r[k]) for r in calls for k in ['provided_C','actual_group_C']});axs[0].bar(np.array(x)-.18,[sum(float(r['provided_C'])==v for r in calls) for v in x],width=.36,label='Provided C');axs[0].bar(np.array(x)+.18,[sum(float(r['actual_group_C'])==v for r in calls) for v in x],width=.36,label='Actually advanced group C');axs[0].set(xticks=x,xlabel='Actions per batch-group decision interval',ylabel='Batch decision count');axs[0].legend(fontsize=8)
histogram(axs[1],[int(r['active_environment_delivery_C']) for r in envs],'Actual delivered C per active environment/call');fig.suptitle('Frozen AF-DP execution lengths | offers, group ticks and deliveries differ',fontsize=11);fig.tight_layout()
for ext in ['png','svg','pdf']:fig.savefig(out/('adaptive_chunk_distribution.'+ext),dpi=180)
plt.close(fig)
assert len(calls)==1212 and sum(int(r['actions_executed']) for r in calls)==47827
(out/'source.json').write_text(json.dumps(dict(status='VERIFIED_FROZEN_DESCRIPTIVE_DISTRIBUTIONS',sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [cp,ep,base/'source_receipt.json']},batch_calls=len(calls),active_environment_deliveries=len(envs),actual_environment_steps=47827,nfe_accounting='Per-call counter delta; not differenced twice or divided by batch',scientific_evaluation_episodes_added=0),indent=2))
