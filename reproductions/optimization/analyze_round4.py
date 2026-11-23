"""Recompute round4 paired metrics and descriptive per-scene failure evidence."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from reproductions.datasets.episodes import load_pusht,episode_split
from reproductions.evaluation.pusht import observation


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--teacher',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    a=p.parse_args()
    state=torch.load(a.teacher,map_location='cpu',weights_only=False)['state_dicts']['ema_model']
    scale=state['normalizer.params_dict.obs.scale'].numpy();offset=state['normalizer.params_dict.obs.offset'].numpy()
    train,valid=episode_split(load_pusht(a.archive),42,.1)
    tree=cKDTree(np.concatenate([e.obs for e in train])*scale+offset)
    threshold=float(np.percentile(tree.query(np.concatenate([e.obs for e in valid])*scale+offset)[0],95))
    metrics=[];scenes=[]
    for folder in sorted(a.root.iterdir()):
        if not (folder/'capture_off.json').exists():continue
        off=json.loads((folder/'capture_off.json').read_text());on=json.loads((folder/'capture_on.json').read_text())
        trace=np.load(folder/'capture_on.npz');calls=off['calls'];ms=np.array([x['prediction_ms'] for x in calls])
        count=sum(x['steps'] for x in off['episodes'])
        nfe=np.diff([0]+[x['nfe'] for x in calls])
        metrics.append(dict(method=folder.name,success=sum(x['success'] for x in off['episodes']),
                            mean_score=float(np.mean([x['score'] for x in off['episodes']])),
                            model_ms_control=float(ms.sum()/count),mean_ms=float(ms.mean()),p95_ms=float(np.percentile(ms,95)),
                            wall_seconds=off['wall_seconds'],nfe_total=int(nfe.sum()),nfe_max=int(nfe.max()),
                            decisions=len(calls),control_actions=count))
        for i,episode in enumerate(on['episodes']):
            raw=trace[f'{i}_states'];obs=np.stack([observation(x) for x in raw]);distance=tree.query(obs*scale+offset)[0]
            actions=trace[f'{i}_actions'];reward=trace[f'{i}_rewards'];outside=np.flatnonzero(distance>threshold)
            change=np.linalg.norm(np.diff(actions,axis=0),axis=1)
            running=np.maximum.accumulate(reward);last=0;longest=0
            for t in range(1,len(running)):
                if running[t]>running[t-1]+1e-10:last=t
                longest=max(longest,t-last)
            decisions=on['intermediate_decisions'];jump=[]
            if decisions and 'refined_physical_plan' in decisions[0]:
                for old,new in zip(decisions,decisions[1:]):
                    jump.append(float(np.linalg.norm(np.array(old['refined_physical_plan'])[i,3:5]-np.array(new['refined_physical_plan'])[i,1:3],axis=-1).mean()))
            scenes.append(dict(method=folder.name,seed=episode['seed'],success=episode['success'],score=episode['score'],
                               first_success_step=episode['first_success_step'],first_nn_above_expert_p95=int(outside[0]) if len(outside) else None,
                               nn_median=float(np.median(distance)),nn_p95=float(np.percentile(distance,95)),
                               action_delta_median=float(np.median(change)),action_delta_p95=float(np.percentile(change,95)),
                               action_delta_below1px_fraction=float(np.mean(change<1)),
                               longest_no_new_max_reward=longest,overlap_prefix_jump_mean=float(np.mean(jump)) if jump else None,
                               contact_failure_mechanism='UNKNOWN'))
    write_csv(a.root/'metrics.csv',metrics);write_csv(a.root/'scenarios.csv',scenes)
    (a.root/'analysis_scope.json').write_text(json.dumps(dict(expert_nn_p95=threshold,
        timing='capture_off; batch10 eager; total actual executed actions denominator',
        nonprogress='no increase in running maximum reward; not a physical deadlock diagnosis',
        scene_count=len(scenes)),indent=2))
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':main()
