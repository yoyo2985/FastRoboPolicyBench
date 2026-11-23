"""Normalize recorded states with EMA and compare to training demonstrations."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from reproductions.datasets.episodes import load_pusht, episode_split
from reproductions.evaluation.pusht import observation


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--teacher',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    weights=torch.load(a.teacher,map_location='cpu',weights_only=False)['state_dicts']['ema_model']
    scale=weights['normalizer.params_dict.obs.scale'].numpy()
    offset=weights['normalizer.params_dict.obs.offset'].numpy()
    train,valid=episode_split(load_pusht(a.archive),42,.1)
    tree=cKDTree(np.concatenate([e.obs for e in train])*scale+offset)
    expert_distance=tree.query(np.concatenate([e.obs for e in valid])*scale+offset)[0]
    results={'expert_validation_nn_median':float(np.median(expert_distance)),
             'expert_validation_nn_p95':float(np.percentile(expert_distance,95)), 'scenarios':[]}
    rows=[]
    for label,folder in [('step2','rollout_capture_parity_20261123b'),('step4','rollout_step4_20261123a'),('fast20_c8','rollout_fast_20261123a')]:
        trace=np.load(a.root/folder/'capture_on.npz')
        metadata=json.loads((a.root/folder/'capture_on.json').read_text())
        for index,episode in enumerate(metadata['episodes']):
            states=np.stack([observation(x) for x in trace[f'{index}_states']])
            distances=tree.query(states*scale+offset)[0]
            actions=trace[f'{index}_actions']
            rewards=trace[f'{index}_rewards']
            changes=np.linalg.norm(np.diff(actions,axis=0),axis=1)
            results['scenarios'].append(dict(method=label,seed=episode['seed'],score=episode['score'],
                  nn_median=float(np.median(distances)),nn_p95=float(np.percentile(distances,95)),
                  nn_first50_mean=float(np.mean(distances[:50])),nn_last50_mean=float(np.mean(distances[-50:])),
                  action_change_median=float(np.median(changes)),action_change_p95=float(np.percentile(changes,95)),
                  action_change_below1px_fraction=float(np.mean(changes<1)),
                  fraction_above_expert_p95=float(np.mean(distances>np.percentile(expert_distance,95)))))
            for t,distance in enumerate(distances):
                rows.append(dict(method=label,seed=episode['seed'],control_time=t,expert_nn_distance=float(distance),
                                 reward=float(rewards[t-1]) if t else None))
    (a.output/'summary.json').write_text(json.dumps(results,indent=2))
    with (a.output/'states.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(results,indent=2))


if __name__=='__main__': main()
