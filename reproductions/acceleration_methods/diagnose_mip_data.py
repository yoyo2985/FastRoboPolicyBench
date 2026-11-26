"""Audit real windows and observed rollouts without fitting a new policy."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from reproductions.adapters.mip_policy import sha256
from reproductions.datasets.episodes import load_pusht, episode_split
from reproductions.datasets.step_windows import StepWindows


def official_control_times(length, horizon=16, observations=2, chunk=8):
    """SequenceSampler start=-pad_before .. L-H+pad_after, inclusive."""
    start_min = -(observations-1)
    start_max = length-horizon+chunk-1
    return np.arange(start_min, start_max+1) + observations-1


def stats(values):
    values = np.asarray(values, dtype=float)
    return dict(n=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                p95=float(np.percentile(values,95)), maximum=float(np.max(values)))


def matched_overlap(plans, chunk, lag=8):
    if lag%chunk or not 0<lag<15:
        raise ValueError('Require an exact common control-time gap below horizon')
    hop=lag//chunk
    return [float(v) for j in range(hop,len(plans)) for v in np.linalg.norm(
        plans[j-hop,1+lag:]-plans[j,1:16-lag],axis=-1)]


def csv_write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ('archive','teacher','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--rollout',action='append',required=True,help='Label=path to evaluate_mip statistics')
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2); started=time.perf_counter()
    expected='8a8d19eda1185340d6f7983ff02eaba6e45a38222f82a34d53f0ab0e584459e2'
    if sha256(a.teacher)!=expected:
        raise ValueError('Teacher normalizer receipt mismatch')
    teacher=torch.load(a.teacher,map_location='cpu',weights_only=False)
    state=teacher['state_dicts']['ema_model']
    scale=state['normalizer.params_dict.obs.scale'].numpy()
    offset=state['normalizer.params_dict.obs.offset'].numpy()
    del teacher,state
    episodes=load_pusht(a.archive); splits=episode_split(episodes,42,.1)
    audit=[]; feature_splits=[]
    for phase,split in zip(('train','validation'),splits):
        dataset=StepWindows(split,horizon=16,n_obs_steps=2,history=1)
        features=[]; extra=padding=official_padding=0; execution_masks=0
        for episode in split:
            retained=set(official_control_times(len(episode.obs)).tolist())
            extra+=len(episode.obs)-len(retained)
            for t in range(len(episode.obs)):
                indices=np.arange(t-1,t+15)
                count=int(((indices<0)|(indices>=len(episode.obs))).sum())
                padding+=count
                if t in retained: official_padding+=count
                execution_masks+=int(t+1>=len(episode.obs))
        for i in range(len(dataset)):
            item=dataset[i]
            features.append((item['obs']*scale+offset).reshape(-1))
            # Actual current action must occupy output index 1 in every window.
            episode=dataset.episodes[dataset.index[i][0]];t=int(item['control_time'])
            np.testing.assert_array_equal(item['action'][1],episode.action[t])
            np.testing.assert_array_equal(item['obs'][-1],episode.obs[t])
        feature_splits.append(np.asarray(features))
        audit.append(dict(split=phase,episodes=len(split),current_windows=len(dataset),
                          official_pad7_windows=len(dataset)-extra,extra_windows=extra,
                          extra_fraction=extra/len(dataset),current_padded_positions=padding,
                          current_padding_fraction=padding/(len(dataset)*16),
                          official_padding_fraction=official_padding/((len(dataset)-extra)*16),
                          last_episode_action_second_execution_position_invalid=execution_masks))
    tree=cKDTree(feature_splits[0])
    valid_distance,_=tree.query(feature_splits[1],k=1,workers=2)
    threshold=float(np.percentile(valid_distance,95))
    results=[]; rows=[]
    for definition in a.rollout:
        label,folder=definition.split('=',1); folder=Path(folder)
        summary=json.loads((folder/'summary.json').read_text())
        records=json.loads((folder/'episodes.json').read_text())
        traces=np.load(folder/'trajectories.npz'); decisions=np.load(folder/'decisions.npz')
        chunk=summary['action_chunk']; all_distances=[]; continuity=[]; matched_continuity=[]
        for slot,record in enumerate(records):
            state=traces[f'{slot}_states'][:,:20].astype(np.float32)
            actions=traces[f'{slot}_actions']; n=len(actions)
            # Exclude states after completion; retain one query per executed step.
            previous=state[np.maximum(np.arange(n)-1,0)]
            current=state[:n]
            features=(np.stack([previous,current],axis=1)*scale+offset).reshape(n,-1)
            distances,_=tree.query(features,k=1,workers=2); all_distances.extend(distances)
            jumps=[]
            for j,t in enumerate(decisions['control_times']):
                t=int(t)
                if t>=n:break
                executed=min(chunk,n-t)
                plan=decisions['plans'][j,slot]
                np.testing.assert_array_equal(plan[1:1+executed],actions[t:t+executed])
                if j:
                    previous_plan=decisions['plans'][j-1,slot]
                    overlap=np.linalg.norm(previous_plan[1+chunk:]-plan[1:16-chunk],axis=-1)
                    jumps.extend(overlap.tolist());continuity.extend(overlap.tolist())
            delta=np.linalg.norm(np.diff(actions,axis=0),axis=-1)
            valid_plans=decisions['plans'][:(n+chunk-1)//chunk,slot]
            matched=matched_overlap(valid_plans,chunk)
            matched_continuity.extend(matched)
            row=dict(method=label,seed=record['seed'],success=record['success'],score=record['score'],
                     steps=n,nn_distance_mean=float(np.mean(distances)),
                     nn_distance_first50=float(np.mean(distances[:50])),
                     nn_distance_last50=float(np.mean(distances[-50:])),
                     fraction_above_expert_validation_p95=float(np.mean(distances>threshold)),
                     action_delta_mean_pixels=float(np.mean(delta)),
                     fraction_action_delta_under1pixel=float(np.mean(delta<1)),
                     overlapping_plan_change_mean_pixels=float(np.mean(jumps)),
                     matched_gap8_plan_change_mean_pixels=float(np.mean(matched)),
                     action_saturation_fraction=float(np.mean((actions<0)|(actions>512))))
            rows.append(row)
        results.append(dict(method=label,nn_distance=stats(all_distances),
                            fraction_above_expert_validation_p95=float(np.mean(np.asarray(all_distances)>threshold)),
                            overlapping_plan_change_pixels=stats(continuity),
                            matched_gap8_plan_change_pixels=stats(matched_continuity)))
    output=dict(status='VERIFIED',scope='descriptive offline audit; no training or teacher action queries',
                dataset_sha256=sha256(a.archive),normalizer_sha256=expected,
                alignment='all real windows action[1]=action[t], obs[-1]=obs[t]; rollout slices exactly match executed actions',
                window_audit=audit,expert_validation_nn_distance=stats(valid_distance),
                expert_validation_p95_threshold=threshold,rollouts=results,
                interpretation='NN distance measures observation coverage, not action correctness or a proven failure cause',
                seconds=time.perf_counter()-started)
    (a.output/'summary.json').write_text(json.dumps(output,indent=2))
    csv_write(a.output/'window_audit.csv',audit);csv_write(a.output/'per_scenario.csv',rows)
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
