"""Unified frozen Push-T scoring and behavior-checked media for the roster."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from reproductions.adapters.mip_policy import load_mip,sha256
from reproductions.adapters.flow_family import load_family
from reproductions.evaluation.pusht import make_env,TimedPolicy,evaluate,seed_inference
from reproductions.acceleration_methods.evaluate_mip import RecordedEnv,trace_digest,audit_media


def network_parameters(policy):
    modules=[getattr(policy,'flow',None),getattr(policy,'encoder',None)]
    if hasattr(policy,'dp'):modules.append(policy.dp.model)
    for name in ('net','adapter'):
        modules.append(getattr(getattr(policy,'policy',None),name,None))
    parameters={id(p):p for module in modules if module is not None for p in module.parameters()}
    return sum(p.numel() for p in parameters.values())


def evaluation_scope(output,seed):
    for parent in Path(output).resolve().parents:
        registry=parent/'independent_preregistration.json'
        if registry.exists() and 'independent' in Path(output).resolve().relative_to(parent).parts:
            registered=json.loads(registry.read_text())
            if seed not in registered['group_seed_starts']:
                raise ValueError('Independent seed not preregistered')
            return 'independent_frozen_test',sha256(registry)
    return 'observed_development_only',None


def selected_policy(a,device):
    if a.model=='family':
        policy=load_family(a.checkpoint,a.upstream,device,a.chunk,a.nfe)
        if a.initialization=='gaussian':
            if policy.config.loss_type=='mip':raise ValueError('MIP always uses zero initialization')
            policy.config.sample_mode='stochastic'
        return policy,policy.config.loss_type+'-'+str(policy.config.num_steps)+('-gaussian' if a.initialization=='gaussian' else '')
    if a.model=='mip3k':return load_mip(a.checkpoint,a.upstream,device,a.chunk),'mip3k'
    if a.model=='fast':
        from reproductions.adapters.fast_diffusion import load_fast_diffusion
        return load_fast_diffusion(a.checkpoint,device,'pusht',a.nfe or 20,a.chunk,rollout_batch=10),'fast'
    if a.model=='step':
        from reproductions.optimization.step_policy import load_step
        if not a.student:raise ValueError('STEP needs --student')
        return load_step(a.checkpoint,a.student,a.upstream,device,a.nfe or 4,a.chunk),'step'
    from reproductions.adapters.baselines import load_baseline
    policy=load_baseline(a.checkpoint,device,'pusht',a.model,rollout_batch=10)
    # The frozen evaluate() expects the same metadata its original CLI adds.
    policy.execution['parameter_count']=network_parameters(policy)
    return policy,a.model


def main():
    p = argparse.ArgumentParser(__doc__)
    for key in ('checkpoint', 'upstream', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--chunk', type=int, choices=(1, 2, 8), default=8)
    p.add_argument('--media', action='store_true')
    p.add_argument('--model',choices=('family','mip3k','dp','fast','new12','step','rti'),default='family')
    p.add_argument('--nfe',type=int)
    p.add_argument('--student',type=Path)
    p.add_argument('--initialization',choices=('zero','gaussian'),default='zero')
    p.add_argument('--seed-start',type=int,default=13600000)
    a = p.parse_args()
    scope,registry_hash=evaluation_scope(a.output,a.seed_start)
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device('cuda')
    snapshots, summaries, media_index = [], [], []
    video_slots = {0, 1, 2}
    for phase in ('statistics', 'media') if a.media else ('statistics',):
        directory = a.output/phase; directory.mkdir()
        seed_inference(42)
        policy,label = selected_policy(a,device)
        actual_chunk=policy.chunk
        records = []
        original = policy.predict
        def predict(obs):
            actions = original(obs)
            # Capture only the already-computed arrays. No extra model/RNG calls.
            records.append(dict(observation=np.asarray(obs).copy(), plan=getattr(policy,'last_plan',None),
                                actions=actions.copy(), stats=policy.get_stats()))
            return actions
        policy.predict = predict
        envs = []
        try:
            for slot in range(10):
                video = None
                cover = None
                if phase == 'media' and slot in video_slots:
                    import imageio.v2 as imageio
                    path = directory/f'seed_{a.seed_start+slot}.mp4'
                    cover = directory/f'seed_{a.seed_start+slot}_cover.png'
                    video = imageio.get_writer(path, format='FFMPEG', fps=10, codec='libx264')
                    media_index.append(dict(seed=a.seed_start+slot, slot=slot, batch=10,
                                            chunk=actual_chunk, nfe=a.nfe, fps=10, path=str(path), cover=str(cover),
                                            checkpoint_sha256=sha256(a.checkpoint), scope=scope+'_batch10'))
                envs.append(RecordedEnv(make_env(), video, cover))
            args = SimpleNamespace(task='pusht', method=label, checkpoint=a.checkpoint,
                                   inference_seed=42, seed_start=a.seed_start, episodes=10,
                                   rollout_batch=10, batch10=False, output=directory)
            evaluate(envs, TimedPolicy(policy, device), args, device)
            data = {f'{slot}_{key}': np.asarray(getattr(env, key)) for slot,env in enumerate(envs)
                    for key in ('states', 'actions', 'rewards', 'terminations')}
            np.savez_compressed(directory/'trajectories.npz', **data)
            np.savez_compressed(directory/'decisions.npz',
                                observations=np.stack([x['observation'] for x in records]),
                                **({'plans':np.stack([x['plan'] for x in records])} if records[0]['plan'] is not None else {}),
                                actions=np.stack([x['actions'] for x in records]),
                                control_times=np.arange(len(records))*actual_chunk,
                                episode_seeds=np.arange(a.seed_start, a.seed_start+10))
            snapshots.append(trace_digest(data))
            summary = json.loads((directory/'summary.json').read_text())
            call_rows=list(csv.DictReader((directory/'calls.csv').open()))
            nfes=[int(x['nfe']) for x in call_rows]
            independent=a.model in ('family','mip3k')
            weight_path=a.student if a.model=='step' else a.checkpoint
            summary.update(online_teacher_calls=0 if independent else None,
                           original_dp_unet_calls=0 if independent else sum(nfes),
                           nfe_per_decision=nfes[0] if len(set(nfes))==1 else None,
                           nfe_min=min(nfes),nfe_max=max(nfes),
                           encoder_forwards_per_decision=1 if independent else None,
                           action_chunk=actual_chunk,scope=scope,independent_registry_sha256=registry_hash,
                           video_enabled=phase=='media',trace_sha256=snapshots[-1],
                           policy_type=a.model,weight_sha256=sha256(weight_path))
            summary['initialization']=a.initialization if a.model=='family' else 'frozen_original_protocol'
            summary['parameter_count']=network_parameters(policy)
            (directory/'summary.json').write_text(json.dumps(summary, indent=2))
            summaries.append(summary)
            if phase == 'statistics':
                rows = json.loads((directory/'episodes.json').read_text())
                # Select media only after all quality statistics are saved.
                # Preserve at least one success and one failure when present.
                selected = [next((i for i,r in enumerate(rows) if r['success']), None),
                            next((i for i,r in enumerate(rows) if not r['success']), None),
                            min(range(len(rows)), key=lambda i: rows[i]['score'])]
                video_slots = set(i for i in selected if i is not None)
                for i in range(10):
                    if len(video_slots) == 3:
                        break
                    video_slots.add(i)
        finally:
            for env in envs:
                env.close()
    if a.media:
        matching = snapshots[0] == snapshots[1]
        parity = dict(status='VERIFIED' if matching else 'FAILED',
                      scope='full batch10 state/action/reward/done exact byte equality; excludes timing',
                      statistics_trace_sha256=snapshots[0], media_trace_sha256=snapshots[1],
                      behavior_equal=matching)
        (a.output/'media_parity.json').write_text(json.dumps(parity, indent=2))
        for row in media_index:
            row['sha256'] = sha256(row['path'])
            row['behavior_equal_to_statistics'] = matching
        (a.output/'media_index.json').write_text(json.dumps(media_index, indent=2))
        numerical = audit_media(a.output)
        if not numerical['behavior_equal']:
            raise RuntimeError('Video changed control behavior; retain diagnostic as FAILED')
    print(json.dumps(summaries[0], indent=2))


if __name__ == '__main__':
    main()
