"""Matched-budget official MIP/Flow/PSD/MF training; historical MIP entry unchanged."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from reproductions.adapters.mip_policy import MIP_COMMIT, sha256
from reproductions.adapters.flow_family import components
from reproductions.train.train_mip import StatefulBatches
from reproductions.datasets.episodes import load_pusht, episode_split
from reproductions.datasets.policy_windows import PolicyWindows


def main():
    p = argparse.ArgumentParser(__doc__)
    for key in ('upstream', 'archive', 'teacher', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--method', choices=('mip','flow','psd','mf'), required=True)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--stop-after', type=int, default=10000)
    p.add_argument('--max-seconds', type=float, default=1800)
    p.add_argument('--resume', type=Path)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--prefix-weight', type=float, default=1.0)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--init-family', type=Path)
    p.add_argument('--student-labels', type=Path)
    p.add_argument('--mixture', type=float, default=.25)
    a = p.parse_args()
    if a.steps not in (10000,20000) or not 1 <= a.stop_after <= a.steps or a.prefix_weight < 1:
        p.error('This frozen short-run protocol is 10000 updates')
    torch.set_num_threads(4)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    device = torch.device('cuda')
    receipts = json.loads(Path('reports/public_baseline_receipts_20261120.json').read_text())
    expected = next(row['sha256'] for row in receipts if row['task'] == 'pusht')
    if sha256(a.teacher) != expected:
        raise ValueError('Unverified normalizer source')
    teacher = torch.load(a.teacher, map_location='cpu', weights_only=False)
    cfg = teacher['cfg']['policy']
    if (cfg['horizon'], cfg['n_obs_steps'], cfg['obs_dim'], cfg['action_dim']) != (16, 2, 20, 2):
        raise ValueError('Teacher interface changed')
    if 2-int(cfg.get('oa_step_convention', False)) != 1:
        raise ValueError('Expected execution index 1')
    state = teacher['state_dicts']['ema_model']
    norm = {k: state['normalizer.params_dict.'+k].to(device)
            for k in ('obs.scale', 'obs.offset', 'action.scale', 'action.offset')}
    del teacher, state
    episodes = load_pusht(a.archive)
    train, valid = episode_split(episodes, 42, .1)
    datasets = [PolicyWindows(split) for split in (train, valid)]
    # Preload normalized windows to CPU; no I/O workers or mutable sample state.
    tensors = []
    for dataset in datasets:
        samples = [dataset[i] for i in range(len(dataset))]
        obs = torch.from_numpy(np.stack([x['obs'] for x in samples])).float()
        act = torch.from_numpy(np.stack([x['action'] for x in samples])).float()
        mask = torch.from_numpy(np.stack([x['target_valid'] for x in samples]))
        tensors.append((obs * norm['obs.scale'].cpu() + norm['obs.offset'].cpu(),
                        act * norm['action.scale'].cpu() + norm['action.offset'].cpu(), mask))
    flow, encoder, config, loss_fn, sampler, interpolant = components(a.upstream,a.method,device,a.steps)
    from mip.scheduler import WarmupAnnealingScheduler
    delta_schedule=WarmupAnnealingScheduler(a.steps,warmup_ratio=.2,rampup_ratio=.5)
    ema_flow, ema_encoder = deepcopy(flow).requires_grad_(False), deepcopy(encoder).requires_grad_(False)
    if a.init_family:
        initial = torch.load(a.init_family,map_location='cpu',weights_only=False)
        for model,key in ((flow,'ema_flow'),(encoder,'ema_encoder'),(ema_flow,'ema_flow'),(ema_encoder,'ema_encoder')):
            model.load_state_dict(initial[key],strict=True)
    params = list(flow.parameters()) + list(encoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=a.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.steps)
    batches = StatefulBatches(len(datasets[0]), config.batch_size, a.seed)
    manifest = dict(status='RUNNING', scope='phase2_project_prefix_weighted_flow_adaptation', method=a.method, mip_commit=MIP_COMMIT,
                    git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    arguments={k: str(v) for k, v in vars(a).items()}, config=asdict(config),
                    teacher_sha256=expected, archive_sha256=sha256(a.archive),
                    train_episodes=[e.episode_id for e in train], validation_episodes=[e.episode_id for e in valid],
                    windows=[len(x) for x in datasets], normalization='frozen_DP_EMA', action_index=1,
                    padding='author pad_before1 pad_after7; boundary repeats; original loss unmasked; validation masked',
                    input='20D keypoints18 then agent2; two observations ending at control_time',
                    network='official ChiUNet model_dim128 dim_mult[1,2,2] emb256 + official MLPEncoder',
                    torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                    parameters=sum(x.numel() for x in params), closed_loop_verified=False,
                    max_training_seconds=a.max_seconds, total_schedule_updates=a.steps,
                    source_hashes={str(path): sha256(path) for path in
                                   (Path(__file__), Path('reproductions/adapters/mip_policy.py'), Path('reproductions/adapters/flow_family.py'), Path('reproductions/datasets/policy_windows.py'),
                                    Path('reproductions/datasets/step_windows.py'), Path('reproductions/datasets/episodes.py'))})
    if a.init_family:manifest['initial_family_sha256']=sha256(a.init_family)
    if a.student_labels:
        manifest['student_labels_sha256']=sha256(a.student_labels)
        manifest['student_label_fraction']=a.mixture
    split_bytes = json.dumps([manifest['train_episodes'], manifest['validation_episodes']]).encode()
    import hashlib
    manifest['split_sha256'] = hashlib.sha256(split_bytes).hexdigest()
    step, best, prior_seconds = 0, float('inf'), 0.
    if a.resume:
        saved = torch.load(a.resume, map_location='cpu', weights_only=False)
        for key in ('seed', 'prefix_weight', 'lr', 'steps'):
            if saved['manifest']['arguments'][key] != str(getattr(a,key)):
                raise ValueError('Resume objective changed: '+key)
        for key in ('archive_sha256', 'teacher_sha256', 'split_sha256', 'mip_commit', 'source_hashes', 'method'):
            if saved['manifest'][key] != manifest[key]:
                raise ValueError('Resume provenance changed: '+key)
        for key, model in [('flow', flow), ('encoder', encoder), ('ema_flow', ema_flow), ('ema_encoder', ema_encoder)]:
            model.load_state_dict(saved[key], strict=True)
        optimizer.load_state_dict(saved['optimizer']); scheduler.load_state_dict(saved['scheduler'])
        batches.load_state_dict(saved['sampler'])
        random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng']); torch.cuda.set_rng_state_all(saved['cuda_rng'])
        step, best, prior_seconds = saved['step'], saved['best'], saved['training_seconds']
        manifest['resume'] = dict(path=str(a.resume), sha256=sha256(a.resume), mode='full_state_including_sample_cursor')
    a.output.mkdir(parents=True, exist_ok=bool(a.resume))
    if not a.resume and (a.output/'manifest.json').exists():
        raise FileExistsError(a.output)
    from reproductions.phase2_optimization.archive_source import archive_sources
    manifest['source_snapshot']=archive_sources(a.output,[Path(__file__),Path('reproductions/phase2_optimization/archive_source.py'),Path('reproductions/phase2_optimization/train_student_states.py'),Path('reproductions/adapters/flow_family.py'),Path('reproductions/adapters/mip_policy.py'),Path('reproductions/datasets/policy_windows.py'),Path('reproductions/datasets/step_windows.py'),Path('reproductions/datasets/episodes.py')])
    (a.output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    torch.cuda.reset_peak_memory_stats(); start = time.perf_counter()

    def elapsed():
        return prior_seconds + time.perf_counter()-start

    def save(name):
        target = a.output/name
        payload = dict(flow=flow.state_dict(), encoder=encoder.state_dict(), ema_flow=ema_flow.state_dict(),
                       ema_encoder=ema_encoder.state_dict(), optimizer=optimizer.state_dict(),
                       scheduler=scheduler.state_dict(), normalizer={k: v.cpu() for k,v in norm.items()},
                       sampler=batches.state_dict(), torch_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state_all(), numpy_rng=np.random.get_state(),
                       python_rng=random.getstate(), step=step, best=best, manifest=manifest,
                       training_seconds=elapsed(), amp=None)
        temporary = target.with_suffix('.partial')
        torch.save(payload, temporary); temporary.replace(target)
        return target

    @torch.no_grad()
    def validate():
        ema_flow.eval(); ema_encoder.eval()
        sums = np.zeros(16); counts = np.zeros(16)
        obs, act, masks = tensors[1]
        # Encoder's eval mode has no noise/dropout; sampler is deterministic.
        for i in range(0, len(obs), 128):
            x, y, mask = obs[i:i+128].to(device), act[i:i+128].to(device), masks[i:i+128].to(device)
            pred = sampler(config, ema_flow, ema_encoder, torch.zeros_like(y), x)
            errors = (pred-y).square().mean(-1)
            sums += (errors*mask).sum(0).cpu().numpy()
            counts += mask.sum(0).cpu().numpy()
        positions = sums/counts
        return dict(validation_masked_mse=float(sums.sum()/counts.sum()),
                    execution_first2_mse=float(sums[1:3].sum()/counts[1:3].sum()),
                    position_mse=positions.tolist())

    recent = []
    while step < a.stop_after and elapsed() < a.max_seconds:
        ids = batches.next()
        obs, act, _ = tensors[0]
        x, y = obs[ids].to(device), act[ids].to(device)
        flow.train(); encoder.train(); optimizer.zero_grad(set_to_none=True)
        delta=float(delta_schedule(step))
        if a.method != 'flow': raise ValueError('Phase2 prefix objective only supports Flow')
        t = torch.empty((len(ids),), device=device).uniform_(0, 1)
        z = torch.empty_like(y).normal_(0, 1)
        embedding = encoder(x, None)
        xt = interpolant.calc_It(t, z, y)
        target = interpolant.calc_It_dot(t, z, y)
        prediction = flow.get_velocity(t, xt, embedding)
        weights = torch.ones((1,16,1),device=device)
        weights[:,1:9] = a.prefix_weight
        loss = config.loss_scale * ((prediction-target).square()*weights).sum()/(weights.sum()*len(ids))
        info = dict(prefix_weight=a.prefix_weight)
        if not torch.isfinite(loss):
            save(f'failed_{step}.pt'); raise ValueError('Nonfinite MIP loss')
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, config.grad_clip_norm, error_if_nonfinite=True)
        optimizer.step(); scheduler.step()
        with torch.no_grad():
            for dst, src in zip(list(ema_flow.parameters())+list(ema_encoder.parameters()), params, strict=True):
                dst.lerp_(src, 1-config.ema_rate)
        step += 1
        recent.append(float(loss.detach()))
        if step % 25 == 0:
            row = dict(step=step, loss=float(np.mean(recent)), grad_norm=float(grad),
                       lr=optimizer.param_groups[0]['lr'], training_seconds=elapsed(),
                       peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(), delta_t=delta,
                       **{'last_'+k:float(v) for k,v in info.items()})
            recent.clear()
            with (a.output/'train.jsonl').open('a') as stream:
                stream.write(json.dumps(row)+'\n')
            print(json.dumps(row), flush=True)
        if step == 100 or step % 1000 == 0 or step == a.stop_after:
            row = dict(step=step, training_seconds=elapsed(), **validate())
            if row['validation_masked_mse'] < best:
                best = row['validation_masked_mse']; save('best.pt')
            with (a.output/'validation.jsonl').open('a') as stream:
                stream.write(json.dumps(row)+'\n')
            print(json.dumps(row), flush=True)
            # Only best and last full checkpoints retained to bound storage.
    path = save('last.pt')
    manifest.update(status='PHASE_CHECKPOINT' if step < a.steps else 'SHORT_TRAINING_COMPLETE',
                    actual_updates=step, training_seconds=elapsed(), best_validation_mse=best,
                    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(), final_sha256=sha256(path))
    (a.output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
