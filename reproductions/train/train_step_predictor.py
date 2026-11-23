"""Train the official lowdim STEP Transformer on causal Push-T windows.

This adaptation uses executed-action history and the frozen DP normalizer.
It is not the upstream combined-policy feedback protocol. Validate closed loop
before claiming method reproduction or policy quality.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from reproductions.datasets.episodes import load_pusht, episode_split
from reproductions.datasets.step_windows import StepWindows
from reproductions.optimization.step_smoke import STEP_COMMIT


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(__doc__)
    for key in ('archive', 'teacher', 'upstream', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--max-batches', type=int, default=0, help='Nonzero marks a functional smoke only')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--model-width', type=int, default=128)
    p.add_argument('--blocks', type=int, default=2)
    p.add_argument('--history', type=int, default=16)
    p.add_argument('--warmup-steps', type=int, default=500)
    p.add_argument('--resume', type=Path)
    p.add_argument('--target-updates', type=int)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if min(a.epochs, a.batch_size) < 1 or a.max_batches < 0:
        p.error('Invalid training limits')
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    upstream = a.upstream.resolve()
    revision = subprocess.check_output(['git', '-c', f'safe.directory={upstream.as_posix()}',
                                        '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != STEP_COMMIT:
        raise ValueError('Unreviewed official STEP revision')
    sys.path.insert(0, str(upstream))
    from diffusion_policy.model.action_predictor.action_predictor_transformer import ActionPredictorTransformer
    # Only load the project-receipted teacher; never deserialize arbitrary weights.
    receipts = json.loads(Path('reports/public_baseline_receipts_20261120.json').read_text())
    expected = next(row['sha256'] for row in receipts if row['task'] == 'pusht')
    if digest(a.teacher) != expected:
        raise ValueError('Teacher hash does not match verified receipt')
    payload = torch.load(a.teacher, map_location='cpu', weights_only=False)
    cfg = payload['cfg']['policy']
    horizon, nobs = int(cfg['horizon']), int(cfg['n_obs_steps'])
    if horizon != 16 or nobs != 2 or int(cfg['obs_dim']) != 20:
        raise ValueError('Re-audit changed Push-T interface')
    states = payload['state_dicts']['ema_model']
    norm = {key: states['normalizer.params_dict.' + key].to(a.device)
            for key in ('obs.scale', 'obs.offset', 'action.scale', 'action.offset')}
    episodes = load_pusht(a.archive)
    train, valid = episode_split(episodes, a.seed, .1)
    loaders = [DataLoader(StepWindows(split, horizon, nobs, a.history), batch_size=a.batch_size,
                          shuffle=i == 0, num_workers=0) for i, split in enumerate((train, valid))]
    model = ActionPredictorTransformer(2, 20, horizon, nobs, a.history,
                                       d_model=a.model_width, n_layers=a.blocks).to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    resume_steps = 0
    if a.resume:
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            restored = torch.load(a.resume, map_location=a.device, weights_only=True)
        if restored['metadata']['teacher_sha256'] != expected:
            raise ValueError('Resume teacher mismatch')
        model.load_state_dict(restored['model'], strict=True)
        optimizer.load_state_dict(restored['optimizer'])
        resume_steps = restored.get('actual_steps', restored['metadata']['total_optimizer_steps'])
        for group in optimizer.param_groups:
            group['lr'] = group['initial_lr'] = 1e-4
    total_steps = a.epochs * (min(len(loaders[0]), a.max_batches) if a.max_batches else len(loaders[0]))
    if a.target_updates:
        total_steps = a.target_updates - resume_steps
        if total_steps <= 0:
            raise ValueError('Target must exceed restored optimizer step')
    warmup = min(a.warmup_steps, max(0, total_steps - 1))
    def rate(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return .5 * (1 + math.cos(math.pi * min(1, (step - warmup) / max(1, total_steps - warmup))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    a.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(status='RUNNING', scope='functional_real_data_smoke' if a.max_batches else 'training',
                    git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    step_commit=revision, teacher_sha256=expected, dataset_sha256=digest(a.archive),
                    arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                    train_episodes=[e.episode_id for e in train], validation_episodes=[e.episode_id for e in valid],
                    history_protocol='executed_actions_strictly_before_control_time',
                    first_action_index=nobs - int(cfg.get('oa_step_convention', False)),
                    normalizer='frozen_teacher_ema', closed_loop_tested=False)
    metadata.update(torch=str(torch.__version__), parameters=sum(p.numel() for p in model.parameters()),
                    device=a.device, gpu=torch.cuda.get_device_name() if a.device.startswith('cuda') else None,
                    total_optimizer_steps=total_steps, warmup_steps=warmup)
    metadata.update(resume_steps=resume_steps, resume_sha256=digest(a.resume) if a.resume else None,
                    restoration='model_and_adamw; new_phase_scheduler; RNG_and_sampler_reseeded' if a.resume else 'fresh')
    metadata['source_hashes'] = {str(path): digest(path) for path in
                               (Path(__file__), Path('reproductions/datasets/step_windows.py'))}
    (a.output / 'manifest.json').write_text(json.dumps(metadata, indent=2))
    best, start, actual_steps = float('inf'), time.perf_counter(), resume_steps
    def save_checkpoint(path, epoch):
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        normalizer={k: v.cpu() for k,v in norm.items()}, metadata=metadata, epoch=epoch,
                        actual_steps=actual_steps, torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if a.device.startswith('cuda') else []),path)
    if a.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(a.epochs):
        losses = []
        for phase, loader in enumerate(loaders):
            model.train(phase == 0)
            total, count = 0., 0
            for batch_index, batch in enumerate(loader):
                obs = batch['obs'].to(a.device).float() * norm['obs.scale'] + norm['obs.offset']
                hist = batch['prev_action'].to(a.device).float() * norm['action.scale'] + norm['action.offset']
                hist = hist.masked_fill(~batch['history_valid'].to(a.device)[..., None], 0)
                target = batch['action'].to(a.device).float() * norm['action.scale'] + norm['action.offset']
                mask = batch['target_valid'].to(a.device)[..., None].expand_as(target)
                with torch.set_grad_enabled(phase == 0):
                    pred = model(hist, obs)
                    loss = (pred - target).square()[mask].mean()
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite predictor loss')
                    if phase == 0:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        optimizer.step()
                        scheduler.step()
                        actual_steps += 1
                        if actual_steps in (2000,3000):
                            save_checkpoint(a.output/f'step_{actual_steps}.pt',epoch)
                elements = int(mask.sum())
                total += float(loss.detach()) * elements
                count += elements
                if a.max_batches and batch_index + 1 >= a.max_batches:
                    break
                if phase == 0 and a.target_updates and actual_steps >= a.target_updates:
                    break
            losses.append(total / count)
        row = dict(epoch=epoch, train_mse=losses[0], validation_mse=losses[1], seconds=time.perf_counter() - start,
                   optimizer_steps=actual_steps, learning_rate=optimizer.param_groups[0]['lr'],
                   peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None)
        with (a.output / 'loss.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)
        if losses[1] < best:
            best = losses[1]
            save_checkpoint(a.output/'best.pt',epoch)
        if a.target_updates and actual_steps >= a.target_updates:
            break
    metadata.update(status='VERIFIED' if a.max_batches else 'TRAINING_COMPLETE', best_validation_mse=best,
                    seconds=time.perf_counter() - start, checkpoint_sha256=digest(a.output / 'best.pt'))
    metadata['actual_steps'] = actual_steps
    (a.output / 'manifest.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
