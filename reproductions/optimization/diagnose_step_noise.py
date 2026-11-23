"""Paired held-out demonstration diagnostics; never treats expert MSE as success."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from reproductions.datasets.episodes import load_pusht, episode_split
from reproductions.datasets.step_windows import StepWindows
from reproductions.optimization.step_policy import load_step


def main():
    p = argparse.ArgumentParser(__doc__)
    for k in ('teacher', 'student', 'archive', 'upstream', 'output'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--samples', type=int, default=512)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(4)
    _, valid = episode_split(load_pusht(a.archive), 42, .1)
    windows = StepWindows(valid, 16, 2, 16)
    indices = np.linspace(0, len(windows)-1, min(a.samples, len(windows)), dtype=int)
    policy = load_step(a.teacher, a.student, a.upstream, torch.device('cuda'))
    dp, predictor = policy.dp, policy.policy.predictor
    rows = []
    for first in range(0, len(indices), 32):
        chosen = indices[first:first+32]
        samples = [windows[int(i)] for i in chosen]
        def tensor(key):
            return torch.as_tensor(np.stack([s[key] for s in samples]), device='cuda')
        obs = tensor('obs').float()
        hist = dp.normalizer['action'].normalize(tensor('prev_action').float())
        hist.masked_fill_(~tensor('history_valid')[..., None], 0)
        target = dp.normalizer['action'].normalize(tensor('action').float())
        valid_mask = tensor('target_valid')
        with torch.no_grad():
            pred = predictor(hist, dp.normalizer['obs'].normalize(obs))
            for seed in (42, 43):
                variants = {'predictor': pred}
                for steps in (2, 4):
                    dp.num_inference_steps = dp.init_trajectory_steps = steps
                    dp.noise_scheduler.set_timesteps(steps)
                    t0 = int(dp.noise_scheduler.timesteps[0])
                    alpha = dp.noise_scheduler.alphas_cumprod[t0].to('cuda')
                    # Same joint action/observation random stream as released inpainting sampler.
                    torch.manual_seed(seed)
                    noise = torch.randn(len(samples), 16, dp.action_dim+dp.obs_dim, device='cuda')
                    variants[f'noisy{steps}'] = alpha.sqrt()*pred + (1-alpha).sqrt()*noise[..., :2]
                    for warm in (True, False):
                        torch.manual_seed(seed)
                        out = dp.predict_action({'obs': obs}, init_action=dp.normalizer['action'].unnormalize(pred) if warm else None)
                        variants[f'step{steps}' if warm else f'ddim{steps}'] = dp.normalizer['action'].normalize(out['action_pred'])
                for name, value in variants.items():
                    square = (value-target).square()
                    physical = (dp.normalizer['action'].unnormalize(value)-tensor('action')).square()
                    for j, index in enumerate(chosen):
                        row = dict(sample=int(index), episode_id=samples[j]['episode_id'], control_time=samples[j]['control_time'], seed=seed, method=name)
                        for label, sl in [('all', slice(None)), ('execute2', slice(1,3)), ('next2', slice(3,5)), ('far', slice(5,None))]:
                            mask = valid_mask[j, sl, None].expand_as(square[j, sl])
                            row[label+'_mse'] = float(square[j, sl][mask].mean()) if mask.any() else None
                        row['physical_mse'] = float(physical[j][valid_mask[j]].mean())
                        row['x_mse'] = float(square[j,:,0][valid_mask[j]].mean())
                        row['y_mse'] = float(square[j,:,1][valid_mask[j]].mean())
                        rows.append(row)
    a.output.mkdir(parents=True, exist_ok=False)
    with (a.output/'samples.csv').open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={}
    for name in sorted({r['method'] for r in rows}):
        group=[r for r in rows if r['method']==name]
        summary[name]={k:float(np.mean([r[k] for r in group if r[k] is not None])) for k in ('all_mse','execute2_mse','next2_mse','far_mse','physical_mse','x_mse','y_mse')}
    result=dict(status='VERIFIED', scope='heldout expert states only; two noise seeds; no quality claim', samples=len(indices),
                student_sha256=hashlib.sha256(a.student.read_bytes()).hexdigest(), summary=summary)
    (a.output/'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
