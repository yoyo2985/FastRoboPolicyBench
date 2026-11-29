"""CPU numerical/interface smoke only: not a trained-policy quality result."""
import json
from types import SimpleNamespace
import torch
from diffusers import DDPMScheduler
from reproductions.phase2_optimization.samplers import configure_scheduler


def main():
    rows = []
    for name in ('ddim', 'dpmpp', 'unipc', 'deis'):
        calls = []
        def model(x, t, **kwargs):
            calls.append(int(t))
            return torch.zeros_like(x)
        dp = SimpleNamespace(noise_scheduler=DDPMScheduler(num_train_timesteps=100,
                             beta_schedule='squaredcos_cap_v2', clip_sample=True),
                             n_obs_steps=2, oa_step_convention=True,
                             pred_action_steps_only=False, horizon=16, model=model)
        try:
            metadata = configure_scheduler(dp, name, 6, 8)
        except ImportError as exc:
            rows.append(dict(scheduler=name, status='NOT_AVAILABLE', reason=str(exc)))
            continue
        data = torch.zeros(2, 16, 2)
        mask = torch.zeros_like(data, dtype=torch.bool)
        mask[:, 0] = True
        data[:, 0] = .25
        value = dp.conditional_sample(data, mask, generator=torch.Generator().manual_seed(42))
        assert torch.isfinite(value).all()
        assert torch.equal(value[mask], data[mask])
        assert len(calls) == dp.phase2_last_nfe == 6
        assert calls == metadata['timesteps']
        rows.append(dict(scheduler=name, actual_nfe=len(calls),
                         timesteps=calls, status='CPU_INTERFACE_ONLY'))
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
