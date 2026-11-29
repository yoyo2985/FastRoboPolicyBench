"""Phase-2 epsilon schedulers; project adaptation, not unchanged Fast DP.

Multistep x0 conversion does not reproduce DDIM's per-step x0 clipping.
Thresholding is disabled: it is inappropriate for normalized robot actions.
Quality must be established in closed loop, even when training alphas match.
"""
import inspect
from types import MethodType
import torch


def configure_scheduler(dp, name, steps, chunk, order=2):
    from diffusers import DDPMScheduler
    original = dp.noise_scheduler
    if not isinstance(original, DDPMScheduler):
        raise ValueError('Configure a freshly loaded DDPM policy only')
    c = original.config
    if c.prediction_type != 'epsilon':
        raise ValueError('Only audited epsilon parameterization is supported')
    if not 1 <= steps <= c.num_train_timesteps:
        raise ValueError('Invalid inference budget')
    start = dp.n_obs_steps - int(dp.oa_step_convention)
    if dp.pred_action_steps_only or not 1 <= chunk <= dp.horizon - start:
        raise ValueError('Unsupported action horizon')
    common = dict(num_train_timesteps=c.num_train_timesteps,
                  trained_betas=original.betas.cpu().numpy(), prediction_type='epsilon')
    if name == 'ddim':
        from diffusers import DDIMScheduler
        scheduler = DDIMScheduler(**common, clip_sample=c.clip_sample,
                                  set_alpha_to_one=True, steps_offset=0)
    elif name in ('dpmpp', 'dpmpp_clip'):
        from diffusers import DPMSolverMultistepScheduler
        scheduler = DPMSolverMultistepScheduler(**common, solver_order=order,
                     algorithm_type='dpmsolver++', thresholding=False)
    elif name == 'unipc':
        from diffusers import UniPCMultistepScheduler
        scheduler = UniPCMultistepScheduler(**common, solver_order=order,
                                           thresholding=False)
    elif name == 'deis':
        from diffusers import DEISMultistepScheduler
        scheduler = DEISMultistepScheduler(**common, solver_order=order,
                                          thresholding=False)
    else:
        raise ValueError(name)
    if name == 'dpmpp_clip':
        # Project adaptation: project each epsilon-derived x0 into the same
        # normalized bounds as archived DDIM. This is NOT original DPM-Solver++.
        # diffusers dpmsolver++ convert_model_output returns x0, whereas plain
        # dpmsolver returns epsilon; the algorithm guard prevents wrong use.
        if scheduler.config.algorithm_type != 'dpmsolver++':
            raise ValueError('x0 projection requires dpmsolver++ conversion')
        convert = scheduler.convert_model_output
        clip_range = float(getattr(c, 'clip_sample_range', 1.0))
        def projected_model_output(*args, **kwargs):
            return convert(*args, **kwargs).clamp(-clip_range, clip_range)
        scheduler.convert_model_output = projected_model_output
    if not torch.equal(original.alphas_cumprod.cpu(), scheduler.alphas_cumprod.cpu()):
        raise ValueError('Training alphas changed')
    scheduler.set_timesteps(steps)
    ts = scheduler.timesteps.tolist()
    if len(ts) != steps or any(a <= b for a, b in zip(ts, ts[1:])):
        raise ValueError('Repeated or unordered inference timesteps')
    dp.noise_scheduler = scheduler
    dp.num_inference_steps, dp.n_action_steps, dp.kwargs = steps, chunk, {}
    accepts_generator = 'generator' in inspect.signature(scheduler.step).parameters

    @torch.no_grad()
    def conditional_sample(self, condition_data, condition_mask, local_cond=None,
                           global_cond=None, generator=None, past_acs=None, **kwargs):
        if past_acs is not None:
            raise ValueError('Phase2 fresh sampler does not support past_acs')
        if kwargs:
            raise ValueError('Unexpected scheduler kwargs: ' + str(kwargs))
        s = self.noise_scheduler
        s.set_timesteps(self.num_inference_steps)
        x = torch.randn(condition_data.shape, dtype=condition_data.dtype,
                        device=condition_data.device, generator=generator) * s.init_noise_sigma
        self.phase2_last_nfe = 0
        for t in s.timesteps:
            x[condition_mask] = condition_data[condition_mask]
            inp = s.scale_model_input(x, t)
            out = self.model(inp, t, local_cond=local_cond, global_cond=global_cond)
            self.phase2_last_nfe += 1
            step_kwargs = {'generator': generator} if accepts_generator else {}
            x = s.step(out, t, x, **step_kwargs).prev_sample
        x[condition_mask] = condition_data[condition_mask]
        if not torch.isfinite(x).all():
            raise FloatingPointError('Nonfinite generated action plan')
        return x

    dp.conditional_sample = MethodType(conditional_sample, dp)
    return dict(scheduler=name, scheduler_class=type(scheduler).__name__,
                timesteps=ts, nominal_steps=steps, action_chunk=chunk,
                solver_order=order if name != 'ddim' else 1,
                identical_training_alphas=True, config=dict(scheduler.config),
                project_x0_projection=(name == 'dpmpp_clip'),
                projection_note=('Project adaptation: epsilon-derived x0 clamped to original normalized action bounds before multistep update; not official DPM++' if name == 'dpmpp_clip' else 'none'),
                clipping_caution='DDIM clipping is not replicated by multistep solvers')
