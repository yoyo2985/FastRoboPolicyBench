"""Reuse a published CPS EMA policy with the official DDIM scheduler."""
from contextlib import redirect_stdout
import io

import torch

from reproductions.adapters.baselines import load_baseline
from reproductions.datasets.cps_tasks import TASKS
from scripts.archive.cuda_graph_execution import verify_and_install_graph
from scripts.archive.dp_rollout_execution import profiler_free_sampler


def configure_ddim(dp, task, num_inference_steps, action_chunk):
    """Switch only scheduler, denoising budget, and post-sampling action length."""
    from diffusers import DDIMScheduler, DDPMScheduler

    original = dp.noise_scheduler
    if not isinstance(original, DDPMScheduler) or original.config.prediction_type != "epsilon":
        raise ValueError("Expected the locked epsilon-predicting DDPM checkpoint")
    train_steps = original.config.num_train_timesteps
    if not 1 <= num_inference_steps <= train_steps:
        raise ValueError(f"DDIM requires 1 to {train_steps} inference steps")
    start = dp.n_obs_steps - int(dp.oa_step_convention)
    if dp.pred_action_steps_only or dp.horizon - start != TASKS[task].future:
        raise ValueError("Unexpected archived action horizon or first action index")
    if not 1 <= action_chunk <= dp.horizon - start:
        raise ValueError(f"Action chunk must fit in the {dp.horizon - start} future actions")
    if dp.obs_dim != TASKS[task].obs_dim or dp.action_dim != TASKS[task].action_dim:
        raise ValueError("EMA checkpoint dimensions do not match the selected task")
    config = original.config
    ddim = DDIMScheduler(
        num_train_timesteps=train_steps, beta_start=config.beta_start, beta_end=config.beta_end,
        beta_schedule=config.beta_schedule, trained_betas=original.betas.cpu().numpy(),
        clip_sample=config.clip_sample, prediction_type=config.prediction_type,
        set_alpha_to_one=True, steps_offset=0,
    )
    if not torch.equal(original.alphas_cumprod.cpu(), ddim.alphas_cumprod):
        raise ValueError("DDIM changed the trained forward-noise process")
    ddim.set_timesteps(num_inference_steps)
    schedule = ddim.timesteps.tolist()
    if len(schedule) != num_inference_steps or not all(
            0 <= b < a < train_steps for a, b in zip(schedule, schedule[1:])):
        raise ValueError("Invalid official DDIM inference timesteps")

    dp.noise_scheduler = ddim
    dp.num_inference_steps = num_inference_steps
    dp.n_action_steps = action_chunk
    dp.kwargs = {"eta": 0.0, "use_clipped_model_output": False}
    return {
        "scheduler": "ddim", "scheduler_class": type(ddim).__name__, "num_inference_steps": num_inference_steps,
        "action_chunk": action_chunk, "first_action_index": start, "eta": 0.0,
        "set_alpha_to_one": True, "use_clipped_model_output": False, "steps_offset": 0,
        "prediction_type": config.prediction_type, "initial_noise_sigma": float(ddim.init_noise_sigma),
        "timesteps": schedule, "identical_training_alphas": True,
    }


def load_fast_diffusion(checkpoint, device, task, num_inference_steps, action_chunk,
                        rollout_batch=1, use_graph=False):
    # Load the strict published EMA with the same path as DP-100. Configure the
    # cheap sampler before visiting CUDA to avoid verifying the former 100-step sampler.
    adapter = load_baseline(checkpoint, torch.device("cpu"), task, "dp")
    dp = adapter.dp
    execution = configure_ddim(dp, task, num_inference_steps, action_chunk)
    dp.conditional_sample, _ = profiler_free_sampler(dp)
    dp.to(device)
    adapter.device = device
    adapter.method = "ddim"
    adapter.chunk = action_chunk
    execution["parameter_count"] = sum(value.numel() for value in dp.model.parameters())
    execution["graph"] = {"enabled": False}
    if use_graph and device.type == "cuda":
        obs = torch.zeros((rollout_batch, dp.n_obs_steps, dp.obs_dim), device=device)
        inputs = {"obs": obs}
        if task == "pusht":
            inputs["obs_mask"] = torch.ones_like(obs, dtype=torch.bool)
        with redirect_stdout(io.StringIO()):
            execution["graph"] = verify_and_install_graph(dp, inputs, False)
    adapter.execution = execution
    return adapter
