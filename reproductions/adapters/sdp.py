"""Use native TEDi noise schedules and action buffers for CPS Push-T."""
from collections import deque

import numpy as np
import torch
from diffusion_policy.model.diffusion.conditional_unet1d_tedi import ConditionalUnet1D
from diffusion_policy.policy.schedulers import DDPMTEDiScheduler
from diffusion_policy.policy.tedi_unet_lowdim_policy import TEDiUnetLowdimPolicy

from reproductions.datasets.cps_tasks import TASKS


def create_sdp(settings, device):
    task = TASKS[settings.get("task", "pusht")]
    model = ConditionalUnet1D(
        input_dim=task.action_dim, global_cond_dim=task.obs_dim * settings["n_obs_steps"],
        diffusion_step_embed_dim=settings["diffusion_step_embed_dim"],
        down_dims=settings["down_dims"], kernel_size=5, n_groups=8, cond_predict_scale=True,
        horizon=settings["horizon"],
    )
    scheduler = DDPMTEDiScheduler(
        num_train_timesteps=settings["noise_steps"], beta_start=0.0001, beta_end=0.02,
        beta_schedule="squaredcos_cap_v2", variance_type="fixed_small",
        clip_sample=True, prediction_type="epsilon",
    )
    return TEDiUnetLowdimPolicy(
        model=model, noise_scheduler=scheduler, horizon=settings["horizon"],
        obs_dim=task.obs_dim, action_dim=task.action_dim,
        n_obs_steps=settings["n_obs_steps"], n_action_steps=settings["n_action_steps"],
        num_inference_steps=settings["noise_steps"], obs_as_global_cond=True,
        oa_step_convention=True, temporally_constant_weight=0.2,
        chunk_wise_weight=0.8, buffer_init=settings["buffer_init"],
    ).to(device)


class PushTSDPPolicy:
    def __init__(self, policy, device, task="pusht"):
        self.policy = policy
        self.device = device
        self.task = TASKS[task]
        self.history = deque(maxlen=policy.n_obs_steps)
        self.forward_calls = 0
        self.policy.model.register_forward_hook(self.count_forward)

    def count_forward(self, *args):
        self.forward_calls += 1

    def reset(self, batch_size, seed):
        self.batch_size = batch_size
        self.policy.reset_buffer()
        self.history.clear()
        self.forward_calls = 0

    def observe(self, latest):
        self.history.append(np.atleast_2d(latest))

    @torch.no_grad()
    def predict(self, obs):
        single = obs.ndim == 1
        states = np.atleast_2d(obs)
        if not self.history:
            self.history.extend([states] * self.history.maxlen)
        elif not np.array_equal(self.history[-1], states):
            raise RuntimeError("SDP needs observations from every simulator step")
        inputs = torch.from_numpy(np.stack(self.history, axis=1)).to(self.device)
        actions = self.policy.predict_action({"obs": inputs})["action"]
        if actions.shape != (self.batch_size, self.policy.n_action_steps, self.task.action_dim):
            raise RuntimeError("SDP action chunk shape changed")
        decoded = actions.cpu().numpy()
        if self.task.bounds is not None:
            decoded = decoded.clip(*self.task.bounds)
        return decoded[0] if single else decoded

    def get_stats(self):
        return {"model_forward_calls": self.forward_calls, "nfe": self.forward_calls,
                "action_chunk": self.policy.n_action_steps}


class GraphedTEDiUNet:
    """Replay upstream U-Net operators with static buffers for per-slot timesteps."""

    def __init__(self, forward):
        self.forward = forward
        self.graphs = {}

    def __call__(self, sample, timestep, local_cond=None, global_cond=None):
        tensors = (sample, timestep, local_cond, global_cond)
        signature = tuple(None if t is None else (tuple(t.shape), t.device, t.dtype) for t in tensors)
        if signature not in self.graphs:
            static = tuple(t.clone() if t is not None else None for t in tensors)
            device = sample.device
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.forward(*static)
            torch.cuda.current_stream(device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = self.forward(*static)
            self.graphs[signature] = (static, graph, output)
        static, graph, output = self.graphs[signature]
        for slot, value in zip(static, tensors, strict=True):
            if slot is not None:
                slot.copy_(value)
        graph.replay()
        return output.clone()


@torch.no_grad()
def verify_graph(adapter, observation):
    """Only retain graph replay when actions, noise buffers, and RNG match."""
    policy = adapter.policy
    original = policy.model.forward
    graph = GraphedTEDiUNet(original)
    batch = len(observation)
    inputs = {"obs": observation}

    def predict_twice():
        adapter.reset(batch, 42)
        rows = []
        for _ in range(2):
            plan = policy.predict_action(inputs)["action"]
            rows.append((plan.clone(), policy.action_buffer.clone(), policy.buffer_diff_steps.clone()))
        return rows, torch.get_rng_state(), torch.cuda.get_rng_state(adapter.device)

    execution = {"enabled": False, "batch_size": batch, "predictions_checked": 2}
    try:
        with torch.random.fork_rng(devices=[adapter.device]):
            torch.manual_seed(42)
            reference, cpu_rng, gpu_rng = predict_twice()
            policy.model.forward = graph
            torch.manual_seed(42)
            candidate, cpu_after, gpu_after = predict_twice()
            if not all(torch.equal(a, b) for ref, result in zip(reference, candidate, strict=True)
                       for a, b in zip(ref, result, strict=True)):
                raise RuntimeError("Graph changed the original policy output or buffer")
            if not torch.equal(cpu_rng, cpu_after) or not torch.equal(gpu_rng, gpu_after):
                raise RuntimeError("Graph changed RNG consumption")
        execution.update(enabled=True, exact_output_equal=True, exact_buffer_equal=True,
                         exact_rng_consumption_equal=True)
    except (RuntimeError, ValueError) as error:
        policy.model.forward = original
        execution.update(fallback="original_eager_forward", error=str(error))
    finally:
        adapter.reset(batch, 42)
    return execution
