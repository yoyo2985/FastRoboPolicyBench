"""Stage-level runtime profiling for the accepted fast policy (diagnostic only).

Mirrors the batched evaluation loop of reproductions/evaluation/pusht.py in an
instrumented copy so the frozen evaluation sources stay untouched. Runs in
eager mode (no CUDA graph) so every U-Net forward and scheduler step can be
attributed individually; formal performance numbers still come from the normal
entry point.

Stages (per decision batch):
  obs_prep        numpy history stacking (CPU wall)
  h2d             from_numpy().to(device) (CPU wall, launch + copy)
  forward_gpu     U-Net forwards, CUDA busy time via events
  scheduler_gpu   scheduler.step calls, CUDA busy time via events
  policy_wall     whole predict_action call (CPU wall, includes syncs)
  policy_residual policy_wall minus forward_gpu and scheduler_gpu
                  (normalization, denormalization, loop glue)
  d2h             .cpu().numpy() (CPU wall)
  convert         decode_absolute_action chunk conversion (CPU wall)
  sim             env.step calls for the chunk (CPU wall)
  observe         history observation + state copies (CPU wall)
  other           remaining per-decision wall time
Once per scene group: env_create, reset. Checkpoint writes are timed when they
occur. Outputs profile.json under runs/optimization/profile/<tag>/<task>_<config>/
and appends rows to reports/optimization/runtime_breakdown.csv.
"""

import argparse
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import random
from time import perf_counter
import sys

import numpy as np
import torch

from reproductions.optimization.run import (ROOT, asset_index, cases, json_from,
                                            sha256, write_json)


def prepare_environment():
    from reproductions.optimization.run import environment

    for entry in environment()["PYTHONPATH"].split(os.pathsep):
        if entry and entry not in sys.path:
            sys.path.insert(0, entry)
    os.environ["MUJOCO_GL"] = "glfw"


prepare_environment()
from reproductions.datasets.cps_tasks import TASKS as TASK_SPECS  # noqa: E402

BREAKDOWN = ROOT / "reports" / "optimization" / "runtime_breakdown.csv"
STAGES = ("obs_prep", "h2d", "forward_gpu", "scheduler_gpu", "policy_wall", "policy_residual",
          "d2h", "convert", "sim", "observe", "other")


def seed_inference(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def default_batch(task):
    return 2 if task in ("tool_hang", "transport") else 10


class StreamTimer:
    """Record CUDA event pairs around calls; settle at the end, per decision."""

    def __init__(self, device):
        self.device = device
        self.records = []  # (decision, stage, start_event, end_event)

    def wrap(self, owner, attribute, stage):
        original = getattr(owner, attribute)
        timer = self

        def wrapped(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            output = original(*args, **kwargs)
            end.record()
            timer.records.append((timer.decision, stage, start, end))
            return output

        setattr(owner, attribute, wrapped)
        return original

    def settle(self):
        torch.cuda.synchronize(self.device)
        totals = {}
        for decision, stage, start, end in self.records:
            entry = totals.setdefault(stage, {"total_ms": 0.0, "decisions": {}})
            ms = start.elapsed_time(end)
            entry["total_ms"] += ms
            entry["decisions"][decision] = entry["decisions"].get(decision, 0.0) + ms
        self.records.clear()
        return totals


def load_adapter(task, config, device, batch):
    spec = cases()[config]
    weights, datasets = asset_index()
    checkpoint = Path(weights[task]["weight"])
    dataset = Path(datasets[task]["path"].replace("\\", "/"))
    from reproductions.adapters.baselines import load_baseline
    from reproductions.adapters.fast_diffusion import load_fast_diffusion

    if spec.method == "ddim":
        adapter = load_fast_diffusion(checkpoint, torch.device("cpu"), task, spec.nfe,
                                      spec.chunk, rollout_batch=batch, use_graph=False)
    else:
        method = "new12" if config == "B0" else "dp"
        adapter = load_baseline(checkpoint, torch.device("cpu"), task, method)
    adapter.dp.to(device)
    adapter.device = device
    return adapter, checkpoint, dataset


class InstrumentedPolicy:
    """Replicates FrozenPolicy.predict with per-stage timers; counts stay honest."""

    def __init__(self, adapter, device, stream):
        self.adapter = adapter
        self.device = device
        self.stream = stream
        self.history = []
        self.maxlen = 2
        self.stages = {stage: [] for stage in STAGES}

    def reset(self, size, seed):
        self.adapter.reset(size, seed)
        self.history.clear()

    def observe(self, obs):
        self.history.append(np.atleast_2d(obs))
        if len(self.history) > self.maxlen:
            self.history.pop(0)

    @torch.no_grad()
    def predict(self, obs):
        values = {stage: 0.0 for stage in STAGES}
        tick = perf_counter()
        state = np.atleast_2d(obs)
        if not self.history:
            self.history.extend([state, state])
        stacked = np.stack(self.history, axis=1)
        values["obs_prep"] = perf_counter() - tick

        tick = perf_counter()
        x = torch.from_numpy(stacked).to(self.device)
        values["h2d"] = perf_counter() - tick

        inputs = {"obs": x}
        if self.adapter.task == "pusht":
            inputs["obs_mask"] = torch.ones_like(x, dtype=torch.bool)
        tick = perf_counter()
        with redirect_stdout(io.StringIO()):
            result = self.adapter.policy.predict_action(inputs)["action"]
        values["policy_wall"] = perf_counter() - tick

        tick = perf_counter()
        actions = (result[0] if obs.ndim == 1 else result).cpu().numpy()
        values["d2h"] = perf_counter() - tick
        for stage in STAGES:
            self.stages[stage].append(values[stage])
        return actions

    def get_stats(self):
        return self.adapter.get_stats()


def run_profile(task, config, scenes, seed_start, device, batch=None):
    spec = cases()[config]
    task_spec = TASK_SPECS[task]
    if batch is None:
        batch = default_batch(task)
    adapter, checkpoint, dataset = load_adapter(task, config, device, batch)
    stream = StreamTimer(device)
    stream.decision = 0
    stream.wrap(adapter.dp.model, "forward", "forward_gpu")
    stream.wrap(adapter.dp.noise_scheduler, "step", "scheduler_gpu")
    policy = InstrumentedPolicy(adapter, device, stream)

    from reproductions.evaluation.task_envs import BlockPushStateEnv, RoboSuiteStateEnv

    envs = []
    created = perf_counter()
    for _ in range(batch):
        if task == "pusht":
            from reproductions.evaluation.pusht import make_env
            envs.append(make_env())
        elif task == "blockpush":
            envs.append(BlockPushStateEnv())
        else:
            envs.append(RoboSuiteStateEnv(task, dataset))
    env_create_ms = (perf_counter() - created) * 1e3

    from reproductions.datasets.cps_tasks import decode_absolute_action

    convert = (lambda a: decode_absolute_action(a, task_spec.arms)) if task_spec.arms else (lambda a: a)

    from reproductions.evaluation.rollout import episode_score

    seed_inference(42)
    extra = {"reset": [], "checkpoint_write_ms": 0.0}
    decision = 0
    started = perf_counter()
    rows = []
    for scene in range(seed_start, seed_start + scenes, batch):
        count = min(batch, seed_start + scenes - scene)
        tick = perf_counter()
        initial = []
        for i in range(count):
            envs[i].seed(scene + i)
            initial.append(envs[i].reset())
        states = np.stack(initial)
        extra["reset"].append((perf_counter() - tick) * 1e3)
        policy.reset(count, 42)
        done = np.zeros(count, dtype=bool)
        rewards = [[] for _ in envs]
        tick_counter = 0
        while tick_counter < task_spec.max_steps and not done.all():
            wall = perf_counter()
            proposed = policy.predict(states.copy())
            values = policy.stages
            convert_ms = sim_ms = 0.0
            for step in range(min(proposed.shape[1], task_spec.max_steps - tick_counter)):
                for i in np.flatnonzero(~done):
                    tick = perf_counter()
                    action = convert(proposed[i, step])
                    convert_ms += perf_counter() - tick
                    tick = perf_counter()
                    obs, reward, done[i], _ = envs[i].step(action)
                    sim_ms += perf_counter() - tick
                    states[i] = obs
                    rewards[i].append(float(reward))
                    if done[i]:
                        break
                tick_counter += 1
                if not done.all():
                    tick = perf_counter()
                    policy.observe(states.copy())
                    values["observe"][-1] += perf_counter() - tick
            values["convert"][-1] = convert_ms
            values["sim"][-1] = sim_ms
            values["other"][-1] = max(0.0, perf_counter() - wall
                                      - sum(values[stage][-1] for stage in STAGES if stage != "other"))
            stream.decision = decision
            decision += 1
        for i in range(count):
            score, success = episode_score(task, rewards[i])
            rows.append({"seed": scene + i, "steps": len(rewards[i]), "score": score, "success": success})
    wall = perf_counter() - started
    gpu = stream.settle()
    policy_wall_ms = sum(policy.stages["policy_wall"]) * 1e3
    forward_ms = gpu.get("forward_gpu", {}).get("total_ms", 0.0)
    scheduler_ms = gpu.get("scheduler_gpu", {}).get("total_ms", 0.0)
    aggregates = {stage: sum(policy.stages[stage]) * 1e3 for stage in STAGES}
    aggregates["forward_gpu"] = forward_ms
    aggregates["scheduler_gpu"] = scheduler_ms
    # policy_residual is policy wall minus GPU busy within the policy call.
    aggregates["policy_residual"] = max(0.0, policy_wall_ms - forward_ms - scheduler_ms)
    aggregates["reset"] = sum(extra["reset"])
    aggregates["env_create"] = env_create_ms
    aggregates["checkpoint_write"] = extra["checkpoint_write_ms"]
    return {
        "task": task, "config": config, "method": spec.method, "nfe": spec.nfe, "chunk": spec.chunk,
        "batch": batch, "scenes": scenes, "seed_start": seed_start, "max_steps": task_spec.max_steps,
        "device": str(device), "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
        "checkpoint_sha256": sha256(ROOT / checkpoint), "dataset_sha256": sha256(ROOT / dataset),
        "wall_seconds": wall, "decisions": decision, "episodes": rows,
        "stages_ms": aggregates,
        "stage_share": {stage: round(aggregates[stage] / (wall * 1e3) * 100, 2) for stage in aggregates},
    }


def append_breakdown(profile, tag):
    import csv

    fields = ("tag", "task", "config", "method", "nfe", "chunk", "stage", "total_ms", "share_pct")
    exists = BREAKDOWN.is_file()
    with BREAKDOWN.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not exists:
            writer.writeheader()
        for stage, ms in profile["stages_ms"].items():
            writer.writerow({"tag": tag, "task": profile["task"], "config": profile["config"],
                             "method": profile["method"], "nfe": profile["nfe"], "chunk": profile["chunk"],
                             "stage": stage, "total_ms": round(ms, 3),
                             "share_pct": round(ms / (profile["wall_seconds"] * 1e3) * 100, 3)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASK_SPECS), required=True)
    parser.add_argument("--config", choices=sorted(cases()), required=True)
    parser.add_argument("--scenes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=13_200_000)
    parser.add_argument("--batch", type=int, help="Override the per-task rollout batch")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device != "cuda":
        raise ValueError("Stream timing requires a CUDA device")

    device = torch.device("cuda")
    output = Path("runs/optimization/profile") / args.tag / f"{args.task}_{args.config}"
    output.mkdir(parents=True, exist_ok=True)
    profile = run_profile(args.task, args.config, args.scenes, args.seed_start, device, args.batch)
    write_json(output / "profile.json", profile)
    append_breakdown(profile, args.tag)
    print(f"wall {profile['wall_seconds']:.1f} s over {profile['decisions']} decisions", flush=True)
    for stage, ms in profile["stages_ms"].items():
        print(f"  {stage:16s} {ms:9.1f} ms ({profile['stage_share'][stage]:5.1f}%)", flush=True)


if __name__ == "__main__":
    main()
