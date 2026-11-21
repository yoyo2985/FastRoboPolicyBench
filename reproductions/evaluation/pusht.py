"""Run a state policy on the historical Push-T simulator and seed protocol."""
import argparse
from contextlib import ExitStack, redirect_stdout
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from reproductions.datasets.cps_tasks import TASKS, decode_absolute_action, load_task
from reproductions.datasets.episodes import Normalization
from reproductions.evaluation.rollout import episode_score, rollout_episode


def load_bc(checkpoint, device, task="pusht", action_chunk=1):
    from reproductions.adapters.bc_rnn import PushTBCPolicy
    from reproductions.train.bc_rnn_smoke import create_algo

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("task", "pusht") != task:
        raise ValueError("Checkpoint task does not match evaluation task")
    spec = TASKS[task]
    _, algo = create_algo(saved["settings"], device, spec.obs_dim, spec.action_dim)
    algo.deserialize(saved["algorithm"])
    algo.set_eval()
    norm = Normalization(**{name: np.asarray(value, dtype=np.float32)
                            for name, value in saved["normalization"].items()})
    return PushTBCPolicy(algo, norm, device, action_chunk=action_chunk, bounds=spec.bounds)


def load_act(checkpoint, device, task="pusht"):
    from reproductions.adapters.act import PushTACTPolicy, create_act

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["settings"].get("task", "pusht") != task:
        raise ValueError("Checkpoint task does not match evaluation task")
    act = create_act(saved["settings"], device)
    act.load_state_dict(saved["model"], strict=True)
    act.eval()
    norm = Normalization(**{name: np.asarray(value, dtype=np.float32)
                            for name, value in saved["normalization"].items()})
    return PushTACTPolicy(act, norm, device, task)


def load_sdp(checkpoint, device, task="pusht"):
    from reproductions.adapters.sdp import PushTSDPPolicy, create_sdp

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["settings"].get("task", "pusht") != task:
        raise ValueError("Checkpoint task does not match evaluation task")
    sdp = create_sdp(saved["settings"], device)
    sdp.load_state_dict(saved["model"], strict=True)
    sdp.to(device).eval()
    return PushTSDPPolicy(sdp, device, task)


def observation(obs):
    raw = np.asarray(obs)
    if raw.shape != (40,) or not np.all(raw[20:] == 1):
        raise ValueError("CPS Push-T requires 20 state values with full keypoint visibility")
    return raw[:20].astype(np.float32)


def make_env():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    from matplotlib import colormaps
    from diffusion_policy.env.pusht.pusht_env import PushTEnv
    from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
    from diffusion_policy.env.pusht.pymunk_keypoint_manager import PymunkKeypointManager

    # Supply the upstream default colors through the published constructor
    # because matplotlib removed cm.get_cmap. Keypoint sampling is unchanged.
    colors = {name: (np.array(colormaps["tab10"].colors[i]) * 255).astype(np.uint8)
              for i, name in enumerate(("block", "agent"))}
    manager = PymunkKeypointManager.create_from_pusht_env(PushTEnv(), color_map=colors)
    return PushTKeypointsEnv(legacy=True, keypoint_visible_rate=1.0, agent_keypoints=False,
                            render_size=256, **manager.kwargs)


class TimedPolicy:
    def __init__(self, policy, device):
        self.policy = policy
        self.device = device
        self.observe = getattr(policy, "observe", None)

    def reset(self, batch_size, seed):
        self.policy.reset(batch_size, seed)
        self.calls = []

    def predict(self, obs):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = perf_counter()
        actions = self.policy.predict(obs)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (perf_counter() - start) * 1e3
        stats = self.policy.get_stats()
        self.calls.append({
            "call": len(self.calls) + 1, "prediction_ms": elapsed_ms,
            "actions_offered": actions.shape[-2], "model_forward_calls": stats.get("model_forward_calls"),
            "nfe": stats.get("nfe"),
        })
        return actions

    def get_stats(self):
        return self.policy.get_stats()


def seed_inference(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ci95(successes, n):
    z = 1.959963984540054
    proportion = successes / n
    divisor = 1 + z * z / n
    mean = (proportion + z * z / (2 * n)) / divisor
    width = z * math.sqrt(proportion * (1 - proportion) / n + z * z / (4 * n**2)) / divisor
    return [0.0 if successes == 0 else max(0.0, mean - width),
            1.0 if successes == n else min(1.0, mean + width)]


def run_one(env, policy, scene, inference_seed, after_step=None, task="pusht"):
    spec = TASKS[task]
    transform = (lambda a: decode_absolute_action(a, spec.arms)) if spec.arms else (lambda a: a)
    return rollout_episode(
        task, env, policy, max_steps=spec.max_steps, scene_seed=scene, inference_seed=inference_seed,
        observation=observation if task == "pusht" else (lambda x: x),
        action=transform, after_step=after_step,
    )


def statistics(values):
    return dict(mean=float(np.mean(values)), median=float(np.median(values)),
                p95=float(np.percentile(values, 95))) if values else None


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate(env, policy, args, device):
    rows = []
    calls = []
    started = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    seed_inference(args.inference_seed)
    for scene in range(args.seed_start, args.seed_start + args.episodes, args.rollout_batch):
        if args.rollout_batch == 1:
            begin = perf_counter()
            row = run_one(env, policy, scene, args.inference_seed, task=args.task)
            row["wall_seconds"] = perf_counter() - begin
            group = [row]
            counts = []
            remaining = row["steps"]
            for call in policy.calls:
                executed = min(remaining, call["actions_offered"])
                counts.append(executed)
                remaining -= executed
            if remaining != 0:
                raise RuntimeError("Environment step and action counts do not match")
        else:
            n = min(args.rollout_batch, args.seed_start + args.episodes - scene)
            group, counts, group_seconds = batched_rollout(env[:n], policy, args.task, scene, args.inference_seed)
            if args.batch10 and scene == args.seed_start and n == 10:
                write_batch10(args, policy, group, counts, group_seconds)
        rows.extend(group)
        last_forward, last_nfe = 0, 0
        for call, executed in zip(policy.calls, counts, strict=True):
            forwards, nfe = call["model_forward_calls"], call["nfe"]
            calls.append({
                **call, "seed": scene, "actions_executed": executed,
                "model_forward_calls": forwards - last_forward if forwards is not None else None,
                "nfe": nfe - last_nfe if nfe is not None else None,
            })
            last_forward, last_nfe = forwards, nfe
        for row in group:
            print(f"seed={row['seed']} score={row['score']:.6f} steps={row['steps']} success={row['success']}", flush=True)
        if len(rows) % 10 == 0 and len(rows) < args.episodes:
            write_json(args.output / "partial_episodes.json", rows)
    wall = perf_counter() - started
    wins = sum(row["success"] for row in rows)
    summary = {
        "status": "DONE", "task": args.task, "method": args.method, "episodes": len(rows),
        "seed_start": args.seed_start, "seed_end": args.seed_start + len(rows) - 1,
        "inference_seed": args.inference_seed, "success_count": wins,
        "success_rate": wins / len(rows), "wilson_95": ci95(wins, len(rows)),
        "mean_score": float(np.mean([r["score"] for r in rows])),
        "evaluation_wall_seconds": wall, "rollout_batch": args.rollout_batch,
        "timing_scope": f"synchronized batch{args.rollout_batch} adapter predict, includes IO",
        "prediction_ms_all_calls": statistics([c["prediction_ms"] for c in calls]),
        "prediction_ms_first_call": statistics([c["prediction_ms"] for c in calls if c["call"] == 1]),
        "prediction_ms_excluding_first_6_calls_per_episode": statistics(
            [c["prediction_ms"] for c in calls if c["call"] > 6]
        ),
        "amortized_ms_per_executed_control": sum(c["prediction_ms"] for c in calls) / sum(
            c["actions_executed"] for c in calls
        ),
        "forward_calls": sum(c["model_forward_calls"] or 0 for c in calls),
        "nfe": sum(c["nfe"] or 0 for c in calls),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "device": str(device), "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    if args.method == "ddim":
        execution = policy.policy.execution
        summary.update({key: execution[key] for key in ("scheduler", "num_inference_steps", "action_chunk", "eta", "parameter_count")})
    elif args.method in {"dp", "rti", "old10", "new12"}:
        summary["parameter_count"] = policy.policy.execution["parameter_count"]
    with args.checkpoint.open("rb") as stream:
        summary["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(args.output / "episodes.json", rows)
    with (args.output / "calls.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(calls[0]))
        writer.writeheader()
        writer.writerows(calls)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def write_video(env, policy, args):
    import imageio.v2 as imageio

    seed_inference(args.inference_seed)
    with imageio.get_writer(args.output / f"seed_{args.video_seed}.mp4", fps=10, codec="libx264") as video:
        row = run_one(env, policy, args.video_seed, args.inference_seed,
                      after_step=lambda: video.append_data(env.render(mode="rgb_array")))
    write_json(args.output / "video_episode.json", row)


def make_task_env(args):
    if args.task == "pusht":
        return make_env()
    from reproductions.evaluation.task_envs import BlockPushStateEnv, RoboSuiteStateEnv

    return BlockPushStateEnv() if args.task == "blockpush" else RoboSuiteStateEnv(args.task, args.dataset)


def batched_rollout(envs, policy, task_name, first_seed, inference_seed):
    spec = TASKS[task_name]
    obs_transform = observation if task_name == "pusht" else (lambda value: value)
    convert = (lambda a: decode_absolute_action(a, spec.arms)) if spec.arms else (lambda a: a)
    size = len(envs)
    start = perf_counter()
    initial = []
    for i, env in enumerate(envs):
        env.seed(first_seed + i)
        initial.append(obs_transform(env.reset()))
    states = np.stack(initial)
    policy.reset(size, inference_seed)
    done = np.zeros(size, dtype=bool)
    rewards = [[] for _ in envs]
    walls = np.zeros(size)
    counts = []
    tick = 0
    while tick < spec.max_steps and not done.all():
        proposed = policy.predict(states.copy())
        if (proposed.ndim != 3 or proposed.shape[0] != size or proposed.shape[1] == 0
                or proposed.shape[2] != spec.action_dim or not np.isfinite(proposed).all()):
            raise ValueError("Policy did not return a finite batch of valid actions")
        executed = 0
        for step in range(min(proposed.shape[1], spec.max_steps - tick)):
            for i in np.flatnonzero(~done):
                obs, reward, done[i], _ = envs[i].step(convert(proposed[i, step]))
                states[i] = obs_transform(obs)
                rewards[i].append(float(reward))
                executed += 1
                if done[i]:
                    walls[i] = perf_counter() - start
            tick += 1
            if policy.observe is not None:
                policy.observe(states.copy())
            if done.all():
                break
        counts.append(executed)
    elapsed = perf_counter() - start
    results = []
    for i, row in enumerate(rewards):
        score, success = episode_score(task_name, row)
        first_success = next((j for j in range(1, len(row)+1) if episode_score(task_name, row[:j])[1]), None) if success else None
        results.append({"seed": first_seed+i, "score": score, "success": success, "rewards": row,
                        "first_success_step": first_success, "steps": len(row),
                        "wall_seconds": float(walls[i] or elapsed)})
    return results, counts, elapsed


def batch10_benchmark(policy, args, device):
    """Time one policy batch of 10, with in-process serial physics steps."""
    with ExitStack() as stack:
        envs = []
        for _ in range(10):
            env = make_task_env(args)
            stack.callback(env.close)
            envs.append(env)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        seed_inference(args.inference_seed)
        details, counts, elapsed = batched_rollout(envs, policy, args.task, args.seed_start, args.inference_seed)
        write_batch10(args, policy, details, counts, elapsed)


def write_batch10(args, policy, details, counts, elapsed):
    result = {"task": args.task, "method": args.method, "batch_size": 10, "seed_start": args.seed_start,
              "steps_per_episode": [row["steps"] for row in details], "decisions": len(counts),
              "wall_seconds": elapsed, "policy_counters": policy.get_stats(),
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(policy.device)
              if policy.device.type == "cuda" else None,
              "scope": "batched policy, serial in-process simulator, reset through completion/horizon; no init/close/render"}
    write_json(args.output / "batch10.json", result)
    print(f"Batch10 rollout seconds: {elapsed:.6f}", flush=True)


@torch.no_grad()
def model_trace(policy, args, device):
    """Time models on one fixed demonstration, with input tensors preloaded."""
    raw_policy = policy.policy
    episodes = load_task(args.dataset or Path("datasets/cps_repro/pusht-official.zip"), args.task)
    source = next((episode for episode in episodes if len(episode.obs) >= 160),
                  max(episodes, key=lambda episode: len(episode.obs)))
    raw = torch.from_numpy(source.obs[:160]).to(device)
    count = len(raw)
    two_frames = torch.stack((torch.cat((raw[:1], raw[:-1]), dim=0), raw), dim=1).unsqueeze(1)
    visible = torch.ones_like(two_frames, dtype=torch.bool)
    if args.method.startswith("bc-rnn"):
        states = torch.from_numpy(raw_policy.norm.encode_obs(source.obs[:count])).to(device)
        chunk = raw_policy.action_chunk
        def forward(i):
            return torch.stack([raw_policy.algo.get_action({"state": states[i:i+1]})
                                for _ in range(chunk)], dim=1)
    elif args.method == "act":
        from reproductions.adapters.act import act_inputs
        states = torch.from_numpy(raw_policy.norm.encode_obs(source.obs[:count])).to(device)
        chunk = raw_policy.policy.config.n_action_steps
        def forward(i):
            return raw_policy.policy.predict_action_chunk(act_inputs(states[i:i+1], raw_policy.policy))[:, :chunk]
    elif args.method in {"sdp", "sdp-c2"}:
        chunk = raw_policy.policy.n_action_steps
        def forward(i):
            return raw_policy.policy.predict_action({"obs": two_frames[i]})["action"]
    else:
        chunk = raw_policy.chunk
        def forward(i):
            values = {"obs": two_frames[i]}
            if args.task == "pusht":
                values["obs_mask"] = visible[i]
            with redirect_stdout(io.StringIO()):
                return raw_policy.policy.predict_action(values)["action"]

    raw_policy.reset(1, args.inference_seed)
    seed_inference(args.inference_seed)
    for i in range(6):
        forward(min(i * chunk, count-1))
    raw_policy.reset(1, args.inference_seed)
    seed_inference(args.inference_seed)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    rows = []
    for i in range(0, count, chunk):
        previous_nfe = raw_policy.get_stats()["nfe"]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        result = forward(i)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = (perf_counter() - start) * 1000
        if not torch.isfinite(result).all():
            raise RuntimeError("Model timed an invalid result")
        rows.append({"control_step": i, "ms": elapsed, "nfe": raw_policy.get_stats()["nfe"] - previous_nfe})
    report = {"scope": "batch1 preloaded recorded state, synchronized; excludes env and action CPU transfer",
              "task": args.task, "method": args.method, "demonstration_episode_id": source.episode_id,
              "warmup_decisions": 6, "model_device": str(device), "control_steps": count,
              "chunk": chunk, "first_ms": rows[0]["ms"], "first_nfe": rows[0]["nfe"],
              "decision_ms": statistics([r["ms"] for r in rows]),
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
              "ms_per_control": sum(r["ms"] for r in rows) / count, "calls": rows}
    write_json(args.output / "model_trace.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    loaders = {"bc-rnn": load_bc, "bc-rnn-c2": lambda ck, dev, task: load_bc(ck, dev, task, 2),
               "act": load_act, "sdp": load_sdp, "sdp-c2": load_sdp}
    parser.add_argument("--method", choices=[*loaders, "dp", "rti", "old10", "new12", "ddim"], required=True)
    parser.add_argument("--ddim-steps", type=int)
    parser.add_argument("--action-chunk", type=int)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--inference-seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--video-seed", type=int)
    parser.add_argument("--task", choices=TASKS, default="pusht")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--batch10", action="store_true")
    parser.add_argument("--model-trace", action="store_true")
    parser.add_argument("--rollout-batch", type=int, default=1)
    parser.add_argument("--baseline-cuda-graph", action="store_true")
    parser.add_argument("--sdp-cuda-graph", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1 or args.rollout_batch < 1:
        parser.error("--episodes must be positive")
    if args.method == "ddim":
        if args.ddim_steps is None or not 1 <= args.ddim_steps <= 100:
            parser.error("DDIM requires --ddim-steps between 1 and 100")
        if args.action_chunk is None or not 1 <= args.action_chunk <= TASKS[args.task].future:
            parser.error("DDIM requires --action-chunk within the task's future action horizon")
    elif args.ddim_steps is not None or args.action_chunk is not None:
        parser.error("--ddim-steps and --action-chunk require --method ddim")
    if TASKS[args.task].arms and args.dataset is None:
        parser.error("--dataset is required for Robosuite task environment metadata")
    if args.video_seed is not None and args.task != "pusht":
        parser.error("--video-seed currently supports Push-T")
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    if args.method in loaders:
        model = loaders[args.method](args.checkpoint, device, args.task)
        if args.method in {"sdp", "sdp-c2"}:
            expected = 2 if args.method == "sdp-c2" else 8
            if model.policy.n_action_steps != expected:
                raise ValueError("SDP checkpoint and requested action chunk do not match")
        if args.method in {"sdp", "sdp-c2"} and args.sdp_cuda_graph and device.type == "cuda":
            from reproductions.adapters.sdp import verify_graph

            inputs = torch.zeros((args.rollout_batch, model.policy.n_obs_steps, TASKS[args.task].obs_dim), device=device)
            write_json(args.output / "sdp_execution.json", verify_graph(model, inputs))
    elif args.method == "ddim":
        from reproductions.adapters.fast_diffusion import load_fast_diffusion

        model = load_fast_diffusion(args.checkpoint, device, args.task, args.ddim_steps, args.action_chunk,
                                    rollout_batch=min(args.rollout_batch, args.episodes),
                                    use_graph=args.baseline_cuda_graph)
        write_json(args.output / "baseline_execution.json", model.execution)
    else:
        from reproductions.adapters.baselines import load_baseline

        model = load_baseline(args.checkpoint, device, args.task, args.method,
                              rollout_batch=args.rollout_batch, use_graph=args.baseline_cuda_graph)
        parameters = {id(value): value for value in model.dp.model.parameters()}
        for name in ("net", "adapter"):
            side = getattr(model.policy, name, None)
            if side is not None:
                parameters.update((id(value), value) for value in side.parameters())
        model.execution["parameter_count"] = sum(value.numel() for value in parameters.values())
        write_json(args.output / "baseline_execution.json", model.execution)
    policy = TimedPolicy(model, device)
    with ExitStack() as stack:
        envs = []
        for _ in range(min(args.episodes, args.rollout_batch)):
            env = make_task_env(args)
            stack.callback(env.close)
            envs.append(env)
        evaluate(envs[0] if args.rollout_batch == 1 else envs, policy, args, device)
        if args.video_seed is not None:
            write_video(envs[0], policy, args)
    if args.batch10 and not (args.output / "batch10.json").exists():
        try:
            batch10_benchmark(policy, args, device)
        except (MemoryError, ValueError, RuntimeError) as error:
            message = str(error)
            if not isinstance(error, MemoryError) and not any(
                signal in message.lower() for signal in ("allocate memory", "out of memory")
            ):
                raise
            write_json(args.output / "batch10_error.json", {
                "status": "BLOCKED", "task": args.task, "method": args.method,
                "reason": message, "seed_start": args.seed_start,
            })
            print(f"Batch10 BLOCKED: {message}", flush=True)
    if args.model_trace:
        model_trace(policy, args, device)


if __name__ == "__main__":
    main()
