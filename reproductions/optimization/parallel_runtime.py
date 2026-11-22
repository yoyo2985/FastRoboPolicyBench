"""Optional process-based physics benchmark; frozen evaluation stays unchanged.

python -m reproductions.optimization.parallel_runtime --task transport --scenes 2 --steps 40 --workers 0 2 --tag parallel_smoke
Worker startup/model loading are reported separately from reset-through-horizon.
"""
import argparse
import csv
from datetime import datetime
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

from reproductions.optimization.run import ROOT, environment, write_json


def dependencies():
    settings = environment()
    os.environ.update({k: settings[k] for k in ("MUJOCO_GL", "HF_HOME", "PYTHONPATH")})
    for entry in settings["PYTHONPATH"].split(os.pathsep):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def worker(connection, task, dataset, indices):
    envs = []
    try:
        dependencies()
        from reproductions.evaluation.task_envs import RoboSuiteStateEnv
        envs = [RoboSuiteStateEnv(task, Path(dataset)) for _ in indices]
        connection.send(("ok", None))
        while True:
            command, payload = connection.recv()
            if command == "close":
                break
            if command == "reset":
                rows = []
                for index, env in zip(indices, envs):
                    env.seed(payload + index)
                    rows.append(env.reset())
            elif command == "step":
                rows = [env.step(action)[:3] for env, action in zip(envs, payload)]
            else:
                raise ValueError(command)
            connection.send(("ok", rows))
    except BaseException:
        try:
            connection.send(("error", traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        for env in envs:
            env.close()
        connection.close()


class PhysicsBatch:
    def __init__(self, task, dataset, size, workers):
        self.envs, self.children, self.links, self.groups = [], [], [], []
        try:
            if workers == 0:
                from reproductions.evaluation.task_envs import RoboSuiteStateEnv
                for _ in range(size):
                    self.envs.append(RoboSuiteStateEnv(task, dataset))
            else:
                context = mp.get_context("spawn")
                for group in range(min(workers, size)):
                    indices = list(range(size))[group::min(workers, size)]
                    parent, child = context.Pipe()
                    process = context.Process(target=worker, args=(child, task, str(dataset), indices))
                    process.start()
                    child.close()
                    self.children.append(process)
                    self.links.append(parent)
                    self.groups.append(indices)
                for link in self.links:
                    self.receive(link)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def receive(link):
        if not link.poll(180):
            raise TimeoutError("Physics worker exceeded 180 seconds")
        status, result = link.recv()
        if status != "ok":
            raise RuntimeError(result)
        return result

    def reset(self, seed):
        if self.envs:
            result = []
            for i, env in enumerate(self.envs):
                env.seed(seed + i)
                result.append(env.reset())
            return result
        for link in self.links:
            link.send(("reset", seed))
        return self.collect()

    def collect(self):
        result = [None] * sum(map(len, self.groups))
        for link, indices in zip(self.links, self.groups):
            for index, value in zip(indices, self.receive(link), strict=True):
                result[index] = value
        return result

    def step(self, actions):
        if self.envs:
            return [env.step(action)[:3] for env, action in zip(self.envs, actions)]
        for link, indices in zip(self.links, self.groups):
            link.send(("step", actions[indices]))
        return self.collect()

    def close(self):
        for env in self.envs:
            env.close()
        for link in self.links:
            try:
                link.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self.children:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        for link in self.links:
            link.close()


def run(args, policy_name, workers, output):
    import hashlib
    import numpy as np
    import torch
    from reproductions.optimization.evaluate import spec_for
    from reproductions.adapters.baselines import load_baseline
    from reproductions.adapters.fast_diffusion import load_fast_diffusion
    from reproductions.datasets.cps_tasks import TASKS, decode_absolute_action
    from reproductions.evaluation.rollout import episode_score
    from reproductions.evaluation.pusht import TimedPolicy, seed_inference

    method, ddim, checkpoint, dataset = spec_for(args.task, policy_name)
    device = torch.device("cuda")
    started = perf_counter()
    if method == "ddim":
        model = load_fast_diffusion(ROOT / checkpoint, device, args.task, *ddim,
                                    rollout_batch=args.scenes, use_graph=True)
    else:
        model = load_baseline(ROOT / checkpoint, device, args.task, "dp",
                              rollout_batch=args.scenes, use_graph=True)
    policy = TimedPolicy(model, device)
    model_load = perf_counter() - started
    started = perf_counter()
    physics = PhysicsBatch(args.task, ROOT / dataset, args.scenes, workers)
    creation = perf_counter() - started
    traces = hashlib.sha256()
    rewards = [[] for _ in range(args.scenes)]
    try:
        # FrozenPolicy.reset clears history but does not seed torch. Match the
        # existing batch10 benchmark's explicit inference RNG initialization.
        seed_inference(42)
        started = perf_counter()
        states = np.stack(physics.reset(args.seed_start))
        traces.update(states.tobytes())
        policy.reset(args.scenes, 42)
        tick = 0
        limit = min(args.steps or TASKS[args.task].max_steps, TASKS[args.task].max_steps)
        while tick < limit:
            proposed = policy.predict(states.copy())
            if not np.isfinite(proposed).all():
                raise ValueError("Nonfinite policy actions")
            for step in range(min(proposed.shape[1], limit - tick)):
                actions = decode_absolute_action(proposed[:, step], TASKS[args.task].arms)
                rows = physics.step(actions)
                states = np.stack([row[0] for row in rows])
                traces.update(states.tobytes())
                traces.update(actions.tobytes())
                for index, (_, reward, done) in enumerate(rows):
                    if done:
                        raise RuntimeError("Unexpected done: benchmark assumes ignore_done environments")
                    rewards[index].append(float(reward))
                tick += 1
                if policy.observe is not None:
                    policy.observe(states.copy())
        wall = perf_counter() - started
        episodes = []
        for index, values in enumerate(rewards):
            score, success = episode_score(args.task, values)
            episodes.append(dict(seed=args.seed_start + index, score=score, success=bool(success),
                                 steps=len(values), rewards=values))
        record = dict(task=args.task, policy=policy_name, workers=workers, scenes=args.scenes,
                      steps=tick, seed_start=args.seed_start, inference_seed=42,
                      model_load_seconds=model_load, environment_create_seconds=creation,
                      wall_seconds=wall, model_ms=sum(row["prediction_ms"] for row in policy.calls),
                      trajectory_sha256=traces.hexdigest(), episodes=episodes,
                      protocol="reset-through-fixed-horizon; ordered states/actions; centralized CUDA graph policy",
                      status="DONE")
        write_json(output, record)
        print(f"{args.task} {policy_name} workers={workers}: {wall:.3f}s success={sum(e['success'] for e in episodes)}/{args.scenes}", flush=True)
        return record
    finally:
        physics.close()
        del policy, model
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("transport", "tool_hang"), required=True)
    parser.add_argument("--policy", nargs="+", choices=("dp100", "fast_dp"), default=["dp100", "fast_dp"])
    parser.add_argument("--scenes", type=int, default=10)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--workers", nargs="+", type=int, default=[0, 2, 4])
    parser.add_argument("--seed-start", type=int, default=13200000)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if args.scenes < 1 or any(w < 0 for w in args.workers) or (args.steps is not None and args.steps < 1):
        parser.error("scenes/steps must be positive and workers nonnegative")
    dependencies()
    os.chdir(ROOT)
    output = ROOT / "runs/parallel_runtime" / args.tag / args.task
    output.mkdir(parents=True, exist_ok=False)
    protocol = {**vars(args), "started_at": datetime.now().astimezone().isoformat(), "status": "RUNNING"}
    write_json(output / "protocol.json", protocol)
    results = []
    try:
        for policy in args.policy:
            reference = None
            for workers in args.workers:
                result = run(args, policy, workers, output / f"{policy}_w{workers}.json")
                if workers == 0:
                    reference = result
                if reference:
                    result["matches_serial_trajectory"] = result["trajectory_sha256"] == reference["trajectory_sha256"]
                    result["speedup_vs_serial"] = reference["wall_seconds"] / result["wall_seconds"]
                    write_json(output / f"{policy}_w{workers}.json", result)
                    if not result["matches_serial_trajectory"]:
                        raise RuntimeError("Parallel trajectory differs from serial; retain evidence and stop")
                results.append(result)
    except BaseException:
        write_json(output / "protocol.json", {**protocol, "status": "FAILED", "error": traceback.format_exc()})
        raise
    write_json(output / "comparison.json", {"status": "DONE", "runs": results})
    fields = ("task", "policy", "workers", "scenes", "steps", "wall_seconds", "model_ms",
              "environment_create_seconds", "matches_serial_trajectory", "speedup_vs_serial")
    with (output / "comparison.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    write_json(output / "protocol.json", {**protocol, "status": "DONE"})


if __name__ == "__main__":
    main()
