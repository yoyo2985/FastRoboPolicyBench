"""Assess parallel in-process env stepping for the sim-dominated tasks.

Measures whether two robosuite envs can be stepped in two Python threads
faster than serially (i.e. whether the MuJoCo binding releases the GIL), and
whether the rewards stay identical to the serial protocol. Diagnostic only;
the formal evaluation entry is unchanged.

    .venv/cps-sdp/Scripts/python.exe tools/test_sim_parallel.py --task transport --steps 200
"""

import argparse
import os
from pathlib import Path
import sys
import threading
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproductions.optimization.run import environment  # noqa: E402

for entry in environment()["PYTHONPATH"].split(os.pathsep):
    if entry and entry not in sys.path:
        sys.path.insert(0, entry)
os.environ["MUJOCO_GL"] = "glfw"


def make_envs(task, count):
    from reproductions.datasets.cps_tasks import TASKS
    from reproductions.evaluation.task_envs import RoboSuiteStateEnv

    dataset = Path("datasets/cps_repro/multibench") / f"{task}_ph_low_dim_abs.hdf5"
    return [RoboSuiteStateEnv(task, dataset) for _ in range(count)], TASKS[task]


def hold_action():
    """A valid absolute action that holds the arms still (identity rotation)."""
    from reproductions.datasets.cps_tasks import decode_absolute_action

    arm = np.array([0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0])
    return decode_absolute_action(np.concatenate([arm, arm]), 2)


def run_serial(envs, seeds, steps):
    actions = [hold_action() for _ in envs]
    rewards = [[] for _ in envs]
    for i, env in enumerate(envs):
        env.seed(seeds[i])
        env.reset()
    started = perf_counter()
    for tick in range(steps):
        for i, env in enumerate(envs):
            _, reward, _, _ = env.step(actions[i])
            rewards[i].append(float(reward))
    return perf_counter() - started, rewards


def run_threaded(envs, seeds, steps):
    actions = [hold_action() for _ in envs]
    rewards = [[] for _ in envs]
    for i, env in enumerate(envs):
        env.seed(seeds[i])
        env.reset()
    barrier = threading.Barrier(len(envs))

    def worker(index):
        barrier.wait()
        for _ in range(steps):
            _, reward, _, _ = envs[index].step(actions[index])
            rewards[index].append(float(reward))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(envs))]
    started = perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return perf_counter() - started, rewards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="transport")
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    envs, _ = make_envs(args.task, 2)
    seeds = [13_200_000, 13_200_001]
    serial_s, serial_rewards = run_serial(envs, seeds, args.steps)
    threaded_s, threaded_rewards = run_threaded(envs, seeds, args.steps)
    identical = serial_rewards == threaded_rewards
    print(f"serial   {serial_s:8.3f} s for 2 x {args.steps} steps ({serial_s / (2 * args.steps) * 1e3:6.2f} ms/step)")
    print(f"threaded {threaded_s:8.3f} s ({threaded_s / (2 * args.steps) * 1e3:6.2f} ms/step)")
    print(f"speedup {serial_s / threaded_s:5.2f}x, rewards identical: {identical}")
    for env in envs:
        env.close()


if __name__ == "__main__":
    main()
