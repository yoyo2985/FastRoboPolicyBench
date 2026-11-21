"""Unified entry point for the current best fast policies.

Runs the frozen low-dim evaluator behind a small policy vocabulary:

    python -m reproductions.optimization.evaluate --task pusht --policy fast_dp
    python -m reproductions.optimization.evaluate --task transport --policy dp100
    python -m reproductions.optimization.evaluate --task all --policy all --episodes 10
    python -m reproductions.optimization.evaluate --task pusht --policy fast_dp --timing
    python -m reproductions.optimization.evaluate --task pusht --policy fast_dp --video-seed 13200000

`fast_dp` reads the per-task config under reproductions/configs/fast_diffusion/;
`dp100` is the strict DP-100/C8 baseline and `new12` the reuse controller, both
run through the same evaluator. Weights and datasets are checked against the
verified receipts before anything runs. Outputs go to
runs/optimization/evaluate/<tag>/<task>_<policy>/ so the directory name already
carries the task, policy and run label. Timing adds batch10 wall clock plus a
synchronized model trace; video recording currently supports Push-T only.
"""

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys

from reproductions.optimization.run import (ROOT, TASKS, asset_index, environment, json_from,
                                            sha256, write_json)

POLICIES = ("dp100", "fast_dp", "new12")
CONFIG_DIR = ROOT / "reproductions" / "configs" / "fast_diffusion"
TIMING_EPISODES = 10


def fast_config(task):
    path = CONFIG_DIR / f"{task}.json"
    if not path.is_file():
        raise ValueError(f"No fast-policy config for {task}; expected {path.relative_to(ROOT)}")
    config = json_from(path)
    for key in ("nfe", "action_chunk", "rollout_batch", "weight", "dataset"):
        if key not in config:
            raise ValueError(f"Fast-policy config for {task} is missing {key!r}")
    return config


def spec_for(task, policy):
    weights, datasets = asset_index()
    weight, dataset = weights[task]["weight"], datasets[task]["path"].replace("\\", "/")
    if policy == "fast_dp":
        config = fast_config(task)
        weight, dataset = config["weight"], config["dataset"]
        method, ddim = "ddim", (config["nfe"], config["action_chunk"])
    else:
        method, ddim = {"dp100": ("dp", None), "new12": ("new12", None)}[policy]
    return method, ddim, weight, dataset


def default_batch(task, fast=False):
    if fast:
        return fast_config(task)["rollout_batch"]
    return 2 if task in ("tool_hang", "transport") else 10


def build_command(task, policy, args, output, batch):
    method, ddim, weight, dataset = spec_for(task, policy)
    command = [sys.executable, "-m", "reproductions.evaluation.pusht", "--method", method,
               "--task", task, "--checkpoint", weight, "--dataset", dataset,
               "--output", str(output), "--episodes", str(args.episodes),
               "--seed-start", str(args.seed_start), "--inference-seed", "42",
               "--rollout-batch", str(batch), "--device", args.device]
    if ddim:
        command += ["--ddim-steps", str(ddim[0]), "--action-chunk", str(ddim[1])]
    if args.device == "cuda" and not args.no_cuda_graph:
        command += ["--baseline-cuda-graph"]
    if args.timing:
        command += ["--model-trace", "--batch10"]
    if args.video_seed is not None:
        command += ["--video-seed", str(args.video_seed)]
    return command


def verify_assets(task, policy, weight, dataset):
    weights, datasets = asset_index()
    problems = []
    for label, expected, entry in (("weight", weights[task]["sha256"], weight),
                                   ("dataset", datasets[task]["sha256"], dataset)):
        actual = sha256(ROOT / entry)
        if actual != expected:
            problems.append(f"{policy} {task} {label} {entry} differs from the verified receipt")
    if problems:
        raise ValueError("; ".join(problems))


def run_one(task, policy, args, tag):
    batch = args.rollout_batch or default_batch(task, fast=(policy == "fast_dp"))
    if args.video_seed is not None:
        batch = 1
    output = Path("runs/optimization/evaluate") / tag / f"{task}_{policy}"
    manifest = output.with_suffix(".launch.json")
    log = output.with_suffix(".log")
    if output.exists() or manifest.exists() or log.exists():
        raise FileExistsError(f"Evidence already exists for {output}; use a fresh --tag")
    output.parent.mkdir(parents=True, exist_ok=True)
    command = build_command(task, policy, args, output, batch)
    print(subprocess.list2cmdline(command), flush=True)
    if args.dry_run:
        return True
    weight, dataset = spec_for(task, policy)[2:]
    verify_assets(task, policy, weight, dataset)
    with log.open("x", encoding="utf-8") as stream:
        write_json(manifest, {"task": task, "policy": policy, "command": command,
                              "output": output.as_posix(), "weight": weight,
                              "dataset": dataset, "episodes": args.episodes,
                              "seed_start": args.seed_start, "rollout_batch": batch,
                              "timing": args.timing, "video_seed": args.video_seed,
                              "status": "PARTIAL",
                              "started_at_utc": datetime.now().astimezone().isoformat()})
        process = subprocess.run(command, cwd=ROOT, env=environment(), stdout=stream,
                                 stderr=subprocess.STDOUT, check=False)
    if process.returncode:
        print(f"FAILED {output.name}; log {log}", flush=True)
        return False
    write_json(manifest, {**json_from(manifest), "status": "VERIFIED", "returncode": 0})
    print(f"done {output.name}", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", nargs="+", choices=[*TASKS, "all"], required=True,
                        help="One or more task codes, or 'all'")
    parser.add_argument("--policy", nargs="+", choices=[*POLICIES, "all"], default=["fast_dp"],
                        help="Policy to run (default: fast_dp)")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=13_200_000)
    parser.add_argument("--rollout-batch", type=int, help="Override the per-task batch size")
    parser.add_argument("--tag", default=datetime.now().strftime("eval_%Y%m%d_%H%M"),
                        help="Run label for the output directory (default: timestamped)")
    parser.add_argument("--timing", action="store_true",
                        help="10 scenes with batch10 wall clock and a synchronized model trace")
    parser.add_argument("--video-seed", type=int, help="Record a video for this seed (Push-T only)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.video_seed is not None and args.task != ["pusht"]:
        parser.error("--video-seed currently supports Push-T only")
    if args.video_seed is not None and args.timing:
        parser.error("--video-seed and --timing are separate runs")
    if args.timing and args.episodes != 50:
        parser.error("--timing fixes its own 10 scenes; drop --episodes")
    tasks = list(TASKS) if "all" in args.task else args.task
    policies = list(POLICIES) if "all" in args.policy else args.policy
    if args.timing:
        args.episodes = TIMING_EPISODES
    if args.video_seed is not None:
        args.episodes, args.seed_start = 1, args.video_seed

    results = []
    for task in tasks:
        for policy in policies:
            results.append(run_one(task, policy, args, args.tag))
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
