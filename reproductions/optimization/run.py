"""Run the frozen CPS few-step matrix with the existing isolated evaluator."""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "reports/optimization/experiment_matrix.csv"
TASKS = ("pusht", "blockpush", "lift", "can", "square", "tool_hang", "transport")
INITIAL_TASKS = ("pusht", "blockpush", "transport")
DEVELOPMENT_SEED = 13_000_000
FIRST_NEW_SEED = 13_200_000
PHASES = {"smoke": 1, "screen": 10, "dev50": 50, "timing": 10, "independent": None}
EVALUATION_SOURCES = (
    "reproductions/adapters/fast_diffusion.py", "reproductions/adapters/baselines.py",
    "reproductions/evaluation/pusht.py", "reproductions/evaluation/rollout.py",
    "reproductions/evaluation/task_envs.py", "reproductions/datasets/cps_tasks.py",
    "scripts/archive/cuda_graph_execution.py", "scripts/archive/dp_rollout_execution.py",
)


@dataclass(frozen=True)
class Case:
    method: str
    scheduler: str
    nfe: int | None
    chunk: int


def cases():
    with MATRIX.open(encoding="utf-8", newline="") as stream:
        return {
            row["config_id"]: Case(row["method"], row["scheduler"], int(row["nfe"]) if row["nfe"] else None,
                                   int(row["action_chunk"]))
            for row in csv.DictReader(stream)
        }


@cache
def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_from(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, values):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def asset_index():
    weights = json_from(ROOT / "reports/public_baseline_receipts_20261120.json")
    datasets = json_from(ROOT / "reports/dataset_inventory_20261120.json")
    return ({item["task"]: item for item in weights}, {item["task"]: item for item in datasets})


def frozen_evaluation(tasks):
    weights, datasets = asset_index()
    return {"sources": {path: sha256(ROOT / path) for path in EVALUATION_SOURCES},
            "assets": {task: {"checkpoint_sha256": weights[task]["sha256"],
                              "dataset_sha256": datasets[task]["sha256"]} for task in tasks}}


def lock_selection(path, tasks, ids, available, seed, episodes, reason):
    if seed < FIRST_NEW_SEED or not 1 <= episodes <= 200:
        raise ValueError("Use a previously unused seed range from 13200000, with 1–200 episodes.")
    if not reason.strip():
        raise ValueError("Record the development evidence for this selection.")
    if "A0" not in ids:
        raise ValueError("The frozen selection requires A0 as its strict DP-100 comparator.")
    selection = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "seed_start": seed,
        "episodes": episodes, "reason": reason, "candidates": {task: ids for task in tasks},
        "configs": {name: vars(available[name]) for name in ids}, "evaluation": frozen_evaluation(tasks),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(selection, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Frozen selection: {path} ({sha256(path)})", flush=True)


def selected_cases(args, available):
    if not args.selection:
        if args.phase == "independent":
            raise ValueError("Independent evaluation requires a frozen --selection.")
        return [(task, name) for task in (args.tasks or INITIAL_TASKS)
                for name in (args.configs or [f"A{i}" for i in range(8)])], DEVELOPMENT_SEED, None

    if args.phase not in ("independent", "timing"):
        raise ValueError("A frozen selection is used only for independent evaluation and its timing.")
    lock = json_from(args.selection)
    if lock["seed_start"] < FIRST_NEW_SEED or not 1 <= lock["episodes"] <= 200:
        raise ValueError("The selection uses an invalid independent seed interval.")
    frozen = lock["candidates"]
    if (not lock.get("frozen_at_utc") or not lock.get("reason") or not frozen or
            any(task not in TASKS or "A0" not in ids for task, ids in frozen.items())):
        raise ValueError("Incomplete independent selection or missing A0 comparator.")
    if any(lock["configs"].get(name) != vars(available[name]) for ids in frozen.values() for name in ids):
        raise ValueError("A selected method changed since the independent selection was frozen.")
    if lock.get("evaluation") != frozen_evaluation(frozen):
        raise ValueError("Evaluation sources or assets changed since the independent selection was frozen.")
    if args.phase == "timing" and lock["episodes"] < PHASES["timing"]:
        raise ValueError("The frozen interval must include all 10 timing scenes.")
    tasks = args.tasks or list(frozen)
    if any(task not in frozen for task in tasks) or (args.configs and any(
            name not in frozen[task] for task in tasks for name in args.configs)):
        raise ValueError("The requested methods are outside the frozen selection.")
    return [(task, name) for task in tasks for name in (args.configs or frozen[task])], lock["seed_start"], lock


def evaluator_command(args, spec, task, seed, count, batch, weight, dataset, output):
    command = [sys.executable, "-m", "reproductions.evaluation.pusht", "--method", spec.method,
               "--task", task, "--checkpoint", weight, "--dataset", dataset, "--output", str(output),
               "--episodes", str(count), "--seed-start", str(seed), "--inference-seed", "42",
               "--rollout-batch", str(batch), "--device", args.device]
    if spec.method == "ddim":
        command += ["--ddim-steps", str(spec.nfe), "--action-chunk", str(spec.chunk)]
    if args.device == "cuda" and not args.no_cuda_graph:
        command += ["--baseline-cuda-graph"]
    if args.phase == "timing":
        command += ["--model-trace", "--batch10"]
    if args.video_seed is not None:
        command += ["--video-seed", str(args.video_seed)]
    return command


def environment():
    paths = [ROOT / name for name in (
        "third_party/rti-2310c05f85c7eeabce9c31ee961ad0c7aac44fb6",
        "third_party/robomimic-0.3.0", "local/cps_repro/pybullet/Lib/site-packages",
        ".venv/cps-bc-rnn/Lib/site-packages",
    )]
    for path in paths:
        if not path.is_dir():
            raise FileNotFoundError(f"Missing configured evaluation dependency: {path}")
    return {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths)),
            "HF_HOME": str(ROOT / "local/cps_repro/hf-cache"), "PYTHONUNBUFFERED": "1", "MUJOCO_GL": "glfw"}


def run_case(output, metadata, process_env):
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = output.with_suffix(".launch.json")
    log = output.with_suffix(".log")
    if output.exists() or manifest.exists() or log.exists():
        raise FileExistsError(f"Experimental evidence already exists for {output}; use a fresh --tag.")
    with log.open("x", encoding="utf-8") as stream:
        write_json(manifest, {**metadata, "status": "PARTIAL"})
        process = subprocess.run(metadata["command"], cwd=ROOT, env=process_env, stdout=stream,
                                 stderr=subprocess.STDOUT, check=False)
    result = output / "summary.json"
    if process.returncode or not result.is_file():
        runtime_log = log.read_text(encoding="utf-8", errors="replace")
        reason = next((line.strip() for line in reversed(runtime_log.splitlines()) if line.strip()), "No evaluator output")
        status = "BLOCKED" if re.search(r"out of memory|allocate memory", reason, re.I) else "FAILED"
    elif json_from(result).get("status") != "DONE":
        status, reason = "PARTIAL", "Evaluator summary does not mark the run complete"
    elif metadata["phase"] == "timing" and not (output / "batch10.json").is_file():
        blocked = output / "batch10_error.json"
        status = "BLOCKED" if blocked.exists() else "PARTIAL"
        reason = json_from(blocked)["reason"] if blocked.exists() else "Missing batch10 timing"
    elif metadata["phase"] == "timing" and not (output / "model_trace.json").exists():
        status, reason = "PARTIAL", "Missing synchronized batch1 model trace"
    else:
        status, reason = "VERIFIED", None
    write_json(manifest, {**metadata, "status": status, "returncode": process.returncode, "reason": reason})
    print(f"{status} {output.name}; log {log.relative_to(ROOT)}", flush=True)
    return status == "VERIFIED"


def main():
    available = cases()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASES, required=False)
    parser.add_argument("--tag", help="Unique label for this series")
    parser.add_argument("--tasks", choices=TASKS, nargs="+")
    parser.add_argument("--configs", choices=available, nargs="+")
    parser.add_argument("--episodes", type=int, help="10–20 for screen; frozen for independent; fixed in other phases")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--freeze", type=Path, help="Exclusively create a prospective independent-selection file")
    parser.add_argument("--selection-seed", type=int, default=FIRST_NEW_SEED)
    parser.add_argument("--selection-episodes", type=int, default=50)
    parser.add_argument("--selection-reason", default="")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--video-seed", type=int)
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        if not args.tasks or not args.configs:
            parser.error("--freeze requires explicit --tasks and --configs")
        lock_selection(args.freeze, args.tasks, args.configs, available, args.selection_seed,
                       args.selection_episodes, args.selection_reason)
        return
    if not (args.phase and args.tag and re.fullmatch(r"[A-Za-z0-9_-]+", args.tag)):
        parser.error("Provide --phase and --tag using letters, digits, underscores or hyphens.")
    if args.episodes is not None and (args.phase != "screen" or not 10 <= args.episodes <= 20):
        parser.error("--episodes is for 10–20 episode screening only.")
    if args.video_seed is not None and (args.phase != "smoke" or args.tasks != ["pusht"]):
        parser.error("Use --video-seed only in a Push-T smoke run, outside timing trials.")
    jobs, seed, selection = selected_cases(args, available)
    count = args.episodes or PHASES[args.phase] or selection["episodes"]
    weights, datasets = asset_index()
    process_env = None if args.dry_run else environment()
    extra_checkpoints = json_from(ROOT / "records/selected-protocol.json")["model_sha256"]
    sources = (ROOT / "reproductions/evaluation/pusht.py", ROOT / "reproductions/adapters/baselines.py",
               ROOT / "reproductions/adapters/fast_diffusion.py")
    verified = []
    for task, name in dict.fromkeys(jobs):
        spec = available[name]
        weight = Path(weights[task]["weight"])
        dataset = Path(datasets[task]["path"].replace("\\", "/"))
        batch = 1 if args.phase == "smoke" else (2 if task in ("tool_hang", "transport") else 10)
        output = Path("runs/optimization") / args.tag / f"{args.phase}_{task}_{name}"
        command = evaluator_command(args, spec, task, seed, count, batch, str(weight), str(dataset), output)
        print(subprocess.list2cmdline(command), flush=True)
        if args.dry_run:
            continue
        weight_hash, data_hash = sha256(ROOT / weight), sha256(ROOT / dataset)
        if weight_hash != weights[task]["sha256"] or data_hash != datasets[task]["sha256"]:
            raise ValueError(f"The checkpoint or dataset for {task} differs from the verified asset receipts.")
        selection_path = args.selection.resolve() if args.selection else None
        metadata = {"phase": args.phase, "task": task, "config_id": name, **vars(spec), "command": command,
                    "output": output.as_posix(), "dataset": dataset.as_posix(), "dataset_sha256": data_hash,
                    "checkpoint": weight.as_posix(), "checkpoint_sha256": weight_hash, "rollout_batch": batch,
                    "reuse_checkpoint_sha256": extra_checkpoints[task] if spec.method == "new12" else None,
                    "source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources if p.is_file()},
                    "seed_start": seed, "episodes": count, "inference_seed": 42,
                    "cuda_graph_requested": args.device == "cuda" and not args.no_cuda_graph,
                    "selection": str(selection_path) if selection_path else None,
                    "selection_sha256": sha256(selection_path) if selection_path else None}
        verified.append(run_case(ROOT / output, metadata, process_env))
    if not all(verified):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
