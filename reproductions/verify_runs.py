"""Recompute every stored completed evaluation from rewards and call traces."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from reproductions.datasets.cps_tasks import TASKS
from reproductions.evaluation.rollout import episode_score


# Lengths of the locked low-dimensional inference schedules used by the
# archived RTI loader. Each new rollout still begins with 100 denoising calls.
RTI_STEADY_NFE = {"pusht": 3, "blockpush": 3, "lift": 11, "can": 15,
                  "square": 16, "tool_hang": 17, "transport": 19}
REUSE_DECISION_SCHEDULE = {"old10": (5, 0), "new12": (6, 1)}


def matches_schedule(method, task, decision, nfe):
    if method == "rti":
        return nfe == (100 if decision == 0 else RTI_STEADY_NFE[task])
    if method in REUSE_DECISION_SCHEDULE:
        period, local_calls = REUSE_DECISION_SCHEDULE[method]
        return nfe == (100 if decision % period == 0 else local_calls)
    return True


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_quality(directory, summary):
    episodes = json.loads((directory / "episodes.json").read_bytes())
    task, method = summary["task"], summary["method"]
    expected = range(summary["seed_start"], summary["seed_end"] + 1)
    if [e["seed"] for e in episodes] != list(expected) or len(episodes) != summary["episodes"]:
        raise ValueError(f"Seed list mismatch in {directory}")
    scores = []
    for ep in episodes:
        rewards = ep["rewards"]
        score, success = episode_score(task, rewards)
        if (not math.isclose(score, ep["score"], abs_tol=1e-12) or success != ep["success"]
                or not 0 < len(rewards) == ep["steps"] <= TASKS[task].max_steps):
            raise ValueError(f"Wrong score or horizon in {directory} seed {ep['seed']}")
        first = ep["first_success_step"]
        if success:
            if (not first or not episode_score(task, rewards[:first])[1]
                    or first > 1 and episode_score(task, rewards[:first-1])[1]):
                raise ValueError(f"First success was not recorded correctly in {directory}")
        elif first is not None:
            raise ValueError(f"Failed episode has a success step in {directory}")
        scores.append(score)
    if not math.isclose(sum(scores)/len(scores), summary["mean_score"], abs_tol=1e-12):
        raise ValueError(f"Mean score mismatch in {directory}")
    if sum(ep["success"] for ep in episodes) != summary["success_count"]:
        raise ValueError(f"Success count mismatch in {directory}")

    with (directory / "calls.csv").open(encoding="utf-8", newline="") as file:
        calls = list(csv.DictReader(file))
    if sum(int(c["actions_executed"]) for c in calls) != sum(e["steps"] for e in episodes):
        raise ValueError(f"Actions were dropped or duplicated in {directory}")
    allowed = {
        "bc-rnn": {0}, "bc-rnn-c2": {0}, "act": {0}, "dp": {100},
        "rti": {RTI_STEADY_NFE[task], 100}, "old10": {0, 100}, "new12": {1, 100},
        "sdp": {50}, "sdp-c2": {11, 12},
    }[method]
    nfe = [int(c["nfe"]) for c in calls]
    if not set(nfe) <= allowed or sum(nfe) != summary["nfe"]:
        raise ValueError(f"Unexpected denoising count in {directory}")
    if any(not matches_schedule(method, task, int(call["call"]) - 1, count)
           for call, count in zip(calls, nfe, strict=True)):
        raise ValueError(f"Denoising used the wrong initialization, steady or refresh schedule in {directory}")
    if sum(int(c["model_forward_calls"]) for c in calls) != summary["forward_calls"]:
        raise ValueError(f"Forward counts disagree in {directory}")
    trace = directory / "model_trace.json"
    if trace.is_file():
        record = json.loads(trace.read_bytes())
        events = record["calls"]
        if [item["control_step"] for item in events] != list(range(0, record["control_steps"], record["chunk"])):
            raise ValueError(f"Model trace used unexpected control indices in {directory}")
        if any(not math.isfinite(item["ms"]) or item["ms"] < 0 or item["nfe"] not in allowed
               for item in events):
            raise ValueError(f"Invalid synchronized timing or denoising count in {directory}")
        if any(not matches_schedule(method, task, decision, item["nfe"])
               for decision, item in enumerate(events)):
            raise ValueError(f"Model trace used the wrong denoising schedule in {directory}")
        if not math.isclose(record["ms_per_control"], sum(item["ms"] for item in events) /
                            record["control_steps"], abs_tol=1e-12):
            raise ValueError(f"Amortized model latency disagrees in {directory}")
    return len(episodes), len(calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/cps_repro"))
    args = parser.parse_args()
    checkpoints = episode_count = call_count = eval_count = 0
    splits = {}
    for path in sorted(args.runs.glob("*/summary.json")):
        result = json.loads(path.read_bytes())
        if result.get("status") != "DONE":
            continue
        if "success_count" in result:
            episodes, calls = verify_quality(path.parent, result)
            episode_count += episodes
            call_count += calls
            eval_count += 1
        elif "checkpoint_sha256" in result:
            checkpoint = path.with_name("best.pt")
            if not checkpoint.exists():
                checkpoint = path.with_name("smoke.pt")
            if digest(checkpoint) != result["checkpoint_sha256"]:
                raise ValueError(f"Training checkpoint mismatch in {path.parent}")
            checkpoints += 1
            if "epochs" in result:
                name = path.parent.name.split("_full_", 1)[0]
                task = result.get("task") or next((t for t in TASKS if name.endswith("_" + t)), None)
                if task not in TASKS:
                    raise ValueError(f"Unknown training task in {path}")
                data = json.loads(path.with_name("data.json").read_bytes())
                train_ids = tuple(data["train_ids"])
                eval_ids = tuple(data["validation_ids"])
                if (len(set(train_ids)) != len(train_ids) or len(set(eval_ids)) != len(eval_ids)
                        or set(train_ids) & set(eval_ids)):
                    raise ValueError(f"Training and validation episode IDs overlap or repeat in {path}")
                fingerprint = (data["sha256"], train_ids, eval_ids)
                if splits.setdefault(task, fingerprint) != fingerprint:
                    raise ValueError(f"Demonstration payload or episode split differs across methods for {task}")
    print(f"Verified {eval_count} evaluations, {episode_count} episodes, "
          f"{call_count} decision records, {checkpoints} training checkpoints and {len(splits)} shared task splits.")


if __name__ == "__main__":
    main()
