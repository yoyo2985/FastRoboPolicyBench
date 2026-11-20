"""Recompute every stored completed evaluation from rewards and call traces."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from reproductions.datasets.cps_tasks import TASKS
from reproductions.evaluation.rollout import episode_score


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
        "rti": {3, 100}, "old10": {0, 100}, "new12": {1, 100}, "sdp": {50},
    }[method]
    nfe = [int(c["nfe"]) for c in calls]
    if not set(nfe) <= allowed or sum(nfe) != summary["nfe"]:
        raise ValueError(f"Unexpected denoising count in {directory}")
    if sum(int(c["model_forward_calls"]) for c in calls) != summary["forward_calls"]:
        raise ValueError(f"Forward counts disagree in {directory}")
    return len(episodes), len(calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/cps_repro"))
    args = parser.parse_args()
    checkpoints = episode_count = call_count = eval_count = 0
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
    print(f"Verified {eval_count} evaluations, {episode_count} episodes, "
          f"{call_count} decision records and {checkpoints} training checkpoints.")


if __name__ == "__main__":
    main()
