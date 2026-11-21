"""Recheck existing imitation results and replay held-out demonstrations on CPU."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics
import sys

# The numerical probes reuse the project's dataset and policy adapters.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def existing_results(workspace):
    reports = workspace / "reports"
    runs = workspace / "runs/cps_repro"
    result, samples = {}, {}
    for row in read_csv(reports / "metrics.csv"):
        if row["split"] != "holdout" or row["episodes"] != "50":
            continue
        task, method, run = row["task"], row["method"], row["run"]
        directory = runs / run
        summary = read_json(directory / "summary.json")
        if summary.get("rollout_batch", 1) != (2 if task in {"tool_hang", "transport"} else 10):
            continue
        episodes = read_json(directory / "episodes.json")
        assert [entry["seed"] for entry in episodes] == list(range(13100000, 13100050))
        assert sum(entry["success"] for entry in episodes) == summary["success_count"]
        samples[task, method] = episodes
        result.setdefault(task, {})[method] = {
            "run": run, "success": summary["success_count"],
            "mean_score": statistics.mean(entry["score"] for entry in episodes),
            "zero_score": sum(entry["score"] == 0 for entry in episodes),
            "score_at_least_0_9": sum(entry["score"] >= 0.9 for entry in episodes),
            "first_success_median": statistics.median(entry["first_success_step"] for entry in episodes
                                                        if entry["success"]) if summary["success_count"] else None,
        }
        if task == "pusht" and method in {"sdp", "sdp-c2"}:
            calls = read_csv(directory / "calls.csv")
            result[task][method]["nfe_per_batch_call_histogram"] = dict(Counter(int(call["nfe"]) for call in calls))
    if not result:
        raise ValueError("No unchanged independent group was found")
    pairs = {}
    for task in ("pusht", "blockpush", "transport", "tool_hang"):
        for baseline, method in (("dp", "new12"), ("dp", "rti"), ("dp", "sdp"), ("sdp", "sdp-c2")):
            if (task, method) not in samples:
                continue
            left, right = samples[task, baseline], samples[task, method]
            gain, loss = [], []
            for old, new in zip(left, right, strict=True):
                assert old["seed"] == new["seed"]
                if not old["success"] and new["success"]:
                    gain.append(new["seed"])
                if old["success"] and not new["success"]:
                    loss.append(new["seed"])
            pairs[f"{task}:{baseline}->{method}"] = {"gain": gain, "loss": loss}
    training = {}
    for run in ("bc_rnn_pusht_full_20261120_a", "act_pusht_full_20261120_a",
                "sdp_pusht_full_20261120_a", "sdp_c2_pusht_full_sdp_c2_20261120_a"):
        directory = runs / run
        summary = read_json(directory / "summary.json")
        epochs = read_csv(directory / "loss.csv")
        training[run] = {"summary": summary, "first": epochs[0], "best": epochs[summary["best_epoch"] - 1],
                         "last": epochs[-1]}
    return {"quality": result, "paired_seeds": pairs, "training": training}


def blockpush_neighbors(workspace):
    import numpy as np
    from scipy.spatial import cKDTree

    from reproductions.datasets.cps_tasks import load_task
    from reproductions.datasets.episodes import Normalization, episode_split

    archive = workspace / "datasets/cps_repro/block-pushing-official.zip"
    train, valid = episode_split(load_task(archive, "blockpush"), 42, 0.1)
    norm = Normalization.fit(train)

    def states_targets(episodes, stride):
        state = np.concatenate([ep.obs[::stride] for ep in episodes])
        action = np.concatenate([ep.action[::stride] for ep in episodes])
        # BlockPush observations include the current commanded end-effector
        # target (dimensions 8–9), so this is the action's displacement in metre units.
        return norm.encode_obs(state), action - state[:, 8:10]

    reference, reference_actions = states_targets(train, 1)
    query, query_actions = states_targets(valid, 4)
    distance, index = cKDTree(reference).query(query, k=1, workers=1)
    rms = distance / np.sqrt(reference.shape[-1])
    neighbor = reference_actions[index]
    gap = np.linalg.norm(query_actions - neighbor, axis=1)
    active = (np.linalg.norm(query_actions, axis=1) >= 0.005) & (np.linalg.norm(neighbor, axis=1) >= 0.005)
    opposed = np.sum(query_actions * neighbor, axis=1) < 0
    thresholds = {}
    for limit in (0.05, 0.1, 0.2):
        close = rms <= limit
        thresholds[str(limit)] = {"count": int(close.sum()), "both_move": int((close & active).sum()),
                                  "opposed": int((close & active & opposed).sum()),
                                  "gap_over_1cm": int((close & (gap >= 0.01)).sum()),
                                  "gap_median_m": float(np.median(gap[close])) if close.any() else None}
    return {"train_episodes": len(train), "valid_episodes": len(valid), "query_count": len(query),
            "median_nearest_rms_z": float(np.median(rms)), "distance_thresholds": thresholds}


def pusht_demo_replay(workspace, method):
    import numpy as np
    import torch

    from reproductions.datasets.episodes import episode_split, load_pusht
    from reproductions.evaluation.pusht import load_act, load_bc

    torch.set_num_threads(2)
    device = torch.device("cpu")
    _, valid = episode_split(load_pusht(workspace / "datasets/cps_repro/pusht-official.zip"), 42, 0.1)
    runs = workspace / "runs/cps_repro"
    if method == "bc":
        checkpoint = runs / "bc_rnn_pusht_full_20261120_a/best.pt"
        lengths = np.array([len(ep.obs) for ep in valid])
        obs = np.stack([np.pad(ep.obs, ((0, max(lengths) - len(ep.obs)), (0, 0)), mode="edge") for ep in valid])
        error = {}
        for chunk in (1, 2):
            policy = load_bc(checkpoint, device, action_chunk=chunk)
            policy.reset(len(valid), 42)
            prediction = np.concatenate([policy.predict(obs[:, i]) for i in range(0, obs.shape[1], chunk)], axis=1)
            by_tick = [[] for _ in range(chunk)]
            for ep, predicted in zip(valid, prediction, strict=True):
                ell = np.linalg.norm(predicted[:len(ep.action)] - ep.action, axis=1)
                for i, values in enumerate(by_tick):
                    values.extend(ell[i::chunk])
            error[f"C{chunk}"] = [{"mean_l2_px": float(statistics.mean(v)), "n": len(v)} for v in by_tick]
        return {"episodes": len(valid), "checkpoint": checkpoint.relative_to(workspace).as_posix(), "teacher_state_errors": error}

    from reproductions.adapters.act import act_inputs

    checkpoint = runs / "act_pusht_full_20261120_a/best.pt"
    policy = load_act(checkpoint, device)
    total = np.zeros(policy.policy.config.chunk_size)
    count = np.zeros_like(total, dtype=np.int64)
    with torch.no_grad():
        for ep in valid:
            inputs = act_inputs(torch.from_numpy(policy.norm.encode_obs(ep.obs)), policy.policy)
            predictions = policy.norm.decode_action(policy.policy.predict_action_chunk(inputs).numpy()).clip(*policy.task.bounds)
            for i in range(min(len(ep.action), total.size)):
                eligible = len(ep.action) - i
                total[i] += np.linalg.norm(predictions[:eligible, i] - ep.action[i:], axis=1).sum()
                count[i] += eligible
    return {"episodes": len(valid), "valid_targets_per_slot": count.tolist(),
            "average_l2_px_per_slot": (total / count).tolist(),
            "pad_fraction": float(1 - count.sum() / (count[0] * len(count)))}


def sdp_add_noise():
    import torch

    from diffusion_policy.policy.schedulers import DDPMTEDiScheduler

    scheduler = DDPMTEDiScheduler(num_train_timesteps=100, beta_schedule="squaredcos_cap_v2")
    slot = torch.tensor([[[0.25, -0.5]]])
    noise = torch.tensor([[[0.75, 0.125]]])
    before = slot.clone()
    result = scheduler.add_noise(slot, noise, torch.tensor([[49]]))
    assert torch.equal(before, slot) and not torch.equal(slot, result)
    return {"input": before.tolist(), "input_after_call": slot.tolist(), "return_value": result.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("check", choices=["logs", "blockpush", "bc", "act", "sdp"])
    args = parser.parse_args()
    if args.check == "logs":
        result = existing_results(args.workspace)
    elif args.check == "blockpush":
        result = blockpush_neighbors(args.workspace)
    elif args.check == "sdp":
        result = sdp_add_noise()
    else:
        result = pusht_demo_replay(args.workspace, args.check)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
