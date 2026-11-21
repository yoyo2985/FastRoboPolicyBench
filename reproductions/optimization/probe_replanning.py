"""Check whether prospective early feedback signals separate DDIM failures."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from reproductions.adapters.fast_diffusion import load_fast_diffusion
from reproductions.evaluation.pusht import batched_rollout, make_task_env, seed_inference
from reproductions.optimization.run import asset_index, cases, json_from, sha256, write_json


SIGNALS = ("observation_delta", "previous_action_boundary_jump")
PREFIX_DECISIONS = 8


class SignalPolicy:
    def __init__(self, adapter):
        self.adapter = adapter
        self.observe = adapter.observe
        self.obs_scale = adapter.dp.normalizer["obs"].params_dict["scale"].detach().cpu().numpy()
        self.action_scale = adapter.dp.normalizer["action"].params_dict["scale"].detach().cpu().numpy()

    def reset(self, batch_size, seed):
        self.adapter.reset(batch_size, seed)
        self.observation = None
        self.previous_action = None
        self.previous_jump = None
        self.features = []

    def predict(self, obs):
        actions = self.adapter.predict(obs)
        if len(self.features) < PREFIX_DECISIONS:
            obs_delta = (np.linalg.norm((obs - self.observation) * self.obs_scale, axis=-1) /
                         np.sqrt(len(self.obs_scale))) if self.observation is not None else np.zeros(len(obs))
            prior_jump = self.previous_jump if self.previous_jump is not None else np.zeros(len(obs))
            self.features.append(np.column_stack((obs_delta, prior_jump)))
            if self.previous_action is not None:
                self.previous_jump = (np.linalg.norm((actions[:, 0] - self.previous_action) * self.action_scale, axis=-1) /
                                      np.sqrt(len(self.action_scale)))
            self.observation = obs.copy()
            self.previous_action = actions[:, -1].copy()
        return actions


def separation(rows, name, label):
    positives = np.array([row[name] for row in rows if row[label]])
    negatives = np.array([row[name] for row in rows if not row[label]])
    result = {"positive_n": len(positives), "negative_n": len(negatives), "auc_high_is_failure": None}
    if len(positives) and len(negatives):
        diffs = positives[:, None] - negatives[None, :]
        result.update(auc_high_is_failure=float(np.mean((diffs > 0) + 0.5 * (diffs == 0))),
                      positive_median=float(np.median(positives)), negative_median=float(np.median(negatives)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, choices=[k for k, v in cases().items() if v.method == "ddim"])
    parser.add_argument("--task", choices=("pusht", "blockpush", "transport"), required=True)
    parser.add_argument("--reference", type=Path, required=True, help="A0 development run directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    weights, data = asset_index()
    weight = Path(weights[args.task]["weight"])
    args.dataset = Path(data[args.task]["path"].replace("\\", "/"))
    spec = cases()[args.config]
    expected = json_from(args.reference / "summary.json")
    if (expected["task"], expected["method"], expected["episodes"], expected["seed_start"]) != (
            args.task, "dp", 50, 13_000_000):
        raise ValueError("Use the paired 50-scene development DP-100 reference for this task")
    if sha256(weight) != expected["checkpoint_sha256"] or sha256(args.dataset) != data[args.task]["sha256"]:
        raise ValueError("Input assets differ from the recorded reference")
    ref_rows = {row["seed"]: row for row in json_from(args.reference / "episodes.json")}
    batch = expected["rollout_batch"]
    if not 2 <= batch <= 25:
        raise ValueError("Signal probe requires at least two complete development rollout batches")
    earliest_feature_complete = PREFIX_DECISIONS * spec.chunk
    adapter = load_fast_diffusion(weight, torch.device("cuda"), args.task, spec.nfe, spec.chunk,
                                  rollout_batch=batch, use_graph=True)
    probe = SignalPolicy(adapter)
    rows = []
    with ExitStack() as stack:
        envs = []
        for _ in range(batch):
            env = make_task_env(args)
            stack.callback(env.close)
            envs.append(env)
        seed_inference(expected["inference_seed"])
        for seed in range(expected["seed_start"], expected["seed_end"] + 1, batch):
            size = min(batch, expected["seed_end"] - seed + 1)
            group, _, _ = batched_rollout(envs[:size], probe, args.task, seed, expected["inference_seed"])
            features = np.stack(probe.features)
            if not np.isfinite(features).all():
                raise ValueError("Non-finite signal encountered in the rollout prefix")
            for slot, row in enumerate(group):
                reference = ref_rows[row["seed"]]
                first = row["first_success_step"]
                eligible = row["steps"] >= earliest_feature_complete and (first is None or first > earliest_feature_complete)
                values = features[2:, slot, :].mean(axis=0).tolist() if eligible else [None, None]
                rows.append({**row, "eligible": eligible, "reference_success": reference["success"],
                             "failure": not row["success"], "lost_reference_success": reference["success"] and not row["success"],
                             **dict(zip(SIGNALS, values, strict=True))})
    split_size = (len(rows) // 2 // batch) * batch
    calibration = [row for row in rows[:split_size] if row["eligible"]]
    validation = [row for row in rows[split_size:] if row["eligible"]]
    comparisons = {}
    for signal in SIGNALS:
        comparisons[signal] = {}
        for label in ("failure", "lost_reference_success"):
            samples = (calibration, validation)
            if label == "lost_reference_success":
                samples = tuple([row for row in group if row["reference_success"]] for group in samples)
            estimates = [separation(group, signal, label) for group in samples]
            aucs = [result["auc_high_is_failure"] for result in estimates]
            enough = min(min(result["positive_n"], result["negative_n"]) for result in estimates) >= 5
            supported = (enough and (min(aucs) >= 0.65 or max(aucs) <= 0.35))
            comparisons[signal][label] = {"calibration": estimates[0], "validation": estimates[1], "supported": supported}
    write_json(args.output / "probe.json", {"status": "VERIFIED", "task": args.task, "config": args.config,
               "reference": args.reference.as_posix(), "seed_start": expected["seed_start"],
               "checkpoint_sha256": expected["checkpoint_sha256"], "dataset_sha256": data[args.task]["sha256"],
               "prefix_decisions": PREFIX_DECISIONS, "eligibility_end_control_step": earliest_feature_complete,
               "calibration_episodes_before_exclusions": split_size,
               "cuda_graph": adapter.execution["graph"], "comparisons": comparisons, "episodes": rows})
    print(f"{len(rows)} episodes, {len(calibration)} eligible calibration and {len(validation)} eligible validation", flush=True)


if __name__ == "__main__":
    main()
