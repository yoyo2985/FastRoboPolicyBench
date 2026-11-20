"""Train the official robomimic BC_RNN on 1–5 real Push-T batches."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader
import robomimic
from robomimic.algo import BC_RNN, algo_factory
from robomimic.config import config_factory
import robomimic.utils.obs_utils as obs_utils

from reproductions.adapters.bc_rnn import PushTBCPolicy
from reproductions.datasets.episodes import (
    Normalization, PUSHT_ACTION_BOUNDS, PUSHT_ZARR, SequenceWindows, episode_split, load_pusht,
)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def create_algo(settings, device, obs_dim=20, action_dim=2):
    config = config_factory("bc")
    with config.values_unlocked():
        config.train.seq_length = settings["sequence_length"]
        config.train.batch_size = settings["batch_size"]
        config.train.seed = settings["seed"]
        config.train.cuda = device.type == "cuda"
        config.train.hdf5_normalize_obs = False
        config.observation.modalities.obs.low_dim = ["state"]
        config.observation.modalities.obs.rgb = []
        config.algo.rnn.enabled = True
        config.algo.rnn.horizon = settings["sequence_length"]
        config.algo.rnn.hidden_dim = settings["hidden_dim"]
        config.algo.rnn.num_layers = settings["num_layers"]
        config.algo.rnn.rnn_type = "LSTM"
        config.algo.rnn.open_loop = False
        config.algo.gmm.enabled = False
        config.algo.actor_layer_dims = []
        config.algo.optim_params.policy.learning_rate.initial = settings["learning_rate"]
    obs_utils.initialize_obs_utils_with_config(config)
    algo = algo_factory("bc", config, obs_key_shapes={"state": [obs_dim]}, ac_dim=action_dim, device=device)
    if type(algo) is not BC_RNN:
        raise RuntimeError(f"Unexpected policy class: {type(algo)}")
    return config, algo


def run_batches(algo, loader, count, validate, device):
    metrics = []
    for batch_index, batch in enumerate(loader, start=1):
        if batch["obs"]["state"].shape[1:] != (loader.dataset.length, 20):
            raise ValueError("Unexpected observation shape")
        if batch["actions"].shape[1:] != (loader.dataset.length, 2):
            raise ValueError("Unexpected action shape")
        inputs = algo.process_batch_for_training(batch)
        for tensor in (inputs["obs"]["state"], inputs["actions"]):
            if tensor.device.type != device.type or tensor.dtype != torch.float32:
                raise ValueError("Expected float32 data on the configured device")
            if not torch.isfinite(tensor).all():
                raise ValueError("Non-finite batch values")
        info = algo.train_on_batch(inputs, epoch=1, validate=validate)
        pred = info["predictions"]["actions"]
        if pred.shape != inputs["actions"].shape or not torch.isfinite(pred).all():
            raise RuntimeError("Invalid action prediction")
        log = algo.log_info(info)
        loss = float(log["Loss"])
        grad_l2 = None
        if not validate:
            grads = [p.grad.detach().norm() for p in algo.nets.parameters() if p.grad is not None]
            grad_l2 = torch.stack(grads).norm().item()
            if not math.isfinite(grad_l2) or grad_l2 <= 0:
                raise RuntimeError("Expected finite nonzero training gradients")
        if not math.isfinite(loss):
            raise RuntimeError("Non-finite loss")
        metrics.append({
            "split": "validation" if validate else "train",
            "batch": batch_index, "loss": loss, "gradient_l2": grad_l2,
        })
        if batch_index == count:
            break
    if len(metrics) != count:
        raise RuntimeError("Insufficient batches")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    if not 1 <= settings["max_batches"] <= 5:
        parser.error("max_batches must be 1–5 for the smoke test")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    episodes = load_pusht(args.archive)
    train, valid = episode_split(episodes, settings["split_seed"], settings["validation_ratio"])
    normalization = Normalization.fit(train)
    obs, action = episodes[0].obs, episodes[0].action
    inverse_error = float(np.abs(action - normalization.decode_action(
        normalization.encode_action(action))).max())
    if inverse_error > 1e-4:
        raise RuntimeError("Action normalization round trip failed")
    train_windows = SequenceWindows(train, settings["sequence_length"], normalization)
    valid_windows = SequenceWindows(valid, settings["sequence_length"], normalization)
    train_loader = DataLoader(train_windows, batch_size=settings["batch_size"], shuffle=True,
                              generator=torch.Generator().manual_seed(settings["seed"]))
    valid_loader = DataLoader(valid_windows, batch_size=settings["batch_size"])
    args.output.mkdir(parents=True, exist_ok=False)
    data = {
        "source": episodes[0].source,
        "archive": str(args.archive.resolve()),
        "sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "zarr": PUSHT_ZARR,
        "episodes": len(episodes),
        "frames": sum(len(ep.obs) for ep in episodes),
        "train_ids": list(train_windows.episodes),
        "validation_ids": list(valid_windows.episodes),
        "train_frames": sum(len(ep.obs) for ep in train),
        "validation_frames": sum(len(ep.obs) for ep in valid),
        "train_windows": len(train_windows),
        "validation_windows": len(valid_windows),
        "first_episode": {"episode_id": 0, "obs_shape": list(obs.shape),
                          "action_shape": list(action.shape), "first_action": action[0].tolist(),
                          "last_action": action[-1].tolist()},
        "reward_and_done_fields_available": False,
        "normalization": normalization.as_dict(),
        "action_round_trip_max_abs": inverse_error,
    }
    write_json(args.output / "data.json", data)
    config, algo = create_algo(settings, device)
    write_json(args.output / "config.json", {
        "smoke": settings, "robomimic": json.loads(config.dump()),
        "source_version": robomimic.__version__,
    })
    algo.set_train()
    before = [p.detach().clone() for p in algo.nets.parameters()]
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    train_metrics = run_batches(algo, train_loader, settings["max_batches"], False, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_elapsed = perf_counter() - start
    changed = sum(not torch.equal(old, new) for old, new in zip(before, algo.nets.parameters()))
    if not changed:
        raise RuntimeError("Optimizer did not change policy parameters")
    algo.set_eval()
    valid_metrics = run_batches(algo, valid_loader, 1, True, device)
    policy = PushTBCPolicy(algo, normalization, device)
    policy.reset(1, settings["seed"])
    first = policy.predict(obs[0])
    second = policy.predict(obs[1])
    if policy.get_stats()["model_forward_calls"] != 2:
        raise RuntimeError("Invalid recurrent policy call count")
    policy.reset(1, settings["seed"])
    repeat = policy.predict(obs[0])
    np.testing.assert_allclose(first, repeat, rtol=0, atol=1e-5)
    assert np.all((first >= PUSHT_ACTION_BOUNDS[0]) & (first <= PUSHT_ACTION_BOUNDS[1]))
    rows = train_metrics + valid_metrics
    with (args.output / "loss.csv").open("x", newline="", encoding="utf-8") as log:
        writer = csv.DictWriter(log, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    checkpoint = args.output / "smoke.pt"
    torch.save({"algorithm": algo.serialize(), "config": config.dump(),
                "normalization": normalization.as_dict(), "data_sha256": data["sha256"]}, checkpoint)
    summary = {
        "status": "DONE", "algorithm": "robomimic BC_RNN", "robomimic": robomimic.__version__,
        "robomimic_path": robomimic.__file__, "torch": str(torch.__version__),
        "device": args.device, "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "train_observation_shape": [settings["batch_size"], settings["sequence_length"], 20],
        "train_action_shape": [settings["batch_size"], settings["sequence_length"], 2],
        "train_batch_loop_seconds": train_elapsed, "metrics": rows,
        "parameter_count": sum(p.numel() for p in algo.nets.parameters()),
        "updated_parameter_tensors": changed, "reset_max_abs_error": float(np.abs(first - repeat).max()),
        "first_action": first.tolist(), "second_action": second.tolist(),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "simulation_episodes": 0,
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
