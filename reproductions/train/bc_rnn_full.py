"""Fit official BC_RNN on all training windows from the frozen Push-T split."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import robomimic
import torch

from reproductions.datasets.cps_tasks import TASKS, load_task
from reproductions.datasets.episodes import Normalization, SequenceWindows, episode_split
from reproductions.train.bc_rnn_smoke import create_algo, write_json


class ResidentWindows:
    """Index contiguous same-episode sequences from one small device-resident replay."""

    def __init__(self, episodes, length, norm, device):
        windows = SequenceWindows(episodes, length, norm)
        offsets = {}
        offset = 0
        for episode in episodes:
            offsets[episode.episode_id] = offset
            offset += len(episode.obs)
        self.starts = torch.tensor(
            [offsets[episode_id] + index for episode_id, index in windows.windows],
            dtype=torch.long, device=device,
        )
        self.rows = torch.arange(length, device=device)
        self.obs = torch.from_numpy(norm.encode_obs(np.concatenate([ep.obs for ep in episodes]))).to(device)
        self.action = torch.from_numpy(norm.encode_action(np.concatenate([ep.action for ep in episodes]))).to(device)

    def batches(self, size, order):
        for batch in order.split(size):
            indices = self.starts[batch, None] + self.rows[None, :]
            yield {"obs": {"state": self.obs[indices]}, "actions": self.action[indices]}


def epoch_loss(algo, replay, order, size, epoch, validate):
    total = torch.zeros((), device=replay.obs.device)
    for batch in replay.batches(size, order):
        inputs = algo.process_batch_for_training(batch)
        info = algo.train_on_batch(inputs, epoch=epoch, validate=validate)
        total += info["losses"]["action_loss"] * len(batch["actions"])
    loss = (total / order.numel()).item()
    if not math.isfinite(loss):
        raise RuntimeError("Non-finite epoch loss")
    return loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--task", choices=TASKS, default="pusht")
    parser.add_argument("--course-extension", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    if args.course_extension:
        settings.update(epochs=25, min_epochs=18, patience=7, max_train_batches=100)
    device = torch.device(args.device)
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    task = TASKS[args.task]
    episodes = load_task(args.archive, args.task)
    train, valid = episode_split(episodes, settings["split_seed"], settings["validation_ratio"])
    norm = Normalization.fit(train)
    train_replay = ResidentWindows(train, settings["sequence_length"], norm, device)
    valid_replay = ResidentWindows(valid, settings["sequence_length"], norm, device)
    source_hash = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    write_json(args.output / "data.json", {
        "archive": str(args.archive.resolve()), "sha256": source_hash,
        "train_ids": [ep.episode_id for ep in train], "validation_ids": [ep.episode_id for ep in valid],
        "train_windows": train_replay.starts.numel(), "validation_windows": valid_replay.starts.numel(),
        "normalization": norm.as_dict(),
    })
    config, algo = create_algo(settings, device, task.obs_dim, task.action_dim)
    write_json(args.output / "config.json", {
        "training": settings, "robomimic": json.loads(config.dump()), "source_version": robomimic.__version__,
    })
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    generator = torch.Generator(device=device).manual_seed(seed)
    valid_order = torch.arange(valid_replay.starts.numel(), device=device)
    best_epoch, best_val = 0, math.inf
    checkpoint_path = args.output / "best.pt"
    start = perf_counter()
    with (args.output / "loss.csv").open("x", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "train_mse", "validation_mse", "epoch_seconds"])
        for epoch in range(1, settings["epochs"] + 1):
            tick = perf_counter()
            algo.set_train()
            order = torch.randperm(train_replay.starts.numel(), generator=generator, device=device)
            if "max_train_batches" in settings:
                order = order[:settings["batch_size"] * settings["max_train_batches"]]
            tr = epoch_loss(algo, train_replay, order, settings["batch_size"], epoch, False)
            algo.set_eval()
            val = epoch_loss(algo, valid_replay, valid_order, settings["batch_size"], epoch, True)
            algo.on_epoch_end(epoch)
            elapsed = perf_counter() - tick
            writer.writerow([epoch, tr, val, elapsed])
            log.flush()
            print(f"epoch {epoch}: train={tr:.6f} validation={val:.6f} seconds={elapsed:.2f}", flush=True)
            if val < best_val:
                best_epoch, best_val = epoch, val
                candidate = args.output / "candidate.pt"
                torch.save({
                    "algorithm": algo.serialize(), "config": config.dump(), "settings": settings, "task": args.task,
                    "normalization": norm.as_dict(), "data_sha256": source_hash, "epoch": best_epoch,
                }, candidate)
                candidate.replace(checkpoint_path)
            if epoch >= settings["min_epochs"] and epoch - best_epoch >= settings["patience"]:
                break
    write_json(args.output / "summary.json", {
        "status": "DONE", "task": args.task, "algorithm": "robomimic BC_RNN", "epochs": epoch, "best_epoch": best_epoch,
        "best_validation_mse": best_val, "train_seconds": perf_counter() - start,
        "parameter_count": sum(p.numel() for p in algo.nets.parameters()),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "torch": str(torch.__version__), "device": str(device),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
    })


if __name__ == "__main__":
    main()
