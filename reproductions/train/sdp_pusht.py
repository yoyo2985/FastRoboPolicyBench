"""Fit the official TEDi low-dimensional policy with the CPS episode split."""
import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from diffusion_policy.common.sampler import create_indices
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.model.diffusion.ema_model import EMAModel
from reproductions.adapters.sdp import PushTSDPPolicy, create_sdp
from reproductions.datasets.cps_tasks import TASKS, load_task
from reproductions.datasets.episodes import episode_split
from reproductions.evaluation.pusht import seed_inference, write_json


class OfficialWindows:
    def __init__(self, episodes, settings, device):
        ends = np.cumsum([len(episode.obs) for episode in episodes])
        horizon = settings["horizon"]
        spans = create_indices(ends, horizon, np.ones(len(ends), dtype=bool),
                               settings["n_obs_steps"] - 1, settings["n_action_steps"] - 1)
        starts, stops, offsets = spans[:, 0, None], spans[:, 1, None], spans[:, 2, None]
        indices = np.clip(starts + np.arange(horizon)[None, :] - offsets, starts, stops - 1)
        self.indices = torch.from_numpy(indices).to(device)
        self.obs = torch.from_numpy(np.concatenate([ep.obs for ep in episodes])).to(device)
        self.action = torch.from_numpy(np.concatenate([ep.action for ep in episodes])).to(device)

    def batches(self, order, size):
        for rows in order.split(size):
            indices = self.indices[rows]
            yield {"obs": self.obs[indices], "action": self.action[indices]}


def smoke(policy, optim, train, device, settings):
    policy.train()
    data = next(train.batches(torch.arange(2, device=device), 2))
    loss = policy.compute_loss(data)
    loss.backward()
    grads = [p.grad.norm() for p in policy.model.parameters() if p.grad is not None]
    grad_l2 = torch.stack(grads).norm().item()
    if not math.isfinite(loss.item()) or not math.isfinite(grad_l2) or grad_l2 <= 0:
        raise RuntimeError("Invalid TEDi training gradients")
    optim.step()
    policy.eval()
    adapter = PushTSDPPolicy(policy, device, settings["task"])
    adapter.reset(1, settings["seed"])
    state = train.obs[0].cpu().numpy()
    seed_inference(settings["seed"])
    first_actions = adapter.predict(state)
    schedule = policy.buffer_diff_steps.cpu().tolist()[0]
    first_nfe = adapter.forward_calls
    if len(schedule) != settings["horizon"] or len(set(schedule)) <= 1 or not np.isfinite(first_actions).all():
        raise RuntimeError("Unexpected TEDi buffer schedule")
    for index in range(1, settings["n_action_steps"] + 1):
        next_state = train.obs[index].cpu().numpy()
        adapter.observe(next_state)
    second_actions = adapter.predict(next_state)
    second_nfe = adapter.forward_calls - first_nfe
    if not np.isfinite(second_actions).all() or min(first_nfe, second_nfe) < 1:
        raise RuntimeError("TEDi did not produce subsequent actions")
    steady_buffer = policy.buffer_diff_steps.cpu().tolist()[0]
    complete_chunks = (settings["horizon"] - settings["n_obs_steps"] + 1) // settings["n_action_steps"]
    if settings["noise_steps"] % complete_chunks == 0 and steady_buffer != schedule:
        raise RuntimeError("The scheduler did not restore the steady chunk-wise noise levels")
    adapter.reset(1, settings["seed"])
    if policy.action_buffer is not None or policy.buffer_diff_steps is not None:
        raise RuntimeError("TEDi reset leaked buffered actions or noise levels")
    seed_inference(settings["seed"])
    np.testing.assert_array_equal(first_actions, adapter.predict(state))
    return {"loss": loss.item(), "gradient_l2": grad_l2, "initial_nfe": first_nfe,
            "second_nfe": second_nfe, "action_shape": list(first_actions.shape),
            "buffer_diff_steps_after_first_call": schedule, "buffer_diff_steps_after_second_call": steady_buffer}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--compact-smoke", action="store_true",
                        help="Use the configured widths during smoke testing.")
    parser.add_argument("--task", choices=TASKS, default="pusht")
    parser.add_argument("--course-extension", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    settings["task"] = args.task
    if args.course_extension:
        settings.update(epochs=25, min_epochs=18, patience=7, max_train_batches=100)
    if args.smoke and not args.compact_smoke:
        settings["down_dims"] = [256, 512, 1024]
    seed_inference(settings["seed"])
    device = torch.device(args.device)
    episodes = load_task(args.archive, args.task)
    train, valid = episode_split(episodes, settings["split_seed"], settings["validation_ratio"])
    tr, va = OfficialWindows(train, settings, device), OfficialWindows(valid, settings, device)
    model = create_sdp(settings, device)
    norm = LinearNormalizer()
    norm.fit({"obs": tr.obs, "action": tr.action}, last_n_dims=1, mode="limits")
    model.set_normalizer(norm)
    model.to(device)
    data_sha = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    write_json(args.output / "data.json", {
        "sha256": data_sha, "train_ids": [ep.episode_id for ep in train], "validation_ids": [ep.episode_id for ep in valid],
        "train_windows": len(tr.indices), "validation_windows": len(va.indices), "normalization": "train-only limits",
    })
    write_json(args.output / "config.json", settings)
    optim = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], betas=(0.95, 0.999),
                              eps=1e-8, weight_decay=1e-6)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    best_path = args.output / "best.pt"

    def save(policy, epoch):
        tmp = args.output / "candidate.pt"
        torch.save({"model": policy.state_dict(), "settings": settings, "epoch": epoch,
                    "data_sha256": data_sha}, tmp)
        tmp.replace(best_path)

    if args.smoke:
        result = smoke(model, optim, tr, device, settings)
        save(model, 0)
    else:
        ema = EMAModel(copy.deepcopy(model), power=0.75)
        size = settings["batch_size"]
        generator = torch.Generator(device=device).manual_seed(settings["seed"])
        val_order = torch.arange(len(va.indices), device=device)
        best_epoch, best_val = 0, math.inf
        train_windows = min(len(tr.indices), size * settings.get("max_train_batches", len(tr.indices)))
        steps = settings["epochs"] * math.ceil(train_windows / size)
        warmup = settings["warmup_steps"]

        def lr_factor(step):
            if step < warmup:
                return step / max(1, warmup)
            return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_factor)
        with (args.output / "loss.csv").open("x", newline="", encoding="utf-8") as log:
            writer = csv.writer(log)
            writer.writerow(["epoch", "train_epsilon_mse", "validation_ema_epsilon_mse", "seconds"])
            for epoch in range(1, settings["epochs"] + 1):
                tick = perf_counter()
                model.train()
                total = torch.zeros((), device=device)
                order = torch.randperm(len(tr.indices), generator=generator, device=device)[:train_windows]
                for batch in tr.batches(order, size):
                    optim.zero_grad(set_to_none=True)
                    loss = model.compute_loss(batch)
                    loss.backward()
                    optim.step()
                    scheduler.step()
                    ema.step(model)
                    total += loss.detach() * len(batch["action"])
                train_loss = (total / train_windows).item()
                with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == "cuda" else []):
                    torch.manual_seed(7137)
                    total = torch.zeros((), device=device)
                    for batch in va.batches(val_order, size):
                        total += ema.averaged_model.compute_loss(batch) * len(batch["action"])
                    val = (total / len(va.indices)).item()
                if not math.isfinite(train_loss) or not math.isfinite(val):
                    raise RuntimeError("Non-finite TEDi epoch loss")
                elapsed = perf_counter() - tick
                writer.writerow([epoch, train_loss, val, elapsed])
                log.flush()
                print(f"epoch {epoch}: train={train_loss:.6f} val_ema={val:.6f} seconds={elapsed:.2f}", flush=True)
                if val < best_val:
                    best_epoch, best_val = epoch, val
                    save(ema.averaged_model, epoch)
                if epoch >= settings["min_epochs"] and epoch - best_epoch >= settings["patience"]:
                    break
        result = {"epochs": epoch, "best_epoch": best_epoch, "best_validation_ema_epsilon_mse": best_val}
    summary = {"status": "DONE", "task": args.task, "algorithm": "Streaming Diffusion Policy TEDi", "smoke": args.smoke,
               **result, "train_seconds": perf_counter() - start,
               "parameter_count": sum(p.numel() for p in model.model.parameters()),
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
               "checkpoint_sha256": hashlib.sha256(best_path.read_bytes()).hexdigest()}
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
