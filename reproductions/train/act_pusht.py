"""Train unmodified LeRobot ACT using official Push-T state demonstrations."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from lerobot.utils.constants import ACTION
from reproductions.adapters.act import PushTACTPolicy, act_inputs, create_act
from reproductions.datasets.chunks import FutureChunks
from reproductions.datasets.cps_tasks import TASKS, load_task
from reproductions.datasets.episodes import Normalization, episode_split
from reproductions.evaluation.pusht import seed_inference, write_json


def optimizer_step(policy, optimizer, batch, inspect_gradient=False):
    obs, action, is_pad = batch
    inputs = {**act_inputs(obs, policy), ACTION: action, "action_is_pad": is_pad}
    optimizer.zero_grad(set_to_none=True)
    loss, components = policy(inputs)
    loss.backward()
    gradient = None
    if inspect_gradient:
        grads = [p.grad.norm() for p in policy.parameters() if p.grad is not None]
        gradient = torch.stack(grads).norm().item()
        if not math.isfinite(gradient) or gradient <= 0:
            raise RuntimeError("Expected finite and nonzero ACT gradient")
    optimizer.step()
    return loss.detach(), components, gradient


@torch.no_grad()
def validation_l1(policy, replay, size):
    policy.eval()
    total = torch.zeros((), device=replay.obs.device)
    count = torch.zeros((), device=replay.obs.device)
    for indices in torch.arange(len(replay.obs), device=replay.obs.device).split(size):
        obs, action, is_pad = replay.batch(indices)
        result = policy.predict_action_chunk(act_inputs(obs, policy))
        total += ((result - action).abs() * ~is_pad[..., None]).sum()
        count += (~is_pad).sum() * result.shape[-1]
    return (total / count).item()


def smoke(policy, optimizer, replay, obs, norm, device, settings):
    policy.train()
    before = policy.model.action_head.weight.detach().clone()
    batch = replay.batch(torch.arange(settings["batch_size"], device=device))
    loss, detail, gradient = optimizer_step(policy, optimizer, batch, inspect_gradient=True)
    if torch.equal(before, policy.model.action_head.weight):
        raise RuntimeError("ACT action head did not update")
    policy.eval()
    task = TASKS[settings["task"]]
    adapter = PushTACTPolicy(policy, norm, device, settings["task"])
    adapter.reset(1, settings["seed"])
    first = adapter.predict(obs)
    encoded = torch.from_numpy(norm.encode_obs(obs)[None]).to(device)
    with torch.no_grad():
        inputs = act_inputs(encoded, policy)
        from_queue = torch.stack([policy.select_action(inputs), policy.select_action(inputs)], dim=1)
        if torch.equal(from_queue[:, 0], from_queue[:, 1]):
            raise RuntimeError("Native ACT queue returned duplicate predictions before clipping")
        expected = norm.decode_action(from_queue[0].cpu().numpy())
        if task.bounds is not None:
            expected = expected.clip(*task.bounds)
    np.testing.assert_allclose(first, expected, rtol=0, atol=1e-5)
    adapter.reset(1, settings["seed"])
    np.testing.assert_array_equal(first, adapter.predict(obs))
    if first.shape != (settings["n_action_steps"], task.action_dim) or not np.isfinite(first).all():
        raise RuntimeError("Invalid ACT replay output")
    return {"loss": loss.item(), **detail, "gradient_l2": gradient, "first_actions": first.tolist(),
            "normalized_queue_actions": from_queue[0].cpu().tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--task", choices=TASKS, default="pusht")
    parser.add_argument("--course-extension", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    settings.update(task=args.task, chunk_size=TASKS[args.task].future)
    if args.course_extension:
        settings.update(epochs=25, min_epochs=18, patience=7, max_train_batches=100)
    seed_inference(settings["seed"])
    device = torch.device(args.device)
    episodes = load_task(args.archive, args.task)
    train, valid = episode_split(episodes, settings["split_seed"], settings["validation_ratio"])
    norm = Normalization.fit(train)
    tr = FutureChunks(train, settings["chunk_size"], norm, device)
    va = FutureChunks(valid, settings["chunk_size"], norm, device)
    model = create_act(settings, device)
    preset = model.config.get_optimizer_preset()
    optimizer = preset.build(model.get_optim_params())
    data_sha = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    write_json(args.output / "data.json", {
        "sha256": data_sha, "train_ids": [ep.episode_id for ep in train],
        "validation_ids": [ep.episode_id for ep in valid], "normalization": norm.as_dict(),
    })
    model.config.save_pretrained(args.output)
    write_json(args.output / "training.json", settings)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    best_path = args.output / "best.pt"

    def save(epoch):
        tmp = args.output / "candidate.pt"
        torch.save({"model": model.state_dict(), "settings": settings, "epoch": epoch,
                    "normalization": norm.as_dict(), "data_sha256": data_sha}, tmp)
        tmp.replace(best_path)

    if args.smoke:
        result = smoke(model, optimizer, tr, episodes[0].obs[0], norm, device, settings)
        save(0)
    else:
        generator = torch.Generator(device=device).manual_seed(settings["seed"])
        best_epoch, best_val = 0, math.inf
        size = settings["batch_size"]
        with (args.output / "loss.csv").open("x", newline="", encoding="utf-8") as log:
            writer = csv.writer(log)
            writer.writerow(["epoch", "train_loss", "train_l1", "train_kld", "validation_l1", "seconds"])
            for epoch in range(1, settings["epochs"] + 1):
                tick = perf_counter()
                model.train()
                totals = np.zeros(3)
                order = torch.randperm(len(tr.obs), generator=generator, device=device)
                if "max_train_batches" in settings:
                    order = order[:size * settings["max_train_batches"]]
                for indices in order.split(size):
                    loss, detail, _ = optimizer_step(model, optimizer, tr.batch(indices))
                    totals += len(indices) * np.array([loss.item(), detail["l1_loss"], detail["kld_loss"]])
                totals /= len(order)
                val = validation_l1(model, va, size)
                if not np.isfinite(totals).all() or not math.isfinite(val):
                    raise RuntimeError("Non-finite ACT epoch loss")
                elapsed = perf_counter() - tick
                writer.writerow([epoch, *totals, val, elapsed])
                log.flush()
                print(f"epoch {epoch}: train={totals[0]:.6f} L1={totals[1]:.6f} validation_L1={val:.6f} seconds={elapsed:.2f}",
                      flush=True)
                if val < best_val:
                    best_epoch, best_val = epoch, val
                    save(epoch)
                if epoch >= settings["min_epochs"] and epoch - best_epoch >= settings["patience"]:
                    break
        result = {"epochs": epoch, "best_epoch": best_epoch, "best_validation_l1": best_val}
    summary = {"status": "DONE", "task": args.task, "algorithm": "LeRobot ACT 0.4.3", "smoke": args.smoke, **result,
               "train_seconds": perf_counter() - start, "parameter_count": sum(p.numel() for p in model.parameters()),
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
               "checkpoint_sha256": hashlib.sha256(best_path.read_bytes()).hexdigest()}
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
