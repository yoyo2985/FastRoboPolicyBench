"""Measure the official graph-mode batch10 policy time via the frozen evaluator.

Reuses reproductions.evaluation.pusht.TimedPolicy and batch10_benchmark
unchanged, so the measured per-call prediction_ms is exactly what the official
timing phase would have recorded. Writes the totals next to the profile runs.

    .venv/cps-sdp/Scripts/python.exe tools/measure_batch10_model.py --task transport --config A3 --tag profile_transport_a3_b10graph_20261121
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproductions.optimization.run import environment, cases, asset_index  # noqa: E402

for entry in environment()["PYTHONPATH"].split(os.pathsep):
    if entry and entry not in sys.path:
        sys.path.insert(0, entry)
os.environ["MUJOCO_GL"] = "glfw"

from reproductions.evaluation.pusht import TimedPolicy, batch10_benchmark  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("transport",), default="transport")
    parser.add_argument("--config", choices=sorted(cases()), required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    spec = cases()[args.config]
    weights, datasets = asset_index()
    checkpoint = Path(weights[args.task]["weight"])
    dataset = Path(datasets[args.task]["path"].replace("\\", "/"))

    import torch
    from reproductions.adapters.fast_diffusion import load_fast_diffusion
    from reproductions.adapters.baselines import load_baseline

    device = torch.device("cuda")
    if spec.method == "ddim":
        model = load_fast_diffusion(checkpoint, device, args.task, spec.nfe, spec.chunk,
                                    rollout_batch=10, use_graph=True)
    else:
        model = load_baseline(checkpoint, device, args.task, "new12" if args.config == "B0" else "dp",
                              rollout_batch=10, use_graph=True)
    policy = TimedPolicy(model, device)
    output = Path("runs/optimization/profile") / args.tag / f"{args.task}_{args.config}"
    output.mkdir(parents=True, exist_ok=True)
    namespace = argparse.Namespace(task=args.task, dataset=dataset, seed_start=13_200_000,
                                  inference_seed=42, output=output, checkpoint=checkpoint,
                                  method="new12" if args.config == "B0" else spec.method,
                                  rollout_batch=10, batch10=True)
    started = time.perf_counter()
    batch10_benchmark(policy, namespace, device)
    wall = time.perf_counter() - started
    calls = policy.calls
    model_ms = sum(call["prediction_ms"] for call in calls)
    record = {"task": args.task, "config": args.config, "method": spec.method, "nfe": spec.nfe,
              "chunk": spec.chunk, "graph": True, "wall_seconds": wall,
              "decisions": len(calls), "model_ms": model_ms,
              "model_share_pct": round(model_ms / (wall * 1e3) * 100, 2),
              "prediction_ms": [call["prediction_ms"] for call in calls],
              "nfe_total": sum(call["nfe"] or 0 for call in calls)}
    (output / "batch10_model.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("wall_seconds", "decisions", "model_ms", "model_share_pct")},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
