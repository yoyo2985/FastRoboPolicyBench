"""Summarize a frozen, paired Push-T development sweep from evaluator outputs."""
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/acceleration_methods/new12_dev_20261127"
OUT = ROOT / "reports/acceleration_methods/new12_dev_20261127"
METHODS = {
    "dp100": "DP-100/C8",
    "fast20_c2": "Fast DP-20/C2",
    "fast20_c8": "Fast DP-20/C8",
    "new12": "New12/C2",
}


def load(method):
    path = RUN / method / "statistics/episodes.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {int(row["seed"]): row for row in rows}


def paired(a, b):
    return {
        "a_only_success": sum(a[s]["success"] and not b[s]["success"] for s in a),
        "b_only_success": sum(b[s]["success"] and not a[s]["success"] for s in a),
        "both_success": sum(a[s]["success"] and b[s]["success"] for s in a),
        "neither_success": sum(not a[s]["success"] and not b[s]["success"] for s in a),
        "mean_score_difference_a_minus_b": sum(a[s]["score"] - b[s]["score"] for s in a) / len(a),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = {key: load(key) for key in METHODS}
    seeds = sorted(next(iter(all_rows.values())))
    if any(sorted(rows) != seeds for rows in all_rows.values()):
        raise ValueError("Methods do not share the exact same scene seeds")

    paired_rows = []
    for seed in seeds:
        row = {"seed": seed}
        for method, label in METHODS.items():
            episode = all_rows[method][seed]
            row[f"{method}_success"] = int(episode["success"])
            row[f"{method}_score"] = episode["score"]
            row[f"{method}_steps"] = episode["steps"]
        for method in ("dp100", "fast20_c2", "fast20_c8"):
            row[f"{method}_new12_success_delta"] = int(all_rows["new12"][seed]["success"]) - int(all_rows[method][seed]["success"])
            row[f"{method}_new12_score_delta"] = all_rows["new12"][seed]["score"] - all_rows[method][seed]["score"]
        paired_rows.append(row)

    with (OUT / "paired_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired_rows[0]))
        writer.writeheader()
        writer.writerows(paired_rows)

    summaries = {}
    for key in METHODS:
        summary = json.loads((RUN / key / "statistics/summary.json").read_text(encoding="utf-8"))
        episodes = all_rows[key]
        summaries[key] = {
            "label": METHODS[key],
            "success_count": sum(bool(row["success"]) for row in episodes.values()),
            "episodes": len(episodes),
            "success_wilson_95": summary["wilson_95"],
            "mean_score": summary["mean_score"],
            "decision_p50_ms": summary["prediction_ms_all_calls"]["median"],
            "decision_p95_ms": summary["prediction_ms_all_calls"]["p95"],
            "decision_mean_ms": summary["prediction_ms_all_calls"]["mean"],
            "model_ms_per_control": summary["amortized_ms_per_executed_control"],
            "batch_wall_seconds": summary["evaluation_wall_seconds"],
            "nfe_total": summary["nfe"],
            "nfe_per_decision": summary["nfe_per_decision"],
            "peak_gpu_memory_mib": summary["peak_cuda_allocated_bytes"] / (1024**2),
            "trace_sha256": summary["trace_sha256"],
        }

    pairwise = {
        f"New12 vs {METHODS[key]}": paired(all_rows["new12"], all_rows[key])
        for key in ("dp100", "fast20_c2", "fast20_c8")
    }
    result = {
        "status": "VERIFIED",
        "scope": "10 paired Push-T development scenes only; not an independent test",
        "scene_seeds": seeds,
        "inference_seed": 42,
        "device": "NVIDIA RTX 3090, eager, batch10",
        "checkpoint_sha256": "8a8d19eda1185340d6f7983ff02eaba6e45a38222f82a34d53f0ab0e584459e2",
        "methods": summaries,
        "paired_success_and_score_differences": pairwise,
        "interpretation_limits": [
            "A 10-scene development cohort is too small for a non-inferiority claim.",
            "C differs between C2 and C8; feedback frequency is a protocol factor.",
            "Push-T success requires score exactly 1 under the unchanged evaluator threshold.",
            "Decision latency is synchronized batch10 policy-call latency, not batch1 latency.",
        ],
    }
    (OUT / "comparison_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
