"""Summarize completed optional physics benchmarks without changing old tables."""
import argparse
import csv
from pathlib import Path

from reproductions.optimization.run import ROOT, json_from


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--repeat-tag", help="Optional completed reverse-order cohort; serial references come from --tag")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat_tag and not list((ROOT / "runs/parallel_runtime" / args.repeat_tag).glob("*/comparison.json")):
        raise FileNotFoundError(f"No completed repeat cohort: {args.repeat_tag}")
    rows = []
    for task in ("transport", "tool_hang"):
        source = ROOT / "runs/parallel_runtime" / args.tag / task / "comparison.json"
        document = json_from(source)
        if document["status"] != "DONE":
            raise ValueError(f"Incomplete benchmark: {source}")
        runs = {(r["policy"], r["workers"]): r for r in document["runs"]}
        if args.repeat_tag:
            repeat_source = ROOT / "runs/parallel_runtime" / args.repeat_tag / task / "comparison.json"
            if repeat_source.is_file():
                repeated = json_from(repeat_source)
                if repeated["status"] != "DONE":
                    raise ValueError(f"Incomplete repeat: {repeat_source}")
                # Keep cohorts separate. Never overwrite the first measurements.
                repeated_runs = {(r["policy"], r["workers"]): r for r in repeated["runs"]}
                for (policy, workers), run in repeated_runs.items():
                    serial = runs[policy, 0]
                    if run["trajectory_sha256"] != serial["trajectory_sha256"] or run["episodes"] != serial["episodes"]:
                        raise ValueError(f"Repeat differs from serial: {task} {policy} workers={workers}")
                    dp = repeated_runs["dp100", workers]
                    rows.append({
                        "task": task, "policy": policy, "workers": workers,
                        "scenes": run["scenes"], "steps": run["steps"],
                        "success_count": sum(e["success"] for e in run["episodes"]),
                        "wall_seconds": run["wall_seconds"], "model_ms": run["model_ms"],
                        "environment_create_seconds": run["environment_create_seconds"],
                        "wall_plus_environment_create_seconds": run["wall_seconds"] + run["environment_create_seconds"],
                        "physics_saving_vs_same_policy_serial_pct": 100 * (1 - run["wall_seconds"] / serial["wall_seconds"]),
                        "saving_vs_dp_same_workers_pct": 100 * (1 - run["wall_seconds"] / dp["wall_seconds"]),
                        "combined_saving_vs_serial_dp_pct": 100 * (1 - run["wall_seconds"] / runs["dp100", 0]["wall_seconds"]),
                        "combined_30pct_point_target": run["wall_seconds"] / runs["dp100", 0]["wall_seconds"] <= .7,
                        "matches_serial_trajectory": True,
                        "source_file": repeat_source.relative_to(ROOT).as_posix(),
                    })
        baseline = runs["dp100", 0]
        for (policy, workers), run in runs.items():
            if not run.get("matches_serial_trajectory"):
                raise ValueError(f"Unmatched trajectory: {task} {policy} workers={workers}")
            serial = runs[policy, 0]
            if run["episodes"] != serial["episodes"]:
                raise ValueError(f"Parallel rewards differ from serial: {task} {policy} workers={workers}")
            matched_dp = runs["dp100", workers]
            wall = run["wall_seconds"]
            saved_combined = 1 - wall / baseline["wall_seconds"]
            rows.append({
                "task": task, "policy": policy, "workers": workers,
                "scenes": run["scenes"], "steps": run["steps"],
                "success_count": sum(e["success"] for e in run["episodes"]),
                "wall_seconds": wall, "model_ms": run["model_ms"],
                "environment_create_seconds": run["environment_create_seconds"],
                "wall_plus_environment_create_seconds": wall + run["environment_create_seconds"],
                "physics_saving_vs_same_policy_serial_pct": 100 * (1 - wall / serial["wall_seconds"]),
                "saving_vs_dp_same_workers_pct": 100 * (1 - wall / matched_dp["wall_seconds"]),
                "combined_saving_vs_serial_dp_pct": 100 * saved_combined,
                "combined_30pct_point_target": saved_combined >= .30,
                "matches_serial_trajectory": True,
                "source_file": source.relative_to(ROOT).as_posix(),
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['task']:10s} {r['policy']:7s} w={r['workers']} {r['wall_seconds']:.2f}s "
              f"parallel-saving={r['physics_saving_vs_same_policy_serial_pct']:.1f}% "
              f"vs-matched-DP={r['saving_vs_dp_same_workers_pct']:.1f}% "
              f"combined={r['combined_saving_vs_serial_dp_pct']:.1f}%")


if __name__ == "__main__":
    main()
