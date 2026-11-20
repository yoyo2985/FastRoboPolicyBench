"""Merge completed runs into the course CSVs and paired quality table."""
import argparse
from collections import defaultdict
import csv
import itertools
import json
from pathlib import Path

from reproductions.datasets.cps_tasks import TASKS


METHODS = ("bc-rnn", "bc-rnn-c2", "act", "sdp", "dp", "rti", "old10", "new12")


def merge_csv(path, new_rows):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = [r for r in reader if r["source"] != "20261120_runtime"]
        fields = list(reader.fieldnames)
    fields.extend(key for key in dict.fromkeys(k for row in new_rows for k in row) if key not in fields)
    tmp = path.with_suffix(".new")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows + new_rows)
    tmp.replace(path)


def actual_runs(root):
    result = []
    for path in sorted(root.glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("status") != "DONE":
            continue
        summaries = {"source": "20261120_runtime", "run": path.parent.name, "source_file": path.as_posix()}
        if "success_count" in summary:
            result.append((path, summary, {**summaries, "task": summary["task"], "method": summary["method"]}))
    return result


def training_rows(root):
    for path in sorted(root.glob("*/summary.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("status") == "DONE" and row.get("best_epoch") and "success_count" not in row:
            run = path.parent.name
            task = row.get("task") or run.split("_full_", 1)[0].removeprefix("act_").removeprefix("sdp_")
            method = ("bc-rnn" if "BC_RNN" in row["algorithm"] else
                      "act" if "ACT" in row["algorithm"] else "sdp")
            if task not in TASKS and method == "bc-rnn" and "pusht" in run:
                task = "pusht"
            if task not in TASKS:
                continue
            yield ({"source": "20261120_runtime", "run": run, "source_file": path.as_posix(),
                    "task": task, "method": method, "split": "train_summary"},
                   row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/cps_repro"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    metrics, episodes, times = [], [], []
    trained = {}
    for base, summary in training_rows(args.runs):
        trained[base["task"], base["method"]] = summary["epochs"]
        metrics.append({
            **base, "epochs": summary["epochs"], "best_epoch": summary["best_epoch"],
            "validation_metric": next(key.removeprefix("best_validation_") for key in summary
                                      if key.startswith("best_validation_")),
            "validation_value": next(value for key, value in summary.items() if key.startswith("best_validation_")),
            "parameters": summary["parameter_count"],
        })
        times.append({**base, "training_seconds": summary["train_seconds"],
                      "training_peak_cuda_allocated_bytes": summary["peak_cuda_allocated_bytes"]})
    runs = actual_runs(args.runs)
    best = {}
    for path, summary, base in runs:
        split = "holdout" if summary["seed_start"] == 13100000 else "development"
        key = (summary["task"], summary["method"], split)
        metrics.append({
            **base, "split": split, "episodes": summary["episodes"], "success_count": summary["success_count"],
            "success_rate": summary["success_rate"], "mean_score": summary["mean_score"],
            "seed_start": summary["seed_start"], "seed_end": summary["seed_end"],
            "wilson_lower": summary["wilson_95"][0], "wilson_upper": summary["wilson_95"][1],
        })
        prior = best.get(key)
        if prior is None or (summary["episodes"], summary.get("rollout_batch", 1)) > (
                prior[1]["episodes"], prior[1].get("rollout_batch", 1)):
            best[key] = (path, summary)
        path_episodes = path.with_name("episodes.json")
        data = json.loads(path_episodes.read_text(encoding="utf-8"))
        episodes.extend({**base, "split": split, "source_file": path_episodes.as_posix(),
                         **{col: row[col] for col in ("seed", "steps", "score", "first_success_step")},
                         "success": int(row["success"]), "wall_seconds": row["wall_seconds"]} for row in data)
        path_batch = path.with_name("batch10.json")
        batch = json.loads(path_batch.read_text(encoding="utf-8")) if path_batch.exists() else {}
        path_trace = path.with_name("model_trace.json")
        trace = json.loads(path_trace.read_text(encoding="utf-8")) if path_trace.exists() else {}
        solo = summary.get("rollout_batch", 1) == 1
        regular = summary["prediction_ms_excluding_first_6_calls_per_episode"] or {}
        times.append({
            **base, "split": split, "episodes": summary["episodes"], "hardware": summary["gpu"],
            "timing_scope": summary["timing_scope"],
            "rollout_batch": summary.get("rollout_batch", 1),
            "rollout_wall_seconds": summary["evaluation_wall_seconds"],
            "rollout_peak_cuda_allocated_bytes": summary.get("peak_cuda_allocated_bytes"),
            "batch1_adapter_mean_ms": regular.get("mean") if solo else None,
            "batch1_adapter_median_ms": regular.get("median") if solo else None,
            "batch1_adapter_p95_ms": regular.get("p95") if solo else None,
            "batch1_adapter_first_call_median_ms": summary["prediction_ms_first_call"]["median"] if solo else None,
            "batch1_predict_mean_ms": trace.get("decision_ms", {}).get("mean"),
            "batch1_predict_median_ms": trace.get("decision_ms", {}).get("median"),
            "batch1_predict_p95_ms": trace.get("decision_ms", {}).get("p95"),
            "batch1_amortized_control_ms": trace.get("ms_per_control"),
            "model_trace_scope": trace.get("scope"),
            "batch10_rollout_seconds": batch.get("wall_seconds"), "batch10_scope": batch.get("scope"),
            "nfe": summary["nfe"], "model_forward_calls": summary["forward_calls"],
        })
    for path, rows in (("metrics", metrics), ("episode_details", episodes), ("timing", times)):
        merge_csv(args.reports / f"{path}.csv", rows)

    paired = defaultdict(dict)
    for (task, method, split), (path, summary) in best.items():
        if summary["episodes"] >= 50:
            data = json.loads(path.with_name("episodes.json").read_text(encoding="utf-8"))
            paired[task, split, summary.get("rollout_batch", 1)][method] = {
                row["seed"]: row["success"] for row in data
            }
    with (args.reports / "paired_flips.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task", "cohort", "rollout_batch", "from_method", "to_method",
                         "paired_n", "gain", "loss", "both_success", "both_failure"])
        for (task, split, batch), methods in sorted(paired.items()):
            for a, b in itertools.combinations(sorted(methods), 2):
                common = methods[a].keys() & methods[b].keys()
                if len(common) == 50:
                    flags = [(methods[a][seed], methods[b][seed]) for seed in common]
                    writer.writerow([task, split, batch, a, b, len(flags), flags.count((False, True)),
                                     flags.count((True, False)), flags.count((True, True)), flags.count((False, False))])

    lines = ["# 本机复跑进度", "", "## 完整训练", "",
             "| 任务 | BC-RNN 轮数 | ACT 轮数 | SDP 轮数 |", "| --- | ---: | ---: | ---: |"]
    for task in TASKS:
        cells = [str(trained.get((task, method), "—")) for method in ("bc-rnn", "act", "sdp")]
        lines.append(f"| {task} | " + " | ".join(cells) + " |")
    lines += ["", "## 仿真质量", "", "每格为成功回合数。破折号表示当前没有该方法的完整 50 回合结果。",
             "历史开发种子和固定独立种子分列。独立结果不用于选权重。", ""]
    for split, label in (("development", "历史开发种子 13000000–13000049"), ("holdout", "独立种子 13100000–13100049")):
        lines += [f"### {label}", "", "| 任务 | " + " | ".join(METHODS) + " |",
                  "| --- | " + " | ".join("---:" for _ in METHODS) + " |"]
        for task in TASKS:
            cells = []
            for method in METHODS:
                result = best.get((task, method, split))
                cells.append(f"{result[1]['success_count']}/50" if result and result[1]["episodes"] == 50 else "—")
            lines.append(f"| {task} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["逐回合与置信区间见 episode_details.csv 和 metrics.csv。配对翻转只纳入同任务同一套种子上的本机复跑。",
              "timing.csv 保留全部口径和来源。历史 RTX 4060 的计时和本机批处理计时应各自引用。", ""]
    (args.reports / "current_matrix.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Recorded {len(runs)} completed evaluations and {len(episodes)} actual episodes.")


if __name__ == "__main__":
    main()
