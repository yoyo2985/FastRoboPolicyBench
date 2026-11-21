"""Merge completed runs into the course CSVs and paired quality table."""
import argparse
from collections import defaultdict
import csv
import itertools
import json
from pathlib import Path

from reproductions.datasets.cps_tasks import TASKS


METHODS = ("bc-rnn", "bc-rnn-c2", "act", "sdp", "sdp-c2", "dp", "rti", "old10", "new12")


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
                      "act" if "ACT" in row["algorithm"] else
                      "sdp-c2" if run.startswith("sdp_c2_") else "sdp")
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
    isolated_timings = []
    for path, summary, base in runs:
        trace_path = path.with_name("model_trace.json")
        split = ("timing" if trace_path.exists() and summary["episodes"] == 10 else
                 "holdout" if summary["seed_start"] == 13100000 else "development")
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
        trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else {}
        batch_error_path = path.with_name("batch10_error.json")
        batch_error = json.loads(batch_error_path.read_text(encoding="utf-8")) if batch_error_path.exists() else {}
        if split == "timing":
            isolated_timings.append((path, summary, trace, batch, batch_error))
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
            "batch1_first_decision_ms": trace.get("first_ms"),
            "batch1_first_decision_nfe": trace.get("first_nfe"),
            "batch1_subsequent_decision_nfe_min": min((c["nfe"] for c in trace.get("calls", [])[1:]), default=None),
            "batch1_subsequent_decision_nfe_max": max((c["nfe"] for c in trace.get("calls", [])[1:]), default=None),
            "batch1_amortized_control_ms": trace.get("ms_per_control"),
            "model_trace_scope": trace.get("scope"),
            "batch10_rollout_seconds": batch.get("wall_seconds"), "batch10_scope": batch.get("scope"),
            "batch10_blocked_reason": batch_error.get("reason"),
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
    independent_flips = {}
    with (args.reports / "paired_flips.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task", "cohort", "rollout_batch", "from_method", "to_method",
                         "paired_n", "gain", "loss", "both_success", "both_failure"])
        for (task, split, batch), methods in sorted(paired.items()):
            for a, b in itertools.combinations(sorted(methods), 2):
                common = methods[a].keys() & methods[b].keys()
                if len(common) == 50:
                    flags = [(methods[a][seed], methods[b][seed]) for seed in common]
                    gain, loss = flags.count((False, True)), flags.count((True, False))
                    writer.writerow([task, split, batch, a, b, len(flags), gain, loss,
                                     flags.count((True, True)), flags.count((False, False))])
                    if split == "holdout" and a == "dp":
                        independent_flips[task, b] = gain, loss
                    elif split == "holdout" and b == "dp":
                        independent_flips[task, a] = loss, gain

    comparisons = ["# 方法对照", "", "## 本机独立场景相对 DP-100 的变化", "",
                   "每格是同场景由失败变为成功、由成功变为失败的回合数。独立种子为 13100000–13100049。",
                   "横线表示尚无该方法的同批量完整 50 回合对照。见 [逐任务成功数与计时](current_matrix.md)。", ""]
    contenders = ("bc-rnn", "act", "sdp", "rti", "new12")
    comparisons += ["| 任务 | BC-RNN | ACT | SDP C=8 | RTI | 新12 |",
                    "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for task in TASKS:
        cells = []
        for method in contenders:
            change = independent_flips.get((task, method))
            cells.append(f"+{change[0]} / −{change[1]}" if change is not None else "—")
        comparisons.append(f"| {task} | " + " | ".join(cells) + " |")
    comparisons += ["", "比较来自本机重跑及相同种子，配对明细见 [paired_flips.csv](paired_flips.csv)。", "",
                    "## 归档开发验证", "", "开发场景使用 13000000–13000049。表中每项为单个公开 train0 权重的成功次数。",
                    "| 任务 | DP-100 | 原始 RTI | 旧10 | 最终新12 |", "| --- | ---: | ---: | ---: | ---: |"]
    archived = json.loads(Path("records/final-results.json").read_text(encoding="utf-8"))
    for row in archived:
        cells = [f"{row[f'{method}_successes']}/50" for method in ("dp", "rti", "reuse10", "new12")]
        comparisons.append(f"| {row['task']} | " + " | ".join(cells) + " |")
    comparisons += ["", "归档数据来自 `records/final-results.json`。各组计时的硬件与口径见 [timing.csv](timing.csv)。", ""]
    (args.reports / "method_comparison.md").write_text("\n".join(comparisons), encoding="utf-8")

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
    lines += ["## 本机分开计时", "",
              "每个任务的单环境模型测试使用相同的预载状态序列，首决策包含策略缓冲初始化。",
              "十场景墙钟采用独立种子 13100000–13100009。仅内存不足导致的实测中断标为内存不足。",
              "[计时 CSV](timing.csv) 的 `source_file` 列给出本地记录路径，同目录保存 `model_trace.json` 和 `batch10.json`。", "",
              "| 任务 | 方法 | C | 首次 ms | 均值 ms | 中位数 ms | P95 ms | 每控制步 ms | 首次 NFE | 后续 NFE | 十场景秒 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for _, row, trace, batch, batch_error in sorted(
            isolated_timings, key=lambda run: (tuple(TASKS).index(run[1]["task"]), METHODS.index(run[1]["method"]),
                                              run[0].parent.name)):
        ms = trace["decision_ms"]
        counts = sorted({c["nfe"] for c in trace["calls"][1:]})
        subsequent = ", ".join(map(str, counts)) or "—"
        wall = f"{batch['wall_seconds']:.3f}" if batch else ("内存不足" if batch_error else "—")
        lines.append(f"| {row['task']} | {row['method']} | {trace['chunk']} | {trace['first_ms']:.3f} | {ms['mean']:.3f} | "
                     f"{ms['median']:.3f} | {ms['p95']:.3f} | {trace['ms_per_control']:.3f} | "
                     f"{trace['first_nfe']} | {subsequent} | {wall} |")
    lines.append("")
    (args.reports / "current_matrix.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Recorded {len(runs)} completed evaluations and {len(episodes)} actual episodes.")


if __name__ == "__main__":
    main()
