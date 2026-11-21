"""Recompute optimization reports from run manifests, rewards and timed decision traces."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations
import math
from pathlib import Path

import numpy as np

from reproductions.evaluation.rollout import episode_score
from reproductions.optimization.run import ROOT, json_from


IDENTITY = ("run", "phase", "task", "config_id", "method", "scheduler", "action_chunk", "seed_start", "episodes",
            "rollout_batch", "inference_seed", "checkpoint_sha256", "dataset_sha256", "selection_sha256",
            "device", "gpu", "torch", "cuda_graph_enabled", "model_parameter_count")
QUALITY = IDENTITY + ("seed_end", "success_count", "success_rate", "wilson_low", "wilson_high", "mean_score",
                      "mean_first_success_step", "mean_episode_wall_seconds", "evaluation_wall_seconds", "control_steps",
                      "batch_decisions", "batch_nfe", "batch_model_forward_calls", "batch_nfe_per_executed_action", "source_file")
DETAILS = IDENTITY + ("seed", "success", "score", "steps", "first_success_step", "episode_wall_seconds", "decisions",
                      "slot_nfe", "slot_nfe_per_control", "observed_policy_ms", "observed_policy_ms_per_control",
                      "batch_seed", "policy_measurement_scope", "source_file", "call_file")
TIMING = IDENTITY + ("rollout_peak_cuda_allocated_bytes", "batch_policy_scope", "first_policy_ms_mean",
                     "all_policy_ms_mean", "all_policy_ms_median", "all_policy_ms_p95", "steady_policy_ms_mean",
                     "steady_policy_ms_median", "steady_policy_ms_p95", "batch_policy_ms_per_executed_action",
                     "model_trace_scope", "model_control_steps", "model_first_ms", "model_first_nfe", "model_mean_ms",
                     "model_median_ms", "model_p95_ms", "model_steady_mean_ms", "model_steady_median_ms",
                     "model_steady_p95_ms", "model_ms_per_control", "model_nfe_per_control", "model_peak_cuda_allocated_bytes",
                     "batch10_scope", "batch10_seconds", "batch10_decisions", "batch10_control_steps",
                     "batch10_peak_cuda_allocated_bytes", "batch10_nfe", "batch10_nfe_per_executed_action",
                     "source_file", "model_trace_file", "batch10_file")
FLIPS = ("phase", "task", "seed_start", "episodes", "rollout_batch", "from_config", "to_config", "both_succeed",
         "gain", "loss", "both_fail", "gain_seeds", "loss_seeds", "success_delta_pp", "mean_score_delta",
         "from_run", "to_run")
PARETO = IDENTITY + ("success_rate", "wilson_low", "wilson_high", "model_ms_per_control", "model_nfe_per_control",
                      "batch10_seconds", "pareto_optimal", "dominated_by", "multimetric_pareto_optimal",
                      "multimetric_dominated_by", "quality_run", "timing_run")


def portable(path):
    resolved = path.resolve()
    return (resolved.relative_to(ROOT) if resolved.is_relative_to(ROOT) else resolved).as_posix()


def optional_json(path):
    return json_from(path) if path.is_file() else {}


def write_rows(path, fields, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def mean(values):
    return float(np.mean(values)) if values else None


def percentiles(values):
    if not values:
        return None, None, None
    return float(np.mean(values)), float(np.median(values)), float(np.percentile(values, 95))


def wilson(wins, count):
    z = 1.959963984540054
    rate = wins / count
    divisor = 1 + z**2 / count
    middle = (rate + z**2 / (2 * count)) / divisor
    width = z / divisor * math.sqrt((rate * (1 - rate) + z**2 / (4 * count)) / count)
    return 0.0 if wins == 0 else middle - width, 1.0 if wins == count else middle + width


def stats_field(record, name, statistic):
    return (record.get(name) or {}).get(statistic)


def launch_record(path):
    metadata = json_from(path)
    run = path.with_name(path.name.removesuffix(".launch.json"))
    if metadata.get("status") != "VERIFIED":
        return None, (portable(path), metadata.get("status", "PARTIAL"), metadata.get("reason"))
    summary = json_from(run / "summary.json")
    if summary.get("status") != "DONE" or any(metadata[k] != summary[k] for k in (
            "task", "method", "episodes", "seed_start", "rollout_batch", "inference_seed", "checkpoint_sha256")):
        raise ValueError(f"Launch and summary disagree in {run}")
    if "action_chunk" in summary and metadata["chunk"] != summary["action_chunk"]:
        raise ValueError(f"Logged action chunk disagrees with {path}")
    execution = optional_json(run / "baseline_execution.json")
    identity = {key: summary.get(key, metadata.get(key)) for key in IDENTITY}
    identity.update(run=portable(run), action_chunk=metadata["chunk"],
                    cuda_graph_enabled=(execution.get("graph") or {}).get("enabled"),
                    model_parameter_count=summary.get("parameter_count", execution.get("parameter_count")))
    return (run, metadata, summary, identity), None


def check_nfe(config, expected, call_index, measured):
    if expected is not None:
        return measured == expected
    if config == "B0":
        return measured == (100 if call_index % 6 == 0 else 1)
    return measured > 0


def summarize_quality(run, metadata, summary, identity):
    source = run / "episodes.json"
    call_source = run / "calls.csv"
    episodes = json_from(source)
    with call_source.open(encoding="utf-8", newline="") as stream:
        calls = list(csv.DictReader(stream))
    task, config, chunk, batch = [identity[key] for key in ("task", "config_id", "action_chunk", "rollout_batch")]
    start, count = identity["seed_start"], identity["episodes"]
    if [episode["seed"] for episode in episodes] != list(range(start, start + count)) or summary["seed_end"] != start + count - 1:
        raise ValueError(f"Scenario seeds differ from the launched interval in {run}")
    call_groups = defaultdict(list)
    for call in calls:
        group = call_groups[int(call["seed"])]
        nfe, ms = int(call["nfe"]), float(call["prediction_ms"])
        if (int(call["call"]) != len(group) + 1 or int(call["actions_offered"]) != chunk
                or not math.isfinite(ms) or ms < 0 or not check_nfe(config, metadata["nfe"], len(group), nfe)):
            raise ValueError(f"Invalid decision number, shape or measured NFE in {run}")
        group.append((ms, nfe, int(call["actions_executed"])))
    if set(call_groups) != set(range(start, start + count, batch)):
        raise ValueError(f"Decision groups differ from scenario groups in {run}")
    details = []
    for ep in episodes:
        score, success = episode_score(task, ep["rewards"])
        steps, first = ep["steps"], ep["first_success_step"]
        if (not math.isclose(score, ep["score"], abs_tol=1e-12) or bool(success) != ep["success"]
                or len(ep["rewards"]) != steps or steps <= 0 or ep["wall_seconds"] < 0):
            raise ValueError(f"Episode score, outcome, step count or time disagree in {run} at seed {ep['seed']}")
        if success:
            if (not first or first > steps or not episode_score(task, ep["rewards"][:first])[1]
                    or first > 1 and episode_score(task, ep["rewards"][:first - 1])[1]):
                raise ValueError(f"Incorrect first success step in {run} at seed {ep['seed']}")
        elif first is not None:
            raise ValueError(f"Failed episode claims a first success in {run} at seed {ep['seed']}")
        batch_seed = start + ((ep["seed"] - start) // batch) * batch
        decisions = (steps + chunk - 1) // chunk
        used_calls = call_groups[batch_seed][:decisions]
        if len(used_calls) != decisions:
            raise ValueError(f"Insufficient decisions to explain executed steps in {run}")
        policy_ms, slot_nfe = sum(c[0] for c in used_calls), sum(c[1] for c in used_calls)
        details.append({**identity, "seed": ep["seed"], "success": success, "score": score, "steps": steps,
                        "first_success_step": first, "episode_wall_seconds": ep["wall_seconds"], "decisions": decisions,
                        "slot_nfe": slot_nfe, "slot_nfe_per_control": slot_nfe / steps, "observed_policy_ms": policy_ms,
                        "observed_policy_ms_per_control": policy_ms / steps, "batch_seed": batch_seed,
                        "policy_measurement_scope": "shared_batch_latency_until_slot_end" if batch > 1 else "single_env_adapter",
                        "source_file": portable(source), "call_file": portable(call_source)})
    details_by_group = defaultdict(list)
    for episode in details:
        details_by_group[episode["batch_seed"]].append(episode)
    for scene, group in call_groups.items():
        members = details_by_group[scene]
        if len(group) != max(ep["decisions"] for ep in members):
            raise ValueError(f"Decision trace has an extra or missing call in {run}")
        for i, (_, _, observed) in enumerate(group):
            predicted = sum(min(chunk, max(0, ep["steps"] - i * chunk)) for ep in members)
            if observed != predicted:
                raise ValueError(f"Episode and batched action counts are inconsistent in {run}")
    wins, steps, nfe = sum(row["success"] for row in details), sum(row["steps"] for row in details), sum(int(c["nfe"]) for c in calls)
    if (wins != summary["success_count"] or nfe != summary["nfe"] or
            sum(int(c["model_forward_calls"]) for c in calls) != summary["forward_calls"] or
            not math.isclose(mean([row["score"] for row in details]), summary["mean_score"], abs_tol=1e-12)):
        raise ValueError(f"Aggregated outcomes or calls disagree with the evaluator summary in {run}")
    low, high = wilson(wins, count)
    return {**identity, "seed_end": start + count - 1, "success_count": wins, "success_rate": wins / count,
            "wilson_low": low, "wilson_high": high, "mean_score": summary["mean_score"],
            "mean_first_success_step": mean([ep["first_success_step"] for ep in details if ep["success"]]),
            "mean_episode_wall_seconds": mean([ep["episode_wall_seconds"] for ep in details]),
            "evaluation_wall_seconds": summary["evaluation_wall_seconds"], "control_steps": steps,
            "batch_decisions": len(calls), "batch_nfe": nfe, "batch_model_forward_calls": summary["forward_calls"],
            "batch_nfe_per_executed_action": nfe / steps, "source_file": portable(run / "summary.json")}, details


def summarize_timing(run, metadata, summary, identity):
    trace_path = run / "model_trace.json"
    batch_path = run / "batch10.json"
    trace, batch = json_from(trace_path), json_from(batch_path)
    events = trace["calls"]
    evidence = identity["task"], identity["method"]
    if ((trace["task"], trace["method"]) != evidence or (batch["task"], batch["method"]) != evidence or
            batch["batch_size"] != 10 or batch["seed_start"] != identity["seed_start"] or
            len(batch["steps_per_episode"]) != 10 or batch["wall_seconds"] <= 0 or
            trace["chunk"] != identity["action_chunk"] or trace["control_steps"] <= 0 or
            [c["control_step"] for c in events] != list(range(0, trace["control_steps"], trace["chunk"])) or
            not events or trace["first_ms"] != events[0]["ms"] or trace["first_nfe"] != events[0]["nfe"] or
            not all(math.isfinite(c["ms"]) and c["ms"] >= 0 and
                    check_nfe(identity["config_id"], metadata["nfe"], i, c["nfe"]) for i, c in enumerate(events))):
        raise ValueError(f"Invalid batch10 or model timing evidence in {run}")
    ms_per_control = math.fsum(c["ms"] for c in events) / trace["control_steps"]
    if not math.isclose(ms_per_control, trace["ms_per_control"], abs_tol=1e-12):
        raise ValueError(f"Inconsistent amortized model latency in {run}")
    steady_mean, steady_median, steady_p95 = percentiles([c["ms"] for c in events[1:]])
    batch_steps, batch_nfe = sum(batch["steps_per_episode"]), batch["policy_counters"]["nfe"]
    all_fields = {f"all_policy_ms_{s}": stats_field(summary, "prediction_ms_all_calls", s) for s in ("mean", "median", "p95")}
    steady_fields = {f"steady_policy_ms_{s}": stats_field(summary, "prediction_ms_excluding_first_6_calls_per_episode", s)
                     for s in ("mean", "median", "p95")}
    return {**identity, **all_fields, **steady_fields,
            "rollout_peak_cuda_allocated_bytes": summary["peak_cuda_allocated_bytes"], "batch_policy_scope": summary["timing_scope"],
            "first_policy_ms_mean": stats_field(summary, "prediction_ms_first_call", "mean"),
            "batch_policy_ms_per_executed_action": summary["amortized_ms_per_executed_control"],
            "model_trace_scope": trace["scope"], "model_control_steps": trace["control_steps"],
            "model_first_ms": trace["first_ms"], "model_first_nfe": trace["first_nfe"],
            "model_mean_ms": trace["decision_ms"]["mean"], "model_median_ms": trace["decision_ms"]["median"],
            "model_p95_ms": trace["decision_ms"]["p95"], "model_steady_mean_ms": steady_mean,
            "model_steady_median_ms": steady_median, "model_steady_p95_ms": steady_p95,
            "model_ms_per_control": ms_per_control, "model_nfe_per_control": sum(c["nfe"] for c in events) / trace["control_steps"],
            "model_peak_cuda_allocated_bytes": trace.get("peak_cuda_allocated_bytes"),
            "batch10_scope": batch["scope"], "batch10_seconds": batch["wall_seconds"], "batch10_decisions": batch["decisions"],
            "batch10_control_steps": batch_steps, "batch10_peak_cuda_allocated_bytes": batch.get("peak_cuda_allocated_bytes"),
            "batch10_nfe": batch_nfe, "batch10_nfe_per_executed_action": batch_nfe / batch_steps,
            "source_file": portable(run / "summary.json"), "model_trace_file": portable(trace_path), "batch10_file": portable(batch_path)}


def conditions(row):
    return tuple(row[key] for key in ("task", "seed_start", "rollout_batch", "inference_seed", "checkpoint_sha256",
                                      "dataset_sha256", "selection_sha256", "device", "gpu", "torch", "cuda_graph_enabled"))


def paired_flips(qualities, episode_sets):
    groups = defaultdict(list)
    for row in qualities:
        if row["phase"] in ("screen", "dev50", "independent"):
            groups[(row["phase"], row["episodes"], conditions(row))].append(row)
    for group in groups.values():
        for a, b in combinations(sorted(group, key=lambda row: (row["config_id"], row["run"])), 2):
            if a["config_id"] == b["config_id"]:
                continue
            left, right = episode_sets[a["run"]], episode_sets[b["run"]]
            gain, loss, both = [], [], 0
            for first, second in zip(left, right, strict=True):
                if first["seed"] != second["seed"]:
                    raise ValueError("Paired runs disagree on scenario order")
                if first["success"] and second["success"]:
                    both += 1
                elif first["success"]:
                    loss.append(first["seed"])
                elif second["success"]:
                    gain.append(first["seed"])
            yield {**{k: a[k] for k in ("phase", "task", "seed_start", "episodes", "rollout_batch")},
                   "from_config": a["config_id"], "to_config": b["config_id"], "from_run": a["run"], "to_run": b["run"],
                   "both_succeed": both, "gain": len(gain), "loss": len(loss),
                   "both_fail": a["episodes"] - len(gain) - len(loss) - both,
                   "gain_seeds": ";".join(map(str, gain)), "loss_seeds": ";".join(map(str, loss)),
                   "success_delta_pp": 100 * (len(gain) - len(loss)) / a["episodes"],
                   "mean_score_delta": b["mean_score"] - a["mean_score"]}


def dominates(a, b, wall_clock=False):
    left, right = (-a["success_rate"], a["model_ms_per_control"]), (-b["success_rate"], b["model_ms_per_control"])
    if wall_clock:
        left, right = (*left, a["batch10_seconds"]), (*right, b["batch10_seconds"])
    lhs_rhs = list(zip(left, right, strict=True))
    return all(x <= y for x, y in lhs_rhs) and any(x < y for x, y in lhs_rhs)


def pareto(qualities, timings):
    by_case = defaultdict(list)
    for timing in timings:
        by_case[(timing["config_id"], conditions(timing))].append(timing)
    groups = defaultdict(dict)
    for row in qualities:
        if row["phase"] in ("screen", "dev50", "independent"):
            options = by_case[(row["config_id"], conditions(row))]
            if options:
                # Keep the source columns explicit when repeated tests share a configuration.
                timing = min(options, key=lambda candidate: candidate["run"])
                groups[(row["phase"], row["episodes"], conditions(row))].setdefault(row["config_id"], {
                    **{key: row[key] for key in IDENTITY},
                    **{k: row[k] for k in ("success_rate", "wilson_low", "wilson_high")},
                    **{k: timing[k] for k in ("model_ms_per_control", "model_nfe_per_control", "batch10_seconds")},
                    "quality_run": row["run"], "timing_run": timing["run"],
                })
    for group in groups.values():
        for name, row in sorted(group.items()):
            primary = sorted(other for other, alt in group.items() if other != name and dominates(alt, row))
            extended = sorted(other for other, alt in group.items() if other != name and dominates(alt, row, wall_clock=True))
            yield {**row, "pareto_optimal": not primary, "dominated_by": ";".join(primary),
                   "multimetric_pareto_optimal": not extended, "multimetric_dominated_by": ";".join(extended)}


def write_failures(path, incidents, qualities, episode_sets):
    rows = ["# 优化运行中的失败记录", "", "## 执行状态", ""]
    if incidents:
        for label, status, reason in incidents:
            rows.append(f"- `{label}` · **{status}** · {reason or '尚未完成'}")
    else:
        rows.append("当前读取的清单未记录执行失败。")
    rows.extend(["", "## 闭环失败样本", "", "各组列出得分最低的三个失败场景。全部场景见 [逐回合结果](episode_details.csv)。", "",
                 "| 阶段 | 任务 | 配置 | 失败回合数 | 低分样本 seed（得分） |", "| --- | --- | --- | ---: | --- |"])
    for run in qualities:
        if run["phase"] == "timing":
            continue
        failures = sorted((ep for ep in episode_sets[run["run"]] if not ep["success"]), key=lambda ep: (ep["score"], ep["seed"]))
        if failures:
            samples = "，".join(f'{ep["seed"]}（{ep["score"]:.4f}）' for ep in failures[:3])
            rows.append(f"| {run['phase']} | {run['task']} | {run['config_id']} | {len(failures)} | {samples} |")
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(rows) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/optimization")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports/optimization")
    args = parser.parse_args()
    args.reports.mkdir(parents=True, exist_ok=True)
    qualities, timings, incidents = [], [], []
    episodes = {}
    for path in sorted(args.runs.rglob("*.launch.json")):
        result, incident = launch_record(path)
        if incident:
            incidents.append(incident)
            continue
        run, metadata, summary, identity = result
        quality, detail = summarize_quality(run, metadata, summary, identity)
        qualities.append(quality)
        episodes[identity["run"]] = detail
        if identity["phase"] == "timing":
            timings.append(summarize_timing(run, metadata, summary, identity))

    write_rows(args.reports / "quality_results.csv", QUALITY, qualities)
    write_rows(args.reports / "episode_details.csv", DETAILS, (row for group in episodes.values() for row in group))
    write_rows(args.reports / "timing_results.csv", TIMING, timings)
    write_rows(args.reports / "paired_flips.csv", FLIPS, paired_flips(qualities, episodes))
    write_rows(args.reports / "pareto_comparison.csv", PARETO, pareto(qualities, timings))
    chunk_fields = tuple(dict.fromkeys((*QUALITY, *(k for k in TIMING if k not in IDENTITY and k != "source_file"))))
    comparable = {(row["config_id"], conditions(row)): row for row in timings}
    chunk_rows = ({**row, **{k: v for k, v in comparable.get((row["config_id"], conditions(row)), {}).items()
                            if k not in IDENTITY and k != "source_file"}}
                  for row in qualities if row["config_id"] in {"A3", "A4", "A5", "A6", "A7"} and
                  row["phase"] in ("screen", "dev50", "independent"))
    write_rows(args.reports / "chunk_ablation.csv", chunk_fields, chunk_rows)
    write_failures(args.reports / "failures.md", incidents, qualities, episodes)
    print(f"Verified {len(qualities)} rollouts, {sum(len(group) for group in episodes.values())} episodes, "
          f"{len(timings)} timed runs and {len(incidents)} incomplete or failed launches.")


if __name__ == "__main__":
    main()
